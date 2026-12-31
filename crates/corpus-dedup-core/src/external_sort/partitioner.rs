//! Bounded-RAM partitioned external bucket sorter with k-way run merge fallback.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use tempfile::TempDir;

use crate::error::Result;

use super::codec::FixedRecord;
use super::config::{SpillConfig, SpillStats};

/// Minimum number of records staged per flush even under tiny test memory budgets.
const MIN_BUFFER_RECORDS: usize = 16;

/// Bounded-memory external bucket sorter over fixed-width records `R`.
///
/// # Design
/// 1. **Bounded staging & single-FD flush**: Records accumulate in an in-memory buffer capped
///    by `memory_budget_bytes`. When full, the buffer is sorted by `(partition_id, record)`
///    and flushed sequentially one partition file at a time—holding at most **one open shard
///    file descriptor** during writes to avoid `EMFILE` on macOS/Linux regardless of `P`.
/// 2. **Per-partition bounded sort / k-way merge**: During [`Self::finish_sorted`], each
///    non-empty partition is loaded and sorted in memory when it fits within
///    `memory_budget_bytes`; if a skewed partition exceeds the budget, it is transparently
///    split into sorted runs and streamed through a k-way min-heap merge.
/// 3. **Automatic cleanup**: All temporary files live inside a [`TempDir`] removed on drop.
pub struct ExternalBucketSorter<R: FixedRecord> {
    config: SpillConfig,
    max_buffer_records: usize,
    buffer: Vec<R>,
    temp_dir: Option<TempDir>,
    partition_counts: Vec<usize>,
    stats: SpillStats,
}

impl<R: FixedRecord> ExternalBucketSorter<R> {
    /// Creates a new [`ExternalBucketSorter`] validated against `config`.
    pub fn new(config: SpillConfig) -> Result<Self> {
        config.validate()?;
        debug_assert!(R::BYTE_LEN > 0);
        let record_mem = std::mem::size_of::<R>().max(R::BYTE_LEN);
        let max_buffer_records = (config.memory_budget_bytes / record_mem).max(MIN_BUFFER_RECORDS);
        let num_partitions = config.num_partitions;

        Ok(Self {
            config,
            max_buffer_records,
            buffer: Vec::with_capacity(max_buffer_records.min(65_536)),
            temp_dir: None,
            partition_counts: vec![0; num_partitions],
            stats: SpillStats::default(),
        })
    }

    /// Maximum number of records buffered in RAM before triggering a flush to disk.
    #[inline]
    pub const fn max_buffer_records(&self) -> usize {
        self.max_buffer_records
    }

    /// Appends a single record, spilling the staging buffer to disk if the RAM budget is reached.
    #[inline]
    pub fn push(&mut self, record: R) -> Result<()> {
        self.buffer.push(record);
        self.stats.records_ingested += 1;
        if self.buffer.len() >= self.max_buffer_records {
            self.flush_buffer()?;
        }
        Ok(())
    }

    /// Appends an iterator of records, flushing whenever the staging buffer fills.
    pub fn extend<I: IntoIterator<Item = R>>(&mut self, iter: I) -> Result<()> {
        for record in iter {
            self.push(record)?;
        }
        Ok(())
    }

    /// Finalizes ingestion and streams every record in sorted order within each hash partition
    /// into `on_record`.
    ///
    /// Equal-key records always reside in the same partition and arrive contiguously in
    /// strictly ascending `Ord` order.
    pub fn finish_sorted<F>(mut self, mut on_record: F) -> Result<SpillStats>
    where
        F: FnMut(R) -> Result<()>,
    {
        if self.stats.flush_count == 0 {
            // Everything fit inside `memory_budget_bytes`: sort directly in RAM with zero disk I/O.
            self.buffer.sort_unstable();
            for record in self.buffer {
                on_record(record)?;
            }
            return Ok(self.stats);
        }

        if !self.buffer.is_empty() {
            self.flush_buffer()?;
        }

        // Release staging buffer memory before loading individual partitions.
        self.buffer = Vec::new();
        let dir_path = self
            .temp_dir
            .as_ref()
            .expect("temp_dir exists after flushing")
            .path()
            .to_path_buf();

        for part_id in 0..self.config.num_partitions {
            let count = self.partition_counts[part_id];
            if count == 0 {
                continue;
            }
            self.stats.partitions_used += 1;
            let part_path = partition_file_path(&dir_path, part_id);

            if count <= self.max_buffer_records {
                let mut records = read_all_records::<R>(&part_path, count)?;
                records.sort_unstable();
                for record in records {
                    on_record(record)?;
                }
            } else {
                let runs = self.merge_oversized_partition(
                    &dir_path,
                    part_id,
                    &part_path,
                    count,
                    &mut on_record,
                )?;
                self.stats.merge_runs_created += runs;
            }

            let _ = std::fs::remove_file(&part_path);
        }

        Ok(self.stats)
    }

    #[inline]
    fn partition_of(&self, record: &R) -> usize {
        // Route using high bits of `partition_hash` mixed into `0..num_partitions` via Lemire's
        // fast range reduction (zero division, preserves top-bit locality).
        let h = record.partition_hash();
        (((h as u128) * (self.config.num_partitions as u128)) >> 64) as usize
    }

    fn ensure_temp_dir(&mut self) -> Result<&Path> {
        if self.temp_dir.is_none() {
            let dir = match &self.config.spill_dir {
                Some(parent) => {
                    std::fs::create_dir_all(parent)?;
                    tempfile::tempdir_in(parent)?
                }
                None => tempfile::tempdir()?,
            };
            self.temp_dir = Some(dir);
        }
        Ok(self.temp_dir.as_ref().expect("temp_dir initialized").path())
    }

    fn flush_buffer(&mut self) -> Result<()> {
        if self.buffer.is_empty() {
            return Ok(());
        }

        let dir_path = self.ensure_temp_dir()?.to_path_buf();
        let num_partitions = self.config.num_partitions;

        // Sort staging buffer by `(partition_id, record)` so each partition is written in one
        // contiguous sequential burst with at most a single open file descriptor at a time.
        self.buffer.sort_unstable_by(|a, b| {
            let pa = (((a.partition_hash() as u128) * (num_partitions as u128)) >> 64) as usize;
            let pb = (((b.partition_hash() as u128) * (num_partitions as u128)) >> 64) as usize;
            pa.cmp(&pb).then_with(|| a.cmp(b))
        });

        let mut encode_buf = vec![0_u8; R::BYTE_LEN];
        let mut idx = 0_usize;
        while idx < self.buffer.len() {
            let part_id = self.partition_of(&self.buffer[idx]);
            let start = idx;
            idx += 1;
            while idx < self.buffer.len() && self.partition_of(&self.buffer[idx]) == part_id {
                idx += 1;
            }

            let part_path = partition_file_path(&dir_path, part_id);
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&part_path)?;
            let mut writer = BufWriter::new(file);
            for record in &self.buffer[start..idx] {
                record.encode(&mut encode_buf);
                writer.write_all(&encode_buf)?;
            }
            writer.flush()?;
            self.partition_counts[part_id] += idx - start;
        }

        self.buffer.clear();
        self.stats.flush_count += 1;
        Ok(())
    }

    fn merge_oversized_partition<F>(
        &self,
        dir_path: &Path,
        part_id: usize,
        part_path: &Path,
        total_count: usize,
        on_record: &mut F,
    ) -> Result<usize>
    where
        F: FnMut(R) -> Result<()>,
    {
        let mut reader = BufReader::new(File::open(part_path)?);
        let mut run_paths: Vec<PathBuf> = Vec::new();
        let mut chunk = Vec::with_capacity(self.max_buffer_records);
        let mut raw_buf = vec![0_u8; R::BYTE_LEN];

        let mut remaining = total_count;
        while remaining > 0 {
            let take = remaining.min(self.max_buffer_records);
            chunk.clear();
            for _ in 0..take {
                reader.read_exact(&mut raw_buf)?;
                chunk.push(R::decode(&raw_buf));
            }
            chunk.sort_unstable();

            let run_idx = run_paths.len();
            let run_path = dir_path.join(format!("part_{part_id:04}_run_{run_idx:04}.bin"));
            write_all_records(&run_path, &chunk, &mut raw_buf)?;
            run_paths.push(run_path);
            remaining -= take;
        }
        drop(reader);
        drop(chunk);

        // K-way streaming merge across sorted run files using a min-heap.
        let mut readers: Vec<BufReader<File>> = Vec::with_capacity(run_paths.len());
        let mut heap: BinaryHeap<Reverse<(R, usize)>> = BinaryHeap::with_capacity(run_paths.len());

        for (run_idx, run_path) in run_paths.iter().enumerate() {
            let mut r = BufReader::new(File::open(run_path)?);
            if let Some(first) = read_one_record::<R>(&mut r, &mut raw_buf)? {
                heap.push(Reverse((first, run_idx)));
            }
            readers.push(r);
        }

        while let Some(Reverse((record, run_idx))) = heap.pop() {
            on_record(record)?;
            if let Some(next) = read_one_record::<R>(&mut readers[run_idx], &mut raw_buf)? {
                heap.push(Reverse((next, run_idx)));
            }
        }

        drop(readers);
        for run_path in &run_paths {
            let _ = std::fs::remove_file(run_path);
        }

        Ok(run_paths.len())
    }
}

#[inline]
fn partition_file_path(dir: &Path, part_id: usize) -> PathBuf {
    dir.join(format!("part_{part_id:04}.bin"))
}

fn read_all_records<R: FixedRecord>(path: &Path, count: usize) -> Result<Vec<R>> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut records = Vec::with_capacity(count);
    let mut raw = vec![0_u8; R::BYTE_LEN];
    for _ in 0..count {
        reader.read_exact(&mut raw)?;
        records.push(R::decode(&raw));
    }
    Ok(records)
}

fn write_all_records<R: FixedRecord>(
    path: &Path,
    records: &[R],
    encode_buf: &mut [u8],
) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    for record in records {
        record.encode(encode_buf);
        writer.write_all(encode_buf)?;
    }
    writer.flush()?;
    Ok(())
}

fn read_one_record<R: FixedRecord>(
    reader: &mut BufReader<File>,
    buf: &mut [u8],
) -> Result<Option<R>> {
    let mut read = 0_usize;
    while read < buf.len() {
        let n = reader.read(&mut buf[read..])?;
        if n == 0 {
            if read == 0 {
                return Ok(None);
            }
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "truncated external sort record",
            )
            .into());
        }
        read += n;
    }
    Ok(Some(R::decode(buf)))
}

#[cfg(test)]
mod tests {
    use super::ExternalBucketSorter;
    use crate::external_sort::{FixedRecord, SpillConfig};

    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    struct TestPair {
        key: u64,
        doc: u32,
    }

    impl FixedRecord for TestPair {
        const BYTE_LEN: usize = 12;

        fn partition_hash(&self) -> u64 {
            self.key
        }

        fn encode(&self, dst: &mut [u8]) {
            dst[0..8].copy_from_slice(&self.key.to_le_bytes());
            dst[8..12].copy_from_slice(&self.doc.to_le_bytes());
        }

        fn decode(src: &[u8]) -> Self {
            let mut k = [0_u8; 8];
            let mut d = [0_u8; 4];
            k.copy_from_slice(&src[0..8]);
            d.copy_from_slice(&src[8..12]);
            Self {
                key: u64::from_le_bytes(k),
                doc: u32::from_le_bytes(d),
            }
        }
    }

    #[test]
    fn multi_flush_and_kway_merge_produce_exact_grouped_sorted_records() {
        let spill_root = tempfile::tempdir().expect("temp root");
        // Tiny budget forces multiple staging flushes AND k-way run merges on skewed keys.
        let cfg = SpillConfig::with_memory_budget_bytes(256)
            .with_num_partitions(4)
            .with_spill_dir(spill_root.path());

        let mut input = Vec::new();
        for i in 0_u32..300 {
            // Mix skewed hotspot key (`0`) with distributed keys.
            let key = if i % 3 == 0 {
                0_u64
            } else {
                (i as u64 % 29).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            };
            input.push(TestPair { key, doc: 300 - i });
        }

        let mut sorter = ExternalBucketSorter::<TestPair>::new(cfg).expect("valid sorter");
        sorter.extend(input.iter().copied()).expect("ingest");

        let mut out = Vec::new();
        let stats = sorter
            .finish_sorted(|rec| {
                out.push(rec);
                Ok(())
            })
            .expect("finish sorted");

        assert_eq!(stats.records_ingested, input.len());
        assert!(
            stats.flush_count > 5,
            "expected multiple spills, got {}",
            stats.flush_count
        );
        assert!(
            stats.merge_runs_created > 0,
            "expected k-way merge on skewed partition"
        );
        assert_eq!(out.len(), input.len());

        // Verify equal keys arrive contiguously and in strictly ascending doc order,
        // and multiset matches input identically.
        let mut seen_keys = std::collections::HashSet::new();
        let mut prev: Option<TestPair> = None;
        for &rec in &out {
            if let Some(p) = prev {
                if rec.key == p.key {
                    assert!(rec.doc >= p.doc, "same-key records not sorted ascending");
                } else {
                    assert!(
                        seen_keys.insert(p.key),
                        "key {} appeared in multiple non-contiguous runs",
                        p.key
                    );
                }
            }
            prev = Some(rec);
        }

        let mut expected = input;
        expected.sort_unstable();
        out.sort_unstable();
        assert_eq!(out, expected);
    }
}
