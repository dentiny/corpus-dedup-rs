//! Buffered binary shard reader for fixed-width external-sort records.

use std::fs::File;
use std::io::{BufReader, Read};
use std::marker::PhantomData;
use std::path::Path;

use crate::error::Result;

use super::codec::FixedRecord;

/// Sequential buffered reader for fixed-width [`FixedRecord`] spill shard files.
pub struct SpillReader<R: FixedRecord> {
    reader: BufReader<File>,
    decode_buf: Vec<u8>,
    _marker: PhantomData<R>,
}

impl<R: FixedRecord> SpillReader<R> {
    /// Opens an existing shard file at `path` for sequential reading.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        Ok(Self {
            reader: BufReader::new(file),
            decode_buf: vec![0_u8; R::BYTE_LEN],
            _marker: PhantomData,
        })
    }

    /// Reads the next record from the shard, returning `Ok(None)` at clean EOF.
    ///
    /// Fails closed with `UnexpectedEof` if trailing partial bytes remain.
    pub fn read_next(&mut self) -> Result<Option<R>> {
        let mut read = 0_usize;
        while read < self.decode_buf.len() {
            let n = self.reader.read(&mut self.decode_buf[read..])?;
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
        Ok(Some(R::decode(&self.decode_buf)))
    }

    /// Reads exactly `count` records into `out`, clearing `out` first.
    pub fn read_exact_into(&mut self, count: usize, out: &mut Vec<R>) -> Result<()> {
        out.clear();
        out.reserve(count);
        for _ in 0..count {
            self.reader.read_exact(&mut self.decode_buf)?;
            out.push(R::decode(&self.decode_buf));
        }
        Ok(())
    }

    /// Opens `path` and loads all `count` fixed-width records into a `Vec<R>`.
    pub fn read_all(path: &Path, count: usize) -> Result<Vec<R>> {
        let mut reader = Self::open(path)?;
        let mut records = Vec::with_capacity(count);
        reader.read_exact_into(count, &mut records)?;
        Ok(records)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::SpillReader;
    use crate::external_sort::{FixedRecord, SpillWriter};

    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    struct SampleRec(u64, u32);

    impl FixedRecord for SampleRec {
        const BYTE_LEN: usize = 12;

        fn partition_hash(&self) -> u64 {
            self.0
        }

        fn encode(&self, dst: &mut [u8]) {
            dst[0..8].copy_from_slice(&self.0.to_le_bytes());
            dst[8..12].copy_from_slice(&self.1.to_le_bytes());
        }

        fn decode(src: &[u8]) -> Self {
            let mut a = [0_u8; 8];
            let mut b = [0_u8; 4];
            a.copy_from_slice(&src[0..8]);
            b.copy_from_slice(&src[8..12]);
            Self(u64::from_le_bytes(a), u32::from_le_bytes(b))
        }
    }

    #[test]
    fn writer_and_reader_roundtrip_append_and_reject_truncated_tail() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("shard.bin");

        let mut writer = SpillWriter::<SampleRec>::create(&path).expect("create");
        writer
            .write_slice(&[SampleRec(10, 1), SampleRec(20, 2)])
            .expect("write slice");
        writer.finish().expect("finish create");

        let mut appender = SpillWriter::<SampleRec>::append(&path).expect("append");
        appender
            .write_record(&SampleRec(30, 3))
            .expect("append rec");
        appender.finish().expect("finish append");

        let all = SpillReader::<SampleRec>::read_all(&path, 3).expect("read all");
        assert_eq!(
            all,
            vec![SampleRec(10, 1), SampleRec(20, 2), SampleRec(30, 3)]
        );

        // Append 5 trailing bytes to simulate a truncated shard and verify fail-closed error.
        let mut raw = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .expect("open raw");
        raw.write_all(&[1, 2, 3, 4, 5]).expect("corrupt tail");
        drop(raw);

        let mut reader = SpillReader::<SampleRec>::open(&path).expect("open");
        assert_eq!(reader.read_next().expect("rec 1"), Some(SampleRec(10, 1)));
        assert_eq!(reader.read_next().expect("rec 2"), Some(SampleRec(20, 2)));
        assert_eq!(reader.read_next().expect("rec 3"), Some(SampleRec(30, 3)));
        assert!(reader.read_next().is_err());
    }
}
