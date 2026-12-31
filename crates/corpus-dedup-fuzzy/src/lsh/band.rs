//! LSH band hashing and compact sortable `(band_id, bucket_hash, doc_index)` records.

use corpus_dedup_core::{DedupError, FixedRecord, Result};
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_64_with_seed;

use crate::minhash::MinHashSignature;

use super::config::LshConfig;

/// Identifies a single LSH bucket isolated to a specific band.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BandKey {
    /// Zero-based LSH band index (`0..num_bands`).
    pub band_id: u16,
    /// Deterministic 64-bit `XXH3-64` hash of the band's MinHash row slice.
    pub bucket_hash: u64,
}

/// Compact sortable LSH bucket membership entry (`16` bytes on 64-bit targets).
///
/// Field ordering `(band_id, bucket_hash, doc_index)` makes sorting directly group
/// identical buckets in ascending `doc_index` order so the star-graph hub is always
/// the first element of each bucket run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BandEntry {
    /// Zero-based LSH band index (`0..num_bands`).
    pub band_id: u16,
    /// Deterministic 64-bit `XXH3-64` hash of the band's MinHash row slice.
    pub bucket_hash: u64,
    /// Dense document index (`0..N`) within the input batch.
    pub doc_index: u32,
}

impl BandEntry {
    /// Creates a new [`BandEntry`].
    #[inline]
    pub const fn new(band_id: u16, bucket_hash: u64, doc_index: u32) -> Self {
        Self {
            band_id,
            bucket_hash,
            doc_index,
        }
    }

    /// Returns the `(band_id, bucket_hash)` key of this entry.
    #[inline]
    pub const fn key(self) -> BandKey {
        BandKey {
            band_id: self.band_id,
            bucket_hash: self.bucket_hash,
        }
    }
}

impl FixedRecord for BandEntry {
    const BYTE_LEN: usize = 14;

    #[inline]
    fn partition_hash(&self) -> u64 {
        self.bucket_hash
    }

    #[inline]
    fn encode(&self, dst: &mut [u8]) {
        dst[0..2].copy_from_slice(&self.band_id.to_le_bytes());
        dst[2..10].copy_from_slice(&self.bucket_hash.to_le_bytes());
        dst[10..14].copy_from_slice(&self.doc_index.to_le_bytes());
    }

    #[inline]
    fn decode(src: &[u8]) -> Self {
        let mut band = [0_u8; 2];
        let mut hash = [0_u8; 8];
        let mut doc = [0_u8; 4];
        band.copy_from_slice(&src[0..2]);
        hash.copy_from_slice(&src[2..10]);
        doc.copy_from_slice(&src[10..14]);
        Self {
            band_id: u16::from_le_bytes(band),
            bucket_hash: u64::from_le_bytes(hash),
            doc_index: u32::from_le_bytes(doc),
        }
    }
}

/// Hashes a single LSH band slice into a deterministic 64-bit `bucket_hash`.
///
/// Seeds `XXH3-64` with `band_id` so identical row values in different bands map to
/// independent hash values, preventing cross-band skew during external partitioning.
#[inline]
pub fn hash_band(band_id: u16, rows: &[u64]) -> u64 {
    const STACK_ROWS: usize = 32;
    let byte_len = std::mem::size_of_val(rows);
    if rows.len() <= STACK_ROWS {
        let mut stack_buf = [0_u8; STACK_ROWS * 8];
        for (i, &v) in rows.iter().enumerate() {
            stack_buf[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
        }
        xxh3_64_with_seed(&stack_buf[..byte_len], band_id as u64)
    } else {
        let mut heap_buf = Vec::with_capacity(byte_len);
        for &v in rows {
            heap_buf.extend_from_slice(&v.to_le_bytes());
        }
        xxh3_64_with_seed(&heap_buf, band_id as u64)
    }
}

/// Appends `config.num_bands` [`BandEntry`] records for `signature` into `out`.
///
/// Fails closed if `signature.len() < config.num_hashes()`.
pub fn emit_signature_bands(
    doc_index: u32,
    signature: &MinHashSignature,
    config: &LshConfig,
    out: &mut Vec<BandEntry>,
) -> Result<()> {
    config.validate()?;
    let required = config.num_hashes();
    if signature.len() < required {
        return Err(DedupError::invalid_input(format!(
            "minhash signature length {} is shorter than required {} ({} bands * {} rows)",
            signature.len(),
            required,
            config.num_bands,
            config.rows_per_band
        )));
    }

    let values = signature.as_slice();
    let r = config.rows_per_band;
    out.reserve(config.num_bands);
    for band_idx in 0..config.num_bands {
        let start = band_idx * r;
        let band_id = band_idx as u16;
        let bucket_hash = hash_band(band_id, &values[start..start + r]);
        out.push(BandEntry::new(band_id, bucket_hash, doc_index));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{emit_signature_bands, hash_band, BandEntry};
    use crate::lsh::config::LshConfig;
    use crate::minhash::MinHashSignature;

    #[test]
    fn hash_band_is_deterministic_and_isolates_distinct_bands() {
        let rows = [1_u64, 2, 3, 4, 5];
        let h0 = hash_band(0, &rows);
        let h1 = hash_band(1, &rows);
        assert_eq!(h0, hash_band(0, &rows));
        assert_ne!(h0, h1);

        // Exercise heap path (> 32 rows per band).
        let long_rows: Vec<u64> = (0..40).collect();
        assert_eq!(hash_band(3, &long_rows), hash_band(3, &long_rows));
    }

    #[test]
    fn emit_signature_bands_validates_length_and_emits_expected_count() {
        let cfg = LshConfig::new(4, 3).expect("valid config");
        let short_sig = MinHashSignature::new(vec![1; 11]);
        let mut out = Vec::new();
        assert!(emit_signature_bands(0, &short_sig, &cfg, &mut out).is_err());

        let sig = MinHashSignature::new((0..12).collect());
        emit_signature_bands(7, &sig, &cfg, &mut out).expect("valid signature");
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|e| e.doc_index == 7));
        assert_eq!(out[0].band_id, 0);
        assert_eq!(out[3].band_id, 3);
        assert_eq!(std::mem::size_of::<BandEntry>(), 16);
    }
}
