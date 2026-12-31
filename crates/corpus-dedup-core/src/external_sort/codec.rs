//! Fixed-width binary record encoding trait for out-of-core bucket sorting.

/// Fixed-width sortable record that can be partitioned by hash and spilled to NVMe storage.
///
/// # Contract
/// - All records that must be grouped together (for example, equal 128-bit exact digests or
///   equal `(band_id, bucket_hash)` LSH keys) **must** return the exact same [`Self::partition_hash`]
///   so they always route to the same shard partition.
/// - [`Self::encode`] writes exactly [`Self::BYTE_LEN`] bytes and [`Self::decode`] is its exact
///   inverse.
pub trait FixedRecord: Copy + Ord + Send + Sync {
    /// Encoded on-disk width in bytes (must be strictly greater than zero).
    const BYTE_LEN: usize;

    /// Hash key used to route this record to a shard partition (`0..num_partitions`).
    fn partition_hash(&self) -> u64;

    /// Encodes `self` into `dst` (guaranteed `dst.len() == Self::BYTE_LEN`).
    fn encode(&self, dst: &mut [u8]);

    /// Decodes a record from `src` (guaranteed `src.len() == Self::BYTE_LEN`).
    fn decode(src: &[u8]) -> Self;
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct TestRecord {
    pub(crate) key: u64,
    pub(crate) doc: u32,
}

#[cfg(test)]
impl FixedRecord for TestRecord {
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
