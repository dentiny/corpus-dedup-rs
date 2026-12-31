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
