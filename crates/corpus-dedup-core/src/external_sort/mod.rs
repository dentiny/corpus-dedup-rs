//! Bounded-memory NVMe out-of-core external bucket sorting for billion-scale deduplication.

pub mod codec;
pub mod config;
pub mod partitioner;

pub use codec::FixedRecord;
pub use config::{SpillConfig, SpillStats};
pub use partitioner::ExternalBucketSorter;
