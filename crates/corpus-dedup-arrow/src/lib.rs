//! Standalone Apache Arrow v59 zero-copy `RecordBatch` deduplication operators
//! (zero Parquet dependencies).
//!
//! Reads `Utf8` / `LargeUtf8` / `Utf8View` text columns and `FixedSizeList(Float32)`
//! embedding columns without copying payload buffers, retains all input columns via
//! `Arc::clone`, and appends non-destructive tagging columns (`dedup_is_duplicate`,
//! `dedup_tier`, `dedup_cluster_id`, `duplicate_of`, and optional `dedup_d4_weight`).

pub mod builder;
pub mod columns;
pub mod config;
pub mod error;
pub mod operator;

pub use config::{ArrowConfig, OutputColumnNames};
pub use error::{ArrowDedupError, ArrowResult};
pub use operator::{ArrowDeduplicator, RecordBatchDeduplicator};
