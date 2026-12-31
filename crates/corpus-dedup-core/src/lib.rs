//! Core abstractions, data models, policies, and utilities for `corpus-dedup-rs`.
//!
//! This crate defines the shared non-destructive row-level tagging primitives
//! used across the exact, fuzzy (MinHash + LSH), semantic, and Arrow layers.

pub mod dedup;
pub mod error;
pub mod external_sort;
pub mod policy;
pub mod util;

pub use dedup::{
    assign_cluster_decisions, init_unique_decisions, validate_decisions, validate_doc_batch,
    DedupDecision, DedupTier, Deduplicator, DocId, DocMeta, DocRecord,
};
pub use error::{DedupError, Result};
pub use external_sort::{
    ExternalBucketSorter, FixedRecord, SpillConfig, SpillReader, SpillStats, SpillWriter,
};
pub use policy::{BuiltInPolicy, HighestQuality, LongestDoc, LowestId, WinnerPolicy};
pub use util::{check_u32_capacity, fast_range, mix64, SplitMix64};
