//! Core abstractions, data models, policies, and utilities for `corpus-dedup-rs`.
//!
//! This crate defines the shared non-destructive row-level tagging primitives
//! used across the exact, fuzzy (MinHash + LSH), semantic, and Arrow layers.

pub mod error;
pub mod policy;
pub mod traits;
pub mod types;

pub use error::{DedupError, Result};
pub use policy::{BuiltInPolicy, HighestQuality, LongestDoc, LowestId, WinnerPolicy};
pub use traits::Deduplicator;
pub use types::{validate_doc_batch, DedupDecision, DedupTier, DocId, DocMeta, DocRecord};
