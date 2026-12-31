//! Core deduplication domain models and operator trait.

pub mod decision;
pub mod deduplicator;
pub mod document;

pub use decision::{DedupDecision, DedupTier};
pub use deduplicator::Deduplicator;
pub use document::{validate_doc_batch, DocId, DocMeta, DocRecord};
