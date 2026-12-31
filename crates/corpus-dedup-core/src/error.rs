//! Fail-closed error types for deduplication operations.

use thiserror::Error;

use crate::dedup::DocId;

/// Result alias using [`DedupError`].
pub type Result<T> = std::result::Result<T, DedupError>;

/// Errors produced by deduplication configuration, validation, or execution.
#[derive(Debug, Error)]
pub enum DedupError {
    /// Invalid deduplicator or pipeline configuration parameter.
    #[error("invalid configuration: {message}")]
    InvalidConfig {
        /// Human-readable description of the configuration violation.
        message: String,
    },

    /// Duplicate [`DocId`] encountered within a single input batch.
    #[error("duplicate document id in input batch: {0}")]
    DuplicateDocId(DocId),

    /// Malformed or inconsistent input payload (e.g., non-finite scores or mismatched dimensions).
    #[error("invalid input: {message}")]
    InvalidInput {
        /// Human-readable description of the input error.
        message: String,
    },

    /// Output decision violated structural invariants (fail-closed guard).
    #[error("invalid deduplication decision for doc {doc_id}: {message}")]
    InvalidDecision {
        /// Document identifier whose decision violated invariants.
        doc_id: DocId,
        /// Human-readable description of the invariant violation.
        message: String,
    },

    /// Input size exceeded the capacity of an internal fixed-width index (such as `u32`).
    #[error("capacity exceeded: got {count} items, maximum supported is {max}")]
    CapacityExceeded {
        /// Number of items supplied.
        count: usize,
        /// Maximum supported capacity.
        max: usize,
    },

    /// Underlying filesystem or spill I/O failure.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
}

impl DedupError {
    /// Creates an [`DedupError::InvalidConfig`] with the given message.
    pub fn invalid_config(message: impl Into<String>) -> Self {
        Self::InvalidConfig {
            message: message.into(),
        }
    }

    /// Creates an [`DedupError::InvalidInput`] with the given message.
    pub fn invalid_input(message: impl Into<String>) -> Self {
        Self::InvalidInput {
            message: message.into(),
        }
    }

    /// Creates an [`DedupError::InvalidDecision`] for a specific document.
    pub fn invalid_decision(doc_id: DocId, message: impl Into<String>) -> Self {
        Self::InvalidDecision {
            doc_id,
            message: message.into(),
        }
    }
}
