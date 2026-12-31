//! Fail-closed error types for Arrow `RecordBatch` deduplication.

use arrow_schema::ArrowError;
use corpus_dedup_core::DedupError;
use thiserror::Error;

/// Result alias using [`ArrowDedupError`].
pub type ArrowResult<T> = std::result::Result<T, ArrowDedupError>;

/// Errors returned when validating schemas, extracting columns, or tagging Arrow `RecordBatch`es.
#[derive(Debug, Error)]
pub enum ArrowDedupError {
    /// Core deduplication failure.
    #[error("deduplication error: {0}")]
    Dedup(#[from] DedupError),

    /// Apache Arrow array or schema construction failure.
    #[error("arrow error: {0}")]
    Arrow(#[from] ArrowError),

    /// Required input column was not found in the batch schema.
    #[error("missing required column in RecordBatch schema: '{0}'")]
    MissingColumn(String),

    /// Input column has an unsupported Arrow [`DataType`](arrow_schema::DataType).
    #[error("unsupported data type for column '{column}': expected {expected}, got {actual}")]
    UnsupportedColumnType {
        /// Column name in the batch schema.
        column: String,
        /// Expected Arrow data type description.
        expected: &'static str,
        /// Actual Arrow data type found.
        actual: String,
    },

    /// Output tagging column name collides with an existing input column.
    #[error("output column '{0}' already exists in input RecordBatch schema")]
    DuplicateOutputColumn(String),

    /// Malformed column value (e.g., null `doc_id` or null coordinate inside a non-null embedding).
    #[error("invalid value in column '{column}' at row {row}: {message}")]
    InvalidColumnValue {
        /// Column name in the batch schema.
        column: String,
        /// Zero-based row index inside the `RecordBatch`.
        row: usize,
        /// Human-readable description of the violation.
        message: String,
    },
}
