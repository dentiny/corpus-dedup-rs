//! Document identity, metadata, borrowed input records, and batch validation.

use std::collections::HashSet;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{DedupError, Result};

/// Stable 64-bit document identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct DocId(pub u64);

impl DocId {
    /// Wraps a raw `u64` identifier.
    #[inline]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    /// Returns the underlying `u64` identifier.
    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

impl From<u64> for DocId {
    #[inline]
    fn from(value: u64) -> Self {
        Self(value)
    }
}

impl From<DocId> for u64 {
    #[inline]
    fn from(value: DocId) -> Self {
        value.0
    }
}

impl fmt::Display for DocId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Lightweight metadata attached to a document for winner election and auditing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DocMeta {
    /// Unique identifier of the document.
    pub id: DocId,
    /// Document length in UTF-8 bytes.
    pub byte_len: usize,
    /// Optional scalar quality score (higher is better when using quality-based winner policies).
    pub quality_score: Option<f32>,
}

impl DocMeta {
    /// Creates metadata for a document with no quality score.
    #[inline]
    pub const fn new(id: DocId, byte_len: usize) -> Self {
        Self {
            id,
            byte_len,
            quality_score: None,
        }
    }

    /// Attaches a quality score to this metadata record.
    #[inline]
    pub const fn with_quality_score(mut self, quality_score: f32) -> Self {
        self.quality_score = Some(quality_score);
        self
    }

    /// Validates metadata invariants (fail-closed on non-finite quality scores).
    pub fn validate(&self) -> Result<()> {
        if let Some(score) = self.quality_score {
            if !score.is_finite() {
                return Err(DedupError::invalid_input(format!(
                    "doc {} has non-finite quality_score: {score}",
                    self.id
                )));
            }
        }
        Ok(())
    }
}

/// Borrowed document record passed into deduplicators.
///
/// Carries lightweight [`DocMeta`], borrowed UTF-8 text, and an optional borrowed
/// dense `f32` embedding vector for semantic deduplication.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DocRecord<'a> {
    /// Document metadata used for identity and winner election.
    pub meta: DocMeta,
    /// Borrowed UTF-8 text content (may be empty for embedding-only semantic runs).
    pub text: &'a str,
    /// Optional dense embedding vector for semantic deduplication.
    pub embedding: Option<&'a [f32]>,
}

impl<'a> DocRecord<'a> {
    /// Builds a text-only document record with `byte_len = text.len()`.
    #[inline]
    pub const fn from_text(id: DocId, text: &'a str) -> Self {
        Self {
            meta: DocMeta::new(id, text.len()),
            text,
            embedding: None,
        }
    }

    /// Builds a document record from explicit metadata and borrowed text.
    #[inline]
    pub const fn with_meta(meta: DocMeta, text: &'a str) -> Self {
        Self {
            meta,
            text,
            embedding: None,
        }
    }

    /// Builds an embedding-only document record for semantic deduplication.
    #[inline]
    pub const fn from_embedding(meta: DocMeta, embedding: &'a [f32]) -> Self {
        Self {
            meta,
            text: "",
            embedding: Some(embedding),
        }
    }

    /// Attaches a quality score to the underlying [`DocMeta`].
    #[inline]
    pub const fn with_quality_score(mut self, quality_score: f32) -> Self {
        self.meta = self.meta.with_quality_score(quality_score);
        self
    }

    /// Attaches a dense embedding slice to this record.
    #[inline]
    pub const fn with_embedding(mut self, embedding: &'a [f32]) -> Self {
        self.embedding = Some(embedding);
        self
    }
}

/// Validates a batch of [`DocRecord`]s for unique [`DocId`]s and valid metadata.
pub fn validate_doc_batch(docs: &[DocRecord<'_>]) -> Result<()> {
    let mut seen = HashSet::with_capacity(docs.len());
    for doc in docs {
        doc.meta.validate()?;
        if !seen.insert(doc.meta.id) {
            return Err(DedupError::DuplicateDocId(doc.meta.id));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{validate_doc_batch, DocId, DocMeta, DocRecord};
    use crate::error::DedupError;

    #[test]
    fn doc_id_conversions_and_display() {
        let id = DocId::from(99_u64);
        assert_eq!(id.as_u64(), 99);
        assert_eq!(u64::from(id), 99);
        assert_eq!(id.to_string(), "99");
    }

    #[test]
    fn doc_meta_rejects_non_finite_quality_scores() {
        assert!(DocMeta::new(DocId(1), 100)
            .with_quality_score(0.95)
            .validate()
            .is_ok());
        assert!(DocMeta::new(DocId(2), 100)
            .with_quality_score(f32::NAN)
            .validate()
            .is_err());
        assert!(DocMeta::new(DocId(3), 100)
            .with_quality_score(f32::INFINITY)
            .validate()
            .is_err());
    }

    #[test]
    fn validate_doc_batch_rejects_duplicate_ids_and_nan_scores() {
        let docs = [
            DocRecord::from_text(DocId(1), "hello"),
            DocRecord::from_text(DocId(2), "world").with_quality_score(0.8),
        ];
        assert!(validate_doc_batch(&docs).is_ok());

        let dup_docs = [
            DocRecord::from_text(DocId(7), "a"),
            DocRecord::from_text(DocId(7), "b"),
        ];
        assert!(matches!(
            validate_doc_batch(&dup_docs),
            Err(DedupError::DuplicateDocId(DocId(7)))
        ));

        let nan_docs = [DocRecord::from_text(DocId(1), "a").with_quality_score(f32::NEG_INFINITY)];
        assert!(matches!(
            validate_doc_batch(&nan_docs),
            Err(DedupError::InvalidInput { .. })
        ));
    }
}
