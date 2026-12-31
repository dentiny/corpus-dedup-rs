//! Core domain types for non-destructive row-level deduplication.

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

/// Deduplication stage that marked a document as a duplicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DedupTier {
    /// Tier 1: Exact normalized or raw hash match (128-bit).
    Exact,
    /// Tier 2: Near-duplicate MinHash + LSH cluster match.
    Fuzzy,
    /// Tier 3: Semantic embedding cosine similarity match.
    Semantic,
}

impl DedupTier {
    /// Returns the canonical lowercase string label used in Arrow columns and JSONL output.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Fuzzy => "fuzzy",
            Self::Semantic => "semantic",
        }
    }
}

impl fmt::Display for DedupTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Non-destructive row-level deduplication decision emitted for each input document.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DedupDecision {
    /// Identifier of the evaluated document.
    pub doc_id: DocId,
    /// `true` if this document is a duplicate of another surviving representative.
    pub is_duplicate: bool,
    /// Stage that marked this document as duplicate (`None` for kept representatives).
    pub tier: Option<DedupTier>,
    /// Duplicate cluster identifier (canonically the representative's `DocId`).
    pub cluster_id: u64,
    /// Surviving representative `DocId` when `is_duplicate == true`; `None` otherwise.
    pub duplicate_of: Option<DocId>,
    /// Optional D4 cluster-density reweighting factor for downstream sampling.
    pub d4_weight: Option<f32>,
}

impl DedupDecision {
    /// Creates a decision for a unique document that forms a singleton cluster.
    #[inline]
    pub const fn unique(doc_id: DocId) -> Self {
        Self {
            doc_id,
            is_duplicate: false,
            tier: None,
            cluster_id: doc_id.as_u64(),
            duplicate_of: None,
            d4_weight: None,
        }
    }

    /// Creates a decision for the surviving representative of a cluster.
    #[inline]
    pub const fn representative(doc_id: DocId, cluster_id: u64) -> Self {
        Self {
            doc_id,
            is_duplicate: false,
            tier: None,
            cluster_id,
            duplicate_of: None,
            d4_weight: None,
        }
    }

    /// Creates a decision for a document flagged as a duplicate of `duplicate_of`.
    #[inline]
    pub const fn duplicate(
        doc_id: DocId,
        tier: DedupTier,
        cluster_id: u64,
        duplicate_of: DocId,
    ) -> Self {
        Self {
            doc_id,
            is_duplicate: true,
            tier: Some(tier),
            cluster_id,
            duplicate_of: Some(duplicate_of),
            d4_weight: None,
        }
    }

    /// Attaches a D4 sampling weight to this decision.
    #[inline]
    pub const fn with_d4_weight(mut self, weight: f32) -> Self {
        self.d4_weight = Some(weight);
        self
    }

    /// Validates internal decision invariants (fail-closed).
    pub fn validate(&self) -> Result<()> {
        if self.is_duplicate {
            if self.tier.is_none() {
                return Err(DedupError::invalid_decision(
                    self.doc_id,
                    "duplicate decision must specify a DedupTier",
                ));
            }
            match self.duplicate_of {
                None => {
                    return Err(DedupError::invalid_decision(
                        self.doc_id,
                        "duplicate decision must specify duplicate_of",
                    ));
                }
                Some(rep) if rep == self.doc_id => {
                    return Err(DedupError::invalid_decision(
                        self.doc_id,
                        "document cannot be marked as a duplicate of itself",
                    ));
                }
                Some(_) => {}
            }
        } else {
            if self.tier.is_some() {
                return Err(DedupError::invalid_decision(
                    self.doc_id,
                    "non-duplicate decision must have tier = None",
                ));
            }
            if self.duplicate_of.is_some() {
                return Err(DedupError::invalid_decision(
                    self.doc_id,
                    "non-duplicate decision must have duplicate_of = None",
                ));
            }
        }

        if let Some(weight) = self.d4_weight {
            if !weight.is_finite() || weight < 0.0 {
                return Err(DedupError::invalid_decision(
                    self.doc_id,
                    format!("d4_weight must be finite and non-negative, got {weight}"),
                ));
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{validate_doc_batch, DedupDecision, DedupTier, DocId, DocMeta, DocRecord};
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

    #[test]
    fn decision_constructors_and_validation_invariants() {
        let uniq = DedupDecision::unique(DocId(10)).with_d4_weight(1.0);
        assert!(!uniq.is_duplicate);
        assert_eq!(uniq.cluster_id, 10);
        assert_eq!(uniq.d4_weight, Some(1.0));
        assert!(uniq.validate().is_ok());

        let dup = DedupDecision::duplicate(DocId(11), DedupTier::Fuzzy, 10, DocId(10))
            .with_d4_weight(0.5);
        assert!(dup.is_duplicate);
        assert_eq!(dup.tier, Some(DedupTier::Fuzzy));
        assert_eq!(dup.duplicate_of, Some(DocId(10)));
        assert!(dup.validate().is_ok());

        let self_dup = DedupDecision::duplicate(DocId(10), DedupTier::Exact, 10, DocId(10));
        assert!(matches!(
            self_dup.validate(),
            Err(DedupError::InvalidDecision { .. })
        ));

        let bad_weight = DedupDecision::unique(DocId(10)).with_d4_weight(-0.1);
        assert!(matches!(
            bad_weight.validate(),
            Err(DedupError::InvalidDecision { .. })
        ));

        let missing_tier = DedupDecision {
            doc_id: DocId(12),
            is_duplicate: true,
            tier: None,
            cluster_id: 10,
            duplicate_of: Some(DocId(10)),
            d4_weight: None,
        };
        assert!(missing_tier.validate().is_err());

        let stray_tier = DedupDecision {
            doc_id: DocId(13),
            is_duplicate: false,
            tier: Some(DedupTier::Semantic),
            cluster_id: 13,
            duplicate_of: None,
            d4_weight: None,
        };
        assert!(stray_tier.validate().is_err());
    }

    #[test]
    fn decision_and_tier_serde_roundtrip() {
        let decision = DedupDecision::duplicate(DocId(5), DedupTier::Semantic, 2, DocId(2))
            .with_d4_weight(0.25);
        let json = serde_json::to_string(&decision).expect("serialize decision");
        assert!(json.contains("\"semantic\""));
        let decoded: DedupDecision = serde_json::from_str(&json).expect("deserialize decision");
        assert_eq!(decoded, decision);
    }
}
