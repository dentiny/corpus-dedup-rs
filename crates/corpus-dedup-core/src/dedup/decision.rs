//! Non-destructive row-level deduplication tier and decision types.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{DedupError, Result};
use crate::policy::WinnerPolicy;

use super::document::{DocId, DocRecord};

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
    /// Optional D4 cluster-density reweighting factor for downstream sampling (`(0.0, 1.0]` for
    /// surviving representatives, `0.0` for duplicates, `None` when semantic weighting is disabled).
    ///
    /// Reference: [D4: Improving LLM Pretraining via Document De-Duplication and Diversification
    /// (Tirumala et al., NeurIPS 2023)](https://arxiv.org/abs/2308.12284).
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

/// Initializes a 1:1 aligned vector of singleton [`DedupDecision::unique`] entries for `docs`.
pub fn init_unique_decisions(docs: &[DocRecord<'_>]) -> Vec<DedupDecision> {
    docs.iter()
        .map(|doc| DedupDecision::unique(doc.meta.id))
        .collect()
}

/// Elects the winning representative from `indices` (dense indices into `docs`) using `policy`
/// and writes representative / duplicate [`DedupDecision`] entries into `decisions`.
///
/// No-op for clusters with fewer than 2 members.
pub fn assign_cluster_decisions<P: WinnerPolicy>(
    indices: &[usize],
    docs: &[DocRecord<'_>],
    tier: DedupTier,
    policy: &P,
    decisions: &mut [DedupDecision],
) {
    if indices.len() < 2 {
        return;
    }

    let mut winner_idx = indices[0];
    for &cand in &indices[1..] {
        if policy.is_better(&docs[cand].meta, &docs[winner_idx].meta) {
            winner_idx = cand;
        }
    }

    let winner_id = docs[winner_idx].meta.id;
    let cluster_id = winner_id.as_u64();
    for &idx in indices {
        let doc_id = docs[idx].meta.id;
        decisions[idx] = if idx == winner_idx {
            DedupDecision::representative(doc_id, cluster_id)
        } else {
            DedupDecision::duplicate(doc_id, tier, cluster_id, winner_id)
        };
    }
}

/// Validates that `decisions` is strictly 1:1 aligned with `docs` and every decision
/// satisfies [`DedupDecision::validate`].
pub fn validate_decisions(docs: &[DocRecord<'_>], decisions: &[DedupDecision]) -> Result<()> {
    if decisions.len() != docs.len() {
        return Err(DedupError::invalid_input(format!(
            "decision count {} does not match document count {}",
            decisions.len(),
            docs.len()
        )));
    }
    for (doc, decision) in docs.iter().zip(decisions.iter()) {
        if decision.doc_id != doc.meta.id {
            return Err(DedupError::invalid_decision(
                decision.doc_id,
                format!("expected aligned doc_id {}", doc.meta.id),
            ));
        }
        decision.validate()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{DedupDecision, DedupTier};
    use crate::dedup::DocId;
    use crate::error::DedupError;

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
