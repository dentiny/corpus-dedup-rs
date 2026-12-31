//! Summary statistics and output envelope emitted by [`DedupPipeline`](crate::DedupPipeline).

use corpus_dedup_core::{DedupDecision, DedupTier};
use serde::{Deserialize, Serialize};

/// Per-tier duplicate breakdown computed from a completed pipeline run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineStats {
    /// Total input documents evaluated (conserved 1:1 in `decisions`).
    pub total_docs: usize,
    /// Surviving unique / representative documents (`is_duplicate == false`).
    pub kept_docs: usize,
    /// Documents flagged by Tier 1 (`Exact`).
    pub exact_duplicates: usize,
    /// Documents flagged by Tier 2 (`Fuzzy`).
    pub fuzzy_duplicates: usize,
    /// Documents flagged by Tier 3 (`Semantic`).
    pub semantic_duplicates: usize,
}

impl PipelineStats {
    /// Aggregates [`PipelineStats`] from a slice of [`DedupDecision`] records.
    pub fn from_decisions(decisions: &[DedupDecision]) -> Self {
        let mut stats = Self {
            total_docs: decisions.len(),
            ..Self::default()
        };
        for d in decisions {
            if !d.is_duplicate {
                stats.kept_docs += 1;
            } else {
                match d.tier {
                    Some(DedupTier::Exact) => stats.exact_duplicates += 1,
                    Some(DedupTier::Fuzzy) => stats.fuzzy_duplicates += 1,
                    Some(DedupTier::Semantic) => stats.semantic_duplicates += 1,
                    None => {}
                }
            }
        }
        stats
    }

    /// Total documents marked as duplicates across all tiers.
    #[inline]
    pub const fn total_duplicates(&self) -> usize {
        self.exact_duplicates + self.fuzzy_duplicates + self.semantic_duplicates
    }

    /// Fraction of input documents flagged as duplicates (`0.0` for empty input).
    #[inline]
    pub fn dedup_ratio(&self) -> f64 {
        if self.total_docs == 0 {
            0.0
        } else {
            self.total_duplicates() as f64 / self.total_docs as f64
        }
    }
}

/// Complete output of [`DedupPipeline::run`](crate::DedupPipeline::run), combining 1:1
/// aligned decisions with per-tier summary statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineOutput {
    /// Row-aligned non-destructive tagging decisions (`decisions.len() == docs.len()`).
    pub decisions: Vec<DedupDecision>,
    /// Aggregated per-tier counts and deduplication ratio.
    pub stats: PipelineStats,
}
