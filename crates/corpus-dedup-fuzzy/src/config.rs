//! End-to-end configuration for Tier 2 fuzzy deduplication.

use corpus_dedup_core::{DedupError, Result, SpillConfig};
use serde::{Deserialize, Serialize};

use crate::lsh::LshConfig;
use crate::minhash::MinHashConfig;

/// Configuration combining MinHash sketching, LSH banding, parallelism, optional
/// non-transitive rescue, and optional NVMe out-of-core spilling for
/// [`FuzzyDeduplicator`](crate::FuzzyDeduplicator).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FuzzyConfig {
    /// MinHash sketching parameters (signature length, seed, shingling, Universal vs. OPH).
    pub minhash: MinHashConfig,
    /// LSH banding parameters (`num_bands`, `rows_per_band`, hot-bucket protection).
    pub lsh: LshConfig,
    /// Optional minimum MinHash-estimated Jaccard threshold for non-transitive rescue.
    ///
    /// When `Some(threshold)`, cluster members whose estimated Jaccard against elected
    /// cluster representatives falls below `threshold` are promoted back to surviving
    /// representatives, breaking false `A ≈ B, B ≈ C` transitive chains.
    pub non_transitive_rescue_threshold: Option<f64>,
    /// Minimum batch size before parallelizing sketching, sorting, and lock-free DSU via Rayon.
    pub parallel_threshold: usize,
    /// Optional NVMe out-of-core external bucket sorter configuration for bounded-RAM scaling.
    pub spill: Option<SpillConfig>,
}

impl Default for FuzzyConfig {
    fn default() -> Self {
        Self {
            minhash: MinHashConfig::default(),
            lsh: LshConfig::default(),
            non_transitive_rescue_threshold: None,
            parallel_threshold: 1024,
            spill: None,
        }
    }
}

impl FuzzyConfig {
    /// Creates a default fuzzy configuration (`K = 260`, `20 × 13` LSH, word 5-grams).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a configuration automatically aligned to `target_jaccard` using `num_hashes`.
    pub fn from_threshold(target_jaccard: f64, num_hashes: usize) -> Result<Self> {
        let lsh = LshConfig::from_threshold(target_jaccard, num_hashes)?;
        let minhash = MinHashConfig::new().with_num_hashes(lsh.num_hashes());
        let cfg = Self {
            minhash,
            lsh,
            ..Self::default()
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Replaces the MinHash configuration.
    #[inline]
    pub fn with_minhash(mut self, minhash: MinHashConfig) -> Self {
        self.minhash = minhash;
        self
    }

    /// Replaces the LSH configuration.
    #[inline]
    pub fn with_lsh(mut self, lsh: LshConfig) -> Self {
        self.lsh = lsh;
        self
    }

    /// Enables non-transitive rescue with the given minimum estimated Jaccard threshold.
    #[inline]
    pub fn with_non_transitive_rescue(mut self, min_jaccard: f64) -> Self {
        self.non_transitive_rescue_threshold = Some(min_jaccard);
        self
    }

    /// Sets the batch size threshold for parallel Rayon execution.
    #[inline]
    pub fn with_parallel_threshold(mut self, parallel_threshold: usize) -> Self {
        self.parallel_threshold = parallel_threshold;
        self
    }

    /// Enables bounded-RAM NVMe out-of-core bucket sorting using `spill`.
    #[inline]
    pub fn with_spill(mut self, spill: SpillConfig) -> Self {
        self.spill = Some(spill);
        self
    }

    /// Validates all cross-component invariants (fail-closed).
    pub fn validate(&self) -> Result<()> {
        self.minhash.validate()?;
        self.lsh.validate()?;
        let required = self.lsh.num_hashes();
        if self.minhash.num_hashes < required {
            return Err(DedupError::invalid_config(format!(
                "minhash.num_hashes ({}) must be >= lsh.num_bands * lsh.rows_per_band ({required})",
                self.minhash.num_hashes
            )));
        }
        if let Some(t) = self.non_transitive_rescue_threshold {
            if !t.is_finite() || !(0.0..=1.0).contains(&t) {
                return Err(DedupError::invalid_config(format!(
                    "non_transitive_rescue_threshold must be finite and in [0, 1], got {t}"
                )));
            }
        }
        if let Some(ref spill) = self.spill {
            spill.validate()?;
        }
        Ok(())
    }
}
