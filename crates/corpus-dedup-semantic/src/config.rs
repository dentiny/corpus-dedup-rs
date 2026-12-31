//! Configuration for Tier 3 semantic deduplication (SemDeDup + D4 weighting).

use corpus_dedup_core::{DedupError, Result};
use serde::{Deserialize, Serialize};

/// Default cosine similarity threshold for semantic duplicate detection (`0.92`).
pub const DEFAULT_COSINE_THRESHOLD: f32 = 0.92;

/// Default number of spherical K-Means macro-clusters.
pub const DEFAULT_NUM_CLUSTERS: usize = 64;

/// Default maximum K-Means iterations.
pub const DEFAULT_MAX_KMEANS_ITERS: usize = 20;

/// Default deterministic seed for K-Means++ initialization and mini-batch sampling.
pub const DEFAULT_SEMANTIC_SEED: u64 = 0x243F_6A88_85A3_08D3;

/// Default D4 inverse-density exponent (`alpha = 0.5`, i.e., `1 / sqrt(cluster_size)`).
pub const DEFAULT_D4_ALPHA: f32 = 0.5;

/// Tie-breaking preference using distance to the K-Means centroid when [`WinnerPolicy`](corpus_dedup_core::WinnerPolicy)
/// considers two cluster members equal.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CentroidTieBreak {
    /// Prefer documents closer to the cluster centroid (most prototypical representative).
    #[default]
    CloserToCentroid,
    /// Prefer documents farther from the cluster centroid (maximizes SemDeDup diversity).
    FartherFromCentroid,
}

/// Configuration for [`SemanticDeduplicator`](crate::SemanticDeduplicator).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SemanticConfig {
    /// Cosine similarity threshold in `[-1.0, 1.0]` above which two documents in the same
    /// K-Means cluster are considered semantic duplicates (default `0.92`).
    pub cosine_threshold: f32,
    /// Target number of spherical K-Means clusters (`K`); automatically clamped to `<= N`.
    pub num_clusters: usize,
    /// Maximum number of Lloyd / Mini-Batch K-Means iterations.
    pub max_kmeans_iters: usize,
    /// Optional Mini-Batch K-Means batch size (`None` runs exact Lloyd iterations).
    pub mini_batch_size: Option<usize>,
    /// Deterministic PRNG seed for K-Means++ initialization and mini-batch sampling.
    pub seed: u64,
    /// Optional upper bound on representatives compared per document inside a single cluster
    /// (protects against quadratic blow-up on pathological mega-clusters).
    pub max_reps_per_cluster: Option<usize>,
    /// Tie-breaker by centroid similarity when `WinnerPolicy::compare` returns `Ordering::Equal`.
    pub centroid_tie_break: CentroidTieBreak,
    /// D4 cluster-density decay exponent `alpha >= 0.0` (`weight = cluster_size^(-alpha)`).
    pub d4_alpha: f32,
    /// Minimum batch size before parallelizing K-Means assignments and intra-cluster dedup with Rayon.
    pub parallel_threshold: usize,
}

impl Default for SemanticConfig {
    fn default() -> Self {
        Self {
            cosine_threshold: DEFAULT_COSINE_THRESHOLD,
            num_clusters: DEFAULT_NUM_CLUSTERS,
            max_kmeans_iters: DEFAULT_MAX_KMEANS_ITERS,
            mini_batch_size: None,
            seed: DEFAULT_SEMANTIC_SEED,
            max_reps_per_cluster: None,
            centroid_tie_break: CentroidTieBreak::CloserToCentroid,
            d4_alpha: DEFAULT_D4_ALPHA,
            parallel_threshold: 256,
        }
    }
}

impl SemanticConfig {
    /// Creates a default semantic deduplication configuration (`threshold = 0.92`, `K = 64`).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the cosine similarity duplicate threshold.
    #[inline]
    pub const fn with_cosine_threshold(mut self, cosine_threshold: f32) -> Self {
        self.cosine_threshold = cosine_threshold;
        self
    }

    /// Sets the number of K-Means macro-clusters.
    #[inline]
    pub const fn with_num_clusters(mut self, num_clusters: usize) -> Self {
        self.num_clusters = num_clusters;
        self
    }

    /// Sets the maximum number of K-Means iterations.
    #[inline]
    pub const fn with_max_kmeans_iters(mut self, max_kmeans_iters: usize) -> Self {
        self.max_kmeans_iters = max_kmeans_iters;
        self
    }

    /// Enables Mini-Batch K-Means with the given batch size (`None` restores full Lloyd).
    #[inline]
    pub const fn with_mini_batch_size(mut self, mini_batch_size: Option<usize>) -> Self {
        self.mini_batch_size = mini_batch_size;
        self
    }

    /// Sets the deterministic PRNG seed.
    #[inline]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Caps representative comparisons inside each K-Means cluster.
    #[inline]
    pub const fn with_max_reps_per_cluster(mut self, max_reps: Option<usize>) -> Self {
        self.max_reps_per_cluster = max_reps;
        self
    }

    /// Sets the centroid distance tie-breaking strategy.
    #[inline]
    pub const fn with_centroid_tie_break(mut self, tie_break: CentroidTieBreak) -> Self {
        self.centroid_tie_break = tie_break;
        self
    }

    /// Sets the D4 cluster-density reweighting exponent `alpha >= 0.0`.
    #[inline]
    pub const fn with_d4_alpha(mut self, d4_alpha: f32) -> Self {
        self.d4_alpha = d4_alpha;
        self
    }

    /// Sets the Rayon parallelism threshold.
    #[inline]
    pub const fn with_parallel_threshold(mut self, parallel_threshold: usize) -> Self {
        self.parallel_threshold = parallel_threshold;
        self
    }

    /// Validates configuration invariants (fail-closed).
    pub fn validate(&self) -> Result<()> {
        if !self.cosine_threshold.is_finite() || !(-1.0..=1.0).contains(&self.cosine_threshold) {
            return Err(DedupError::invalid_config(format!(
                "cosine_threshold must be finite and in [-1.0, 1.0], got {}",
                self.cosine_threshold
            )));
        }
        if self.num_clusters == 0 {
            return Err(DedupError::invalid_config("num_clusters must be > 0"));
        }
        if self.max_kmeans_iters == 0 {
            return Err(DedupError::invalid_config("max_kmeans_iters must be > 0"));
        }
        if matches!(self.mini_batch_size, Some(0)) {
            return Err(DedupError::invalid_config(
                "mini_batch_size must be > 0 when set",
            ));
        }
        if matches!(self.max_reps_per_cluster, Some(0)) {
            return Err(DedupError::invalid_config(
                "max_reps_per_cluster must be > 0 when set",
            ));
        }
        if !self.d4_alpha.is_finite() || self.d4_alpha < 0.0 {
            return Err(DedupError::invalid_config(format!(
                "d4_alpha must be finite and >= 0.0, got {}",
                self.d4_alpha
            )));
        }
        Ok(())
    }
}
