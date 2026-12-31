//! Configuration for MinHash sketching.

use corpus_dedup_core::{DedupError, Result};
use serde::{Deserialize, Serialize};

use crate::shingling::ShingleMode;

/// Default deterministic seed for MinHash permutation generation.
pub const DEFAULT_MINHASH_SEED: u64 = 0x517C_C1B7_2722_0A95;

/// Default MinHash signature length (`20 bands × 13 rows = 260`).
pub const DEFAULT_NUM_HASHES: usize = 260;

/// MinHash sketching algorithm selection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MinHashAlgorithm {
    /// Standard `K`-permutation Universal MinHash modulo Mersenne prime `2^61 - 1`
    /// with 8-wide unrolled lanes (`O(L * K)`).
    #[default]
    Universal,
    /// One-Permutation Hashing with Optimal Densification (`O(L + K)`), ideal for long documents.
    OnePermutation,
}

/// Configuration for [`MinHasher`](crate::MinHasher).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MinHashConfig {
    /// Total number of hash values (`K`) in each MinHash signature.
    pub num_hashes: usize,
    /// Deterministic seed used to generate universal hash coefficients or OPH probes.
    pub seed: u64,
    /// Word or character `n`-gram shingling mode.
    pub shingle_mode: ShingleMode,
    /// Sketching algorithm (`Universal` or `OnePermutation`).
    pub algorithm: MinHashAlgorithm,
}

impl Default for MinHashConfig {
    fn default() -> Self {
        Self {
            num_hashes: DEFAULT_NUM_HASHES,
            seed: DEFAULT_MINHASH_SEED,
            shingle_mode: ShingleMode::default(),
            algorithm: MinHashAlgorithm::Universal,
        }
    }
}

impl MinHashConfig {
    /// Creates a configuration with default settings (`K = 260`, word 5-grams, `Universal`).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the MinHash signature length (`num_hashes`).
    #[inline]
    pub const fn with_num_hashes(mut self, num_hashes: usize) -> Self {
        self.num_hashes = num_hashes;
        self
    }

    /// Sets the deterministic seed for hash parameter generation.
    #[inline]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the shingling mode.
    #[inline]
    pub const fn with_shingle_mode(mut self, shingle_mode: ShingleMode) -> Self {
        self.shingle_mode = shingle_mode;
        self
    }

    /// Sets the sketching algorithm (`Universal` or `OnePermutation`).
    #[inline]
    pub const fn with_algorithm(mut self, algorithm: MinHashAlgorithm) -> Self {
        self.algorithm = algorithm;
        self
    }

    /// Validates configuration invariants (fail-closed).
    pub fn validate(&self) -> Result<()> {
        if self.num_hashes == 0 {
            return Err(DedupError::invalid_config("num_hashes must be > 0"));
        }
        self.shingle_mode.validate()
    }
}
