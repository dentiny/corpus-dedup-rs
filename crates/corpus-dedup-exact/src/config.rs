//! Configuration options for Tier 1 exact deduplication.

use corpus_dedup_core::{Result, SpillConfig};
use serde::{Deserialize, Serialize};

/// 128-bit hashing algorithm used to fingerprint documents for exact deduplication.
///
/// 128-bit digests eliminate 64-bit birthday-paradox false collisions at billion-document scale.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HashAlgorithm {
    /// Fast SIMD-accelerated non-cryptographic 128-bit hash (`XXH3-128`).
    #[default]
    Xxh3_128,
    /// Cryptographic `BLAKE3` hash truncated to its first 128 bits.
    Blake3,
}

/// Text preprocessing mode applied before hashing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormalizationMode {
    /// Unicode lowercase, punctuation-to-space, and collapsed ASCII whitespace via `decontam-norm`.
    #[default]
    Normalized,
    /// Alphanumeric-only lowercase stream resilient to soft line breaks and reflows.
    CompactAlnum,
    /// Hash raw UTF-8 bytes directly without allocation or normalization.
    Raw,
}

/// Configuration for [`ExactDeduplicator`](crate::ExactDeduplicator).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExactConfig {
    /// 128-bit digest algorithm.
    pub hash_algorithm: HashAlgorithm,
    /// Text normalization mode applied prior to hashing.
    pub normalization: NormalizationMode,
    /// Minimum batch size before parallelizing digest computation with Rayon.
    pub parallel_threshold: usize,
    /// Optional NVMe out-of-core spill configuration for bounded-RAM billion-scale runs.
    pub spill: Option<SpillConfig>,
}

impl Default for ExactConfig {
    fn default() -> Self {
        Self {
            hash_algorithm: HashAlgorithm::Xxh3_128,
            normalization: NormalizationMode::Normalized,
            parallel_threshold: 1024,
            spill: None,
        }
    }
}

impl ExactConfig {
    /// Creates a configuration with default settings (`XXH3-128`, `Normalized`, threshold `1024`).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the 128-bit hash algorithm.
    #[inline]
    pub fn with_hash_algorithm(mut self, hash_algorithm: HashAlgorithm) -> Self {
        self.hash_algorithm = hash_algorithm;
        self
    }

    /// Sets the text normalization mode.
    #[inline]
    pub fn with_normalization(mut self, normalization: NormalizationMode) -> Self {
        self.normalization = normalization;
        self
    }

    /// Sets the batch size threshold for parallel Rayon hashing.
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

    /// Validates configuration invariants (fail-closed).
    pub fn validate(&self) -> Result<()> {
        if let Some(ref spill) = self.spill {
            spill.validate()?;
        }
        Ok(())
    }
}
