//! Unified MinHash document sketcher combining shingling with Universal or OPH hashing.

use corpus_dedup_core::Result;

use super::config::{MinHashAlgorithm, MinHashConfig};
use super::mersenne::MersenneMinHasher;
use super::oph::OphMinHasher;
use super::signature::MinHashSignature;
use super::sketcher::MinHashSketcher;

#[derive(Debug, Clone)]
enum MinHashBackend {
    Universal(MersenneMinHasher),
    OnePermutation(OphMinHasher),
}

impl MinHashBackend {
    #[inline]
    fn as_sketcher(&self) -> &dyn MinHashSketcher {
        match self {
            Self::Universal(m) => m,
            Self::OnePermutation(o) => o,
        }
    }
}

/// High-level MinHash document sketcher.
///
/// Combines [`ShingleMode`](crate::ShingleMode) extraction with either 8-wide Mersenne
/// `2^61 - 1` Universal MinHash or `O(L + K)` One-Permutation Hashing.
#[derive(Debug, Clone)]
pub struct MinHasher {
    config: MinHashConfig,
    backend: MinHashBackend,
}

impl MinHasher {
    /// Builds a validated [`MinHasher`] from `config`.
    pub fn new(config: MinHashConfig) -> Result<Self> {
        config.validate()?;
        let backend = match config.algorithm {
            MinHashAlgorithm::Universal => {
                MinHashBackend::Universal(MersenneMinHasher::new(config.num_hashes, config.seed)?)
            }
            MinHashAlgorithm::OnePermutation => {
                MinHashBackend::OnePermutation(OphMinHasher::new(config.num_hashes, config.seed)?)
            }
        };
        Ok(Self { config, backend })
    }

    /// Returns the active [`MinHashConfig`].
    #[inline]
    pub const fn config(&self) -> &MinHashConfig {
        &self.config
    }

    /// Returns the underlying object-safe [`MinHashSketcher`].
    #[inline]
    pub fn sketcher(&self) -> &dyn MinHashSketcher {
        self.backend.as_sketcher()
    }

    /// Computes a [`MinHashSignature`] directly from raw document text (`None` if too short).
    pub fn sketch_text(&self, text: &str) -> Option<MinHashSignature> {
        self.backend
            .as_sketcher()
            .sketch_text(text, self.config.shingle_mode)
    }

    /// Computes a [`MinHashSignature`] from a precomputed stream of `u64` shingle hashes.
    pub fn sketch_shingles(
        &self,
        shingles: impl IntoIterator<Item = u64>,
    ) -> Option<MinHashSignature> {
        match &self.backend {
            MinHashBackend::Universal(mersenne) => mersenne.hash_shingles(shingles),
            MinHashBackend::OnePermutation(oph) => oph.hash_shingles(shingles),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::MinHasher;
    use crate::minhash::config::{MinHashAlgorithm, MinHashConfig};
    use crate::shingling::ShingleMode;

    #[test]
    fn sketch_text_distinguishes_near_duplicates_and_skips_short_docs() {
        let base = "Rust provides memory safety without garbage collection and enables fast \
                    concurrent systems programming across modern multi core CPUs for data pipelines.";
        let near_dup = "Rust provides memory safety without garbage collection and enables fast \
                        concurrent systems programming across modern multi core CPUs for ML pipelines.";
        let unrelated = "Baking sourdough bread requires flour water salt natural starter culture \
                         patient bulk fermentation and a very hot Dutch oven.";

        for algorithm in [
            MinHashAlgorithm::Universal,
            MinHashAlgorithm::OnePermutation,
        ] {
            let cfg = MinHashConfig::new()
                .with_algorithm(algorithm)
                .with_shingle_mode(ShingleMode::WordNgram(3));
            let hasher = MinHasher::new(cfg).expect("valid config");

            assert!(hasher.sketch_text("too short").is_none());
            assert_eq!(hasher.sketch_text(base), hasher.sketch_text(base));

            let s_base = hasher.sketch_text(base).expect("base sketch");
            let s_near = hasher.sketch_text(near_dup).expect("near sketch");
            let s_other = hasher.sketch_text(unrelated).expect("other sketch");

            more_asserts::assert_gt!(s_base.estimate_jaccard(&s_near).expect("near"), 0.75);
            more_asserts::assert_lt!(s_base.estimate_jaccard(&s_other).expect("other"), 0.05);
        }
    }
}
