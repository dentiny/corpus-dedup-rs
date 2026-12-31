//! Unified MinHash document sketcher combining shingling with Universal or OPH hashing.

use corpus_dedup_core::Result;

use super::config::{MinHashAlgorithm, MinHashConfig};
use super::mersenne::MersenneMinHasher;
use super::oph::OphMinHasher;
use super::signature::MinHashSignature;

#[derive(Debug, Clone)]
enum MinHashBackend {
    Universal(MersenneMinHasher),
    OnePermutation(OphMinHasher),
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

    /// Computes a [`MinHashSignature`] directly from raw document text.
    ///
    /// Returns `None` if the document is too short to produce any shingles under the
    /// configured [`ShingleMode`](crate::ShingleMode).
    pub fn sketch_text(&self, text: &str) -> Option<MinHashSignature> {
        match &self.backend {
            MinHashBackend::Universal(mersenne) => {
                let mut sig = vec![u64::MAX; self.config.num_hashes];
                let count = self
                    .config
                    .shingle_mode
                    .visit_shingles(text, |shingle| mersenne.update_signature(&mut sig, shingle));
                (count > 0).then(|| MinHashSignature::new(sig))
            }
            MinHashBackend::OnePermutation(oph) => {
                let mut raw = vec![u64::MAX; self.config.num_hashes];
                let count = self
                    .config
                    .shingle_mode
                    .visit_shingles(text, |shingle| oph.update_raw_bins(&mut raw, shingle));
                (count > 0).then(|| oph.densify(&raw))
            }
        }
    }

    /// Computes a [`MinHashSignature`] from a precomputed stream of `u64` shingle hashes.
    ///
    /// Returns `None` if `shingles` is empty.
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
    fn sketch_text_distinguishes_near_duplicates_from_unrelated_text_and_skips_short_docs() {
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

            // Short document (< 3 tokens) returns None rather than colliding sentinel signature.
            assert!(hasher.sketch_text("too short").is_none());

            let s_base = hasher.sketch_text(base).expect("base sketch");
            let s_near = hasher.sketch_text(near_dup).expect("near sketch");
            let s_other = hasher.sketch_text(unrelated).expect("other sketch");

            let j_near = s_base.estimate_jaccard(&s_near).expect("near jaccard");
            let j_other = s_base.estimate_jaccard(&s_other).expect("other jaccard");
            assert!(
                j_near > 0.75,
                "{algorithm:?}: expected high Jaccard for near-duplicate, got {j_near:.3}"
            );
            assert!(
                j_other < 0.05,
                "{algorithm:?}: expected near-zero Jaccard for unrelated doc, got {j_other:.3}"
            );
        }
    }

    #[test]
    fn sketch_text_is_zero_copy_streaming_and_deterministic_for_universal_and_oph() {
        let doc = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu";
        for algorithm in [
            MinHashAlgorithm::Universal,
            MinHashAlgorithm::OnePermutation,
        ] {
            let cfg = MinHashConfig::new()
                .with_algorithm(algorithm)
                .with_num_hashes(128)
                .with_seed(999);
            let h1 = MinHasher::new(cfg).expect("h1");
            let h2 = MinHasher::new(cfg).expect("h2");
            assert_eq!(h1.sketch_text(doc), h2.sketch_text(doc));
        }
    }
}
