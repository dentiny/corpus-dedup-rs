//! Object-safe MinHash sketching trait shared across Universal Mersenne and OPH backends.

use crate::shingling::ShingleMode;

use super::signature::MinHashSignature;

/// Object-safe document sketching backend producing fixed-length [`MinHashSignature`]s.
///
/// Implemented by [`MersenneMinHasher`](super::MersenneMinHasher) (`O(L * K)` 8-wide Universal
/// MinHash modulo `2^61 - 1`) and [`OphMinHasher`](super::OphMinHasher) (`O(L + K)`
/// One-Permutation Hashing with Optimal Densification).
pub trait MinHashSketcher: Send + Sync {
    /// Number of hash lanes (`K`) in each emitted signature.
    fn num_hashes(&self) -> usize;

    /// Deterministic seed used to derive hash parameters or probe sequences.
    fn seed(&self) -> u64;

    /// Streams shingles extracted from `text` under `mode` into a [`MinHashSignature`]
    /// without allocating an intermediate shingle `Vec`.
    ///
    /// Returns `None` if the document produces zero shingles.
    fn sketch_text(&self, text: &str, mode: ShingleMode) -> Option<MinHashSignature>;

    /// Sketches a precomputed slice of `u64` shingle hashes (`None` if empty).
    fn sketch_shingle_slice(&self, shingles: &[u64]) -> Option<MinHashSignature>;
}

#[cfg(test)]
pub(crate) fn assert_unbiased_jaccard_and_determinism(
    sketcher: &dyn MinHashSketcher,
    sigma_tolerance: f64,
) {
    use more_asserts::{assert_le, assert_lt};

    assert!(sketcher.sketch_shingle_slice(&[]).is_none());

    let set_a: Vec<u64> = (0_u64..1000).collect();
    let set_b: Vec<u64> = (200_u64..1200).collect();
    let set_c: Vec<u64> = (5000_u64..6000).collect();

    let sig_a = sketcher.sketch_shingle_slice(&set_a).expect("non-empty A");
    let sig_b = sketcher.sketch_shingle_slice(&set_b).expect("non-empty B");
    let sig_c = sketcher.sketch_shingle_slice(&set_c).expect("non-empty C");
    assert_eq!(
        sig_a,
        sketcher.sketch_shingle_slice(&set_a).expect("repeat A")
    );

    let exact_ab: f64 = 800.0 / 1200.0;
    let est_ab = sig_a.estimate_jaccard(&sig_b).expect("jaccard AB");
    let std_err = (exact_ab * (1.0 - exact_ab) / sketcher.num_hashes() as f64).sqrt();
    assert_le!(
        (est_ab - exact_ab).abs(),
        sigma_tolerance * std_err,
        "est={est_ab:.4}, exact={exact_ab:.4}, std_err={std_err:.4}"
    );

    let est_ac = sig_a.estimate_jaccard(&sig_c).expect("jaccard AC");
    assert_lt!(est_ac, 0.05, "disjoint estimate too high");
}
