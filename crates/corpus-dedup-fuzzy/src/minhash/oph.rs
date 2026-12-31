//! One-Permutation Hashing (OPH) with Optimal Densification for `O(L + K)` sketching.

use corpus_dedup_core::{DedupError, Result};

use super::mersenne::{fast_mod_mersenne61_u64, splitmix64};
use super::signature::MinHashSignature;

/// Sentinel marking an empty OPH bin prior to densification.
///
/// All genuine hashed values are reduced modulo `MERSENNE_61 < u64::MAX`, so `EMPTY_BIN`
/// can never collide with a valid hash.
const EMPTY_BIN: u64 = u64::MAX;

/// Maps a uniform 64-bit hash `h` into `0..n` without hardware division (Lemire's fast range).
#[inline]
fn fast_range(h: u64, n: usize) -> usize {
    (((h as u128) * (n as u128)) >> 64) as usize
}

/// Deterministic probe index for Optimal Densification (Shrivastava 2017).
#[inline]
fn probe_bin(bin: usize, attempt: u64, num_hashes: usize, seed: u64) -> usize {
    let mut state = seed
        ^ (bin as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ attempt.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let h = splitmix64(&mut state);
    fast_range(h, num_hashes)
}

/// `O(L + K)` One-Permutation Hashing (OPH) with Optimal Densification.
///
/// Assigns each shingle to a single bin in `0..K`, retains the minimum 61-bit hash per bin,
/// and deterministically densifies any empty bins by probing non-empty bins using a shared
/// seed-dependent probe sequence so Jaccard estimation remains unbiased even on sparse sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OphMinHasher {
    num_hashes: usize,
    seed: u64,
}

impl OphMinHasher {
    /// Creates an OPH sketcher with `num_hashes` bins and deterministic `seed`.
    ///
    /// Fails closed if `num_hashes == 0`.
    pub fn new(num_hashes: usize, seed: u64) -> Result<Self> {
        if num_hashes == 0 {
            return Err(DedupError::invalid_config("num_hashes must be > 0"));
        }
        Ok(Self { num_hashes, seed })
    }

    /// Returns the number of hash bins (`K`).
    #[inline]
    pub const fn num_hashes(&self) -> usize {
        self.num_hashes
    }

    /// Returns the deterministic seed.
    #[inline]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Updates a mutable raw OPH bin buffer with a single shingle hash.
    #[inline]
    pub fn update_raw_bins(&self, raw: &mut [u64], shingle: u64) {
        debug_assert_eq!(raw.len(), self.num_hashes);
        let mut state = shingle ^ self.seed;
        let h_bin = splitmix64(&mut state);
        let h_val = fast_mod_mersenne61_u64(splitmix64(&mut state));
        let bin = fast_range(h_bin, self.num_hashes);
        if h_val < raw[bin] {
            raw[bin] = h_val;
        }
    }

    /// Applies Optimal Densification to a non-empty raw OPH bin buffer.
    pub fn densify(&self, raw: &[u64]) -> MinHashSignature {
        debug_assert_eq!(raw.len(), self.num_hashes);
        let k = self.num_hashes;
        let mut densified = raw.to_vec();
        let max_probes = (k as u64).saturating_mul(4).saturating_add(64);

        for (bin, slot) in densified.iter_mut().enumerate() {
            if *slot != EMPTY_BIN {
                continue;
            }

            let mut filled = false;
            for attempt in 0..max_probes {
                let target = probe_bin(bin, attempt, k, self.seed);
                let val = raw[target];
                if val != EMPTY_BIN {
                    *slot = val;
                    filled = true;
                    break;
                }
            }

            if !filled {
                for offset in 1..k {
                    let target = (bin + offset) % k;
                    if raw[target] != EMPTY_BIN {
                        *slot = raw[target];
                        break;
                    }
                }
            }
        }

        MinHashSignature::new(densified)
    }

    /// Computes a densified OPH [`MinHashSignature`] in `O(L + K)` time.
    ///
    /// Returns `None` if `shingles` is empty.
    pub fn hash_shingles(
        &self,
        shingles: impl IntoIterator<Item = u64>,
    ) -> Option<MinHashSignature> {
        let mut raw = vec![EMPTY_BIN; self.num_hashes];
        let mut seen_any = false;

        for shingle in shingles {
            seen_any = true;
            self.update_raw_bins(&mut raw, shingle);
        }

        seen_any.then(|| self.densify(&raw))
    }
}

#[cfg(test)]
mod tests {
    use super::{OphMinHasher, EMPTY_BIN};

    #[test]
    fn oph_handles_empty_densifies_sparse_sets_and_estimates_jaccard() {
        assert!(OphMinHasher::new(0, 7).is_err());

        let hasher = OphMinHasher::new(260, 12345).expect("valid OPH");
        assert!(hasher.hash_shingles(std::iter::empty()).is_none());

        // Sparse input with far fewer shingles than K=260 must still fully densify.
        let sparse = hasher
            .hash_shingles([10_u64, 20, 30])
            .expect("non-empty sparse");
        assert_eq!(sparse.len(), 260);
        assert!(sparse.as_slice().iter().all(|&v| v != EMPTY_BIN));

        // Exact J(A, B) = 800 / 1200 = 2/3.
        let sig_a = hasher.hash_shingles(0_u64..1000).expect("non-empty A");
        let sig_b = hasher.hash_shingles(200_u64..1200).expect("non-empty B");
        let sig_c = hasher.hash_shingles(5000_u64..6000).expect("non-empty C");

        let est_ab = sig_a.estimate_jaccard(&sig_b).expect("jaccard AB");
        let exact_ab: f64 = 800.0 / 1200.0;
        let std_err = (exact_ab * (1.0 - exact_ab) / 260.0).sqrt();
        assert!(
            (est_ab - exact_ab).abs() <= 3.5 * std_err,
            "OPH est={est_ab:.4}, exact={exact_ab:.4}, std_err={std_err:.4}"
        );

        let est_ac = sig_a.estimate_jaccard(&sig_c).expect("jaccard AC");
        assert!(est_ac < 0.05, "OPH disjoint estimate too high: {est_ac:.4}");
    }
}
