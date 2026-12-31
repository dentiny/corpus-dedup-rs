//! Fast Universal MinHash modulo Mersenne prime `2^61 - 1` with 8-wide unrolled lanes.

use corpus_dedup_core::{mix64, DedupError, Result, SplitMix64};

use crate::shingling::ShingleMode;

use super::signature::MinHashSignature;
use super::sketcher::MinHashSketcher;

/// Mersenne prime `P = 2^61 - 1`.
pub const MERSENNE_61: u64 = (1_u64 << 61) - 1;

/// Exact modulo `2^61 - 1` for any `u64` using bit shifts and a single conditional subtraction.
#[inline]
pub(crate) fn fast_mod_mersenne61_u64(x: u64) -> u64 {
    let sum = (x & MERSENNE_61) + (x >> 61);
    if sum >= MERSENNE_61 {
        sum - MERSENNE_61
    } else {
        sum
    }
}

/// Exact modulo `2^61 - 1` for `x < P^2` (such as `a * x_red + b` where `a, b, x_red < P`).
#[inline]
pub(crate) fn fast_mod_mersenne61_u128(x: u128) -> u64 {
    let lo = (x as u64) & MERSENNE_61;
    let hi = (x >> 61) as u64;
    let sum = lo + hi;
    if sum >= MERSENNE_61 {
        sum - MERSENNE_61
    } else {
        sum
    }
}

/// Universal MinHash sketcher using `h_i(x) = (a_i * (mix64(x) mod P) + b_i) mod P` with `P = 2^61 - 1`.
///
/// Pre-reduces each shingle once modulo `P` so every lane multiplication stays strictly
/// below `P^2 < 2^122` (no `u64` overflow and zero hardware division instructions), and
/// updates 8 independent lanes per inner-loop iteration for instruction-level parallelism.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MersenneMinHasher {
    num_hashes: usize,
    seed: u64,
    a: Vec<u64>,
    b: Vec<u64>,
}

impl MersenneMinHasher {
    /// Builds a deterministic universal MinHash sketcher with `num_hashes` permutations.
    ///
    /// Fails closed if `num_hashes == 0`.
    pub fn new(num_hashes: usize, seed: u64) -> Result<Self> {
        if num_hashes == 0 {
            return Err(DedupError::invalid_config("num_hashes must be > 0"));
        }

        let mut rng = SplitMix64::new(seed);
        let mut a = Vec::with_capacity(num_hashes);
        let mut b = Vec::with_capacity(num_hashes);

        for _ in 0..num_hashes {
            // Draw uniform odd `a_i` in `[1, MERSENNE_61 - 2]`.
            let ai = loop {
                let candidate = (rng.next_u64() & MERSENNE_61) | 1;
                if candidate < MERSENNE_61 {
                    break candidate;
                }
            };
            // Draw uniform `b_i` in `[0, MERSENNE_61 - 1]`.
            let bi = loop {
                let candidate = rng.next_u64() & MERSENNE_61;
                if candidate < MERSENNE_61 {
                    break candidate;
                }
            };
            a.push(ai);
            b.push(bi);
        }

        Ok(Self {
            num_hashes,
            seed,
            a,
            b,
        })
    }

    /// Returns the number of hash lanes (`K`).
    #[inline]
    pub const fn num_hashes(&self) -> usize {
        self.num_hashes
    }

    /// Returns the deterministic seed used to generate coefficients.
    #[inline]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Updates a mutable signature buffer with a single shingle hash using 8-wide unrolled lanes.
    #[inline]
    pub fn update_signature(&self, sig: &mut [u64], shingle: u64) {
        debug_assert_eq!(sig.len(), self.num_hashes);
        let x = fast_mod_mersenne61_u64(mix64(shingle)) as u128;

        let mut sig_chunks = sig.chunks_exact_mut(8);
        let mut a_chunks = self.a.chunks_exact(8);
        let mut b_chunks = self.b.chunks_exact(8);

        for ((s, ac), bc) in (&mut sig_chunks).zip(&mut a_chunks).zip(&mut b_chunks) {
            let h0 = fast_mod_mersenne61_u128((ac[0] as u128) * x + (bc[0] as u128));
            let h1 = fast_mod_mersenne61_u128((ac[1] as u128) * x + (bc[1] as u128));
            let h2 = fast_mod_mersenne61_u128((ac[2] as u128) * x + (bc[2] as u128));
            let h3 = fast_mod_mersenne61_u128((ac[3] as u128) * x + (bc[3] as u128));
            let h4 = fast_mod_mersenne61_u128((ac[4] as u128) * x + (bc[4] as u128));
            let h5 = fast_mod_mersenne61_u128((ac[5] as u128) * x + (bc[5] as u128));
            let h6 = fast_mod_mersenne61_u128((ac[6] as u128) * x + (bc[6] as u128));
            let h7 = fast_mod_mersenne61_u128((ac[7] as u128) * x + (bc[7] as u128));

            s[0] = s[0].min(h0);
            s[1] = s[1].min(h1);
            s[2] = s[2].min(h2);
            s[3] = s[3].min(h3);
            s[4] = s[4].min(h4);
            s[5] = s[5].min(h5);
            s[6] = s[6].min(h6);
            s[7] = s[7].min(h7);
        }

        let s_rem = sig_chunks.into_remainder();
        let a_rem = a_chunks.remainder();
        let b_rem = b_chunks.remainder();
        for ((s, &ai), &bi) in s_rem.iter_mut().zip(a_rem).zip(b_rem) {
            let h = fast_mod_mersenne61_u128((ai as u128) * x + (bi as u128));
            *s = (*s).min(h);
        }
    }

    /// Computes a [`MinHashSignature`] from a stream of `u64` shingle hashes (`None` if empty).
    pub fn hash_shingles(
        &self,
        shingles: impl IntoIterator<Item = u64>,
    ) -> Option<MinHashSignature> {
        let mut sig = vec![u64::MAX; self.num_hashes];
        let mut seen_any = false;
        for shingle in shingles {
            seen_any = true;
            self.update_signature(&mut sig, shingle);
        }
        seen_any.then(|| MinHashSignature::new(sig))
    }
}

impl MinHashSketcher for MersenneMinHasher {
    #[inline]
    fn num_hashes(&self) -> usize {
        self.num_hashes
    }

    #[inline]
    fn seed(&self) -> u64 {
        self.seed
    }

    fn sketch_text(&self, text: &str, mode: ShingleMode) -> Option<MinHashSignature> {
        let mut sig = vec![u64::MAX; self.num_hashes];
        let count = mode.visit_shingles(text, |shingle| self.update_signature(&mut sig, shingle));
        (count > 0).then(|| MinHashSignature::new(sig))
    }

    fn sketch_shingle_slice(&self, shingles: &[u64]) -> Option<MinHashSignature> {
        self.hash_shingles(shingles.iter().copied())
    }
}

#[cfg(test)]
mod tests {
    use corpus_dedup_core::SplitMix64;

    use super::{
        fast_mod_mersenne61_u128, fast_mod_mersenne61_u64, MersenneMinHasher, MERSENNE_61,
    };
    use crate::minhash::sketcher::assert_unbiased_jaccard_and_determinism;

    #[test]
    fn fast_mod_mersenne61_matches_exact_remainder_at_boundaries() {
        for x in [
            0_u64,
            1,
            42,
            MERSENNE_61 - 1,
            MERSENNE_61,
            MERSENNE_61 + 1,
            2 * MERSENNE_61,
            u64::MAX - 1,
            u64::MAX,
        ] {
            assert_eq!(fast_mod_mersenne61_u64(x), x % MERSENNE_61);
        }

        let p = MERSENNE_61 as u128;
        let max_valid = (p - 1) * (p - 1) + (p - 1);
        for x in [0_u128, 1, p - 1, p, p + 1, 2 * p, max_valid - 1, max_valid] {
            assert_eq!(fast_mod_mersenne61_u128(x) as u128, x % p);
        }

        let mut rng = SplitMix64::new(0xDEAD_BEEF_CAFE_BABE);
        for _ in 0..10_000 {
            let a = (rng.next_u64() % (MERSENNE_61 - 1)) + 1;
            let b = rng.next_u64() % MERSENNE_61;
            let x = fast_mod_mersenne61_u64(rng.next_u64());
            let prod = (a as u128) * (x as u128) + (b as u128);
            assert_eq!(fast_mod_mersenne61_u128(prod) as u128, prod % p);
        }
    }

    #[test]
    fn universal_minhash_tracks_exact_jaccard_deterministically() {
        assert!(MersenneMinHasher::new(0, 1).is_err());
        let hasher = MersenneMinHasher::new(260, 42).expect("valid hasher");
        assert_unbiased_jaccard_and_determinism(&hasher, 3.0);
    }
}
