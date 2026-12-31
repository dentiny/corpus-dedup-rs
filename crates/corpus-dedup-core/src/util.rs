//! Shared deterministic PRNG, hashing, fast range-reduction, and capacity utilities.

use crate::error::{DedupError, Result};

/// Golden-ratio increment constant used by `SplitMix64`.
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// Deterministic bijective 64-bit finalizer (`SplitMix64` avalanche).
///
/// Maps `u64 -> u64` bijectively (zero collision loss) and destroys arithmetic progressions
/// before universal hashing or bucket routing.
#[inline]
pub const fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Maps a uniform 64-bit hash `h` into `0..bound` without hardware division (Lemire's method).
#[inline]
pub const fn fast_range(h: u64, bound: usize) -> usize {
    (((h as u128) * (bound as u128)) >> 64) as usize
}

/// Validates that `len` fits inside an internal 32-bit dense document index (`u32::MAX`).
#[inline]
pub fn check_u32_capacity(len: usize) -> Result<()> {
    if len > u32::MAX as usize {
        return Err(DedupError::CapacityExceeded {
            count: len,
            max: u32::MAX as usize,
        });
    }
    Ok(())
}

/// Cross-platform deterministic `SplitMix64` PRNG requiring zero external dependencies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initializes a `SplitMix64` generator from `seed`.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the generator and returns the next uniform `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(SPLITMIX_GAMMA);
        mix64(self.state)
    }

    /// Advances the generator and returns a uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1_u64 << 53) as f64)
    }

    /// Advances the generator and returns an index in `0..bound` without hardware division.
    #[inline]
    pub fn next_index(&mut self, bound: usize) -> usize {
        fast_range(self.next_u64(), bound)
    }
}

#[cfg(test)]
mod tests {
    use more_asserts::assert_lt;

    use super::{check_u32_capacity, fast_range, mix64, SplitMix64};

    #[test]
    fn splitmix64_is_deterministic_and_ranges_are_bounded() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
            let f = a.next_f64();
            assert!((0.0..1.0).contains(&f));
            assert_eq!(f, b.next_f64());
            assert_lt!(a.next_index(17), 17);
            let _ = b.next_index(17);
        }
        assert_ne!(mix64(1), mix64(2));
        assert_lt!(fast_range(u64::MAX, 64), 64);
        assert!(check_u32_capacity(1_000).is_ok());
    }
}
