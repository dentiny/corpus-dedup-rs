//! LSH banding configuration, S-curve probability model, and automatic `(b, r)` solver.

use corpus_dedup_core::{DedupError, Result};
use serde::{Deserialize, Serialize};

/// Default number of LSH bands (`b = 20`, paired with `r = 13` for `K = 260`, threshold `~0.80`).
pub const DEFAULT_NUM_BANDS: usize = 20;

/// Default number of rows per LSH band (`r = 13`).
pub const DEFAULT_ROWS_PER_BAND: usize = 13;

/// Default safety cap on documents per LSH bucket to prevent boilerplate / 404 hotspot stalls.
pub const DEFAULT_MAX_BUCKET_SIZE: usize = 10_000;

/// Action taken when an LSH bucket exceeds [`LshConfig::max_bucket_size`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotBucketPolicy {
    /// Deterministically keep the first `max_bucket_size` lowest-index documents and emit
    /// `max_bucket_size - 1` star edges from the hub.
    #[default]
    Truncate,
    /// Skip emitting any candidate edges for the oversized bucket (useful to avoid noisy
    /// template pages bridging unrelated clusters).
    Skip,
}

/// Locality-Sensitive Hashing (LSH) banding configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LshConfig {
    /// Number of LSH bands (`b`).
    pub num_bands: usize,
    /// Number of MinHash rows per band (`r`).
    pub rows_per_band: usize,
    /// Optional upper bound on bucket cardinality before [`Self::hot_bucket_policy`] triggers.
    pub max_bucket_size: Option<usize>,
    /// Handling strategy when a bucket exceeds `max_bucket_size`.
    pub hot_bucket_policy: HotBucketPolicy,
}

impl Default for LshConfig {
    fn default() -> Self {
        Self {
            num_bands: DEFAULT_NUM_BANDS,
            rows_per_band: DEFAULT_ROWS_PER_BAND,
            max_bucket_size: Some(DEFAULT_MAX_BUCKET_SIZE),
            hot_bucket_policy: HotBucketPolicy::Truncate,
        }
    }
}

impl LshConfig {
    /// Creates a validated [`LshConfig`] with explicit `(num_bands, rows_per_band)`.
    pub fn new(num_bands: usize, rows_per_band: usize) -> Result<Self> {
        let cfg = Self {
            num_bands,
            rows_per_band,
            ..Self::default()
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Sets an upper bound on bucket size (`None` disables capping).
    #[inline]
    pub const fn with_max_bucket_size(mut self, max_bucket_size: Option<usize>) -> Self {
        self.max_bucket_size = max_bucket_size;
        self
    }

    /// Sets the policy applied when a bucket exceeds `max_bucket_size`.
    #[inline]
    pub const fn with_hot_bucket_policy(mut self, policy: HotBucketPolicy) -> Self {
        self.hot_bucket_policy = policy;
        self
    }

    /// Validates configuration invariants (fail-closed).
    pub fn validate(&self) -> Result<()> {
        if self.num_bands == 0 {
            return Err(DedupError::invalid_config("num_bands must be > 0"));
        }
        if self.num_bands > u16::MAX as usize {
            return Err(DedupError::invalid_config(format!(
                "num_bands ({}) exceeds u16::MAX ({})",
                self.num_bands,
                u16::MAX
            )));
        }
        if self.rows_per_band == 0 {
            return Err(DedupError::invalid_config("rows_per_band must be > 0"));
        }
        if self.num_bands.checked_mul(self.rows_per_band).is_none() {
            return Err(DedupError::invalid_config(
                "num_bands * rows_per_band overflowed usize",
            ));
        }
        if matches!(self.max_bucket_size, Some(0)) {
            return Err(DedupError::invalid_config(
                "max_bucket_size must be > 0 when set",
            ));
        }
        Ok(())
    }

    /// Total MinHash signature length consumed by all bands (`b * r`).
    #[inline]
    pub const fn num_hashes(&self) -> usize {
        self.num_bands * self.rows_per_band
    }

    /// Theoretical probability that two documents with true Jaccard similarity `jaccard`
    /// collide in at least one LSH band: `1 - (1 - J^r)^b`.
    #[inline]
    pub fn candidate_probability(&self, jaccard: f64) -> f64 {
        if jaccard <= 0.0 {
            return 0.0;
        }
        if jaccard >= 1.0 {
            return 1.0;
        }
        let band_match = jaccard.powi(self.rows_per_band as i32);
        1.0 - (1.0 - band_match).powi(self.num_bands as i32)
    }

    /// Approximate S-curve inflection point `t ≈ (1 / b)^(1 / r)`.
    #[inline]
    pub fn inflection_threshold(&self) -> f64 {
        (1.0 / self.num_bands as f64).powf(1.0 / self.rows_per_band as f64)
    }

    /// Searches all feasible `(b, r)` with `b * r <= num_hashes` and returns the configuration
    /// whose S-curve minimizes total false-positive + false-negative area around `target_jaccard`.
    ///
    /// Fails closed if `target_jaccard` is not strictly inside `(0.0, 1.0)` or `num_hashes == 0`.
    pub fn from_threshold(target_jaccard: f64, num_hashes: usize) -> Result<Self> {
        if !target_jaccard.is_finite() || !(0.0 < target_jaccard && target_jaccard < 1.0) {
            return Err(DedupError::invalid_config(format!(
                "target_jaccard must be finite and in (0, 1), got {target_jaccard}"
            )));
        }
        if num_hashes == 0 {
            return Err(DedupError::invalid_config("num_hashes must be > 0"));
        }

        let max_bands = num_hashes.min(u16::MAX as usize);
        let mut best_error = f64::INFINITY;
        let mut best_b = 1_usize;
        let mut best_r = num_hashes;

        for b in 1..=max_bands {
            let max_r = num_hashes / b;
            for r in 1..=max_r {
                let err = s_curve_error(b, r, target_jaccard);
                let better = err < best_error - 1e-12
                    || ((err - best_error).abs() <= 1e-12
                        && (b * r > best_b * best_r || (b * r == best_b * best_r && b < best_b)));
                if better {
                    best_error = err;
                    best_b = b;
                    best_r = r;
                }
            }
        }

        Self::new(best_b, best_r)
    }
}

/// Numerical integral of false-positive area `[0, t]` plus false-negative area `[t, 1]`
/// using composite midpoint integration.
fn s_curve_error(b: usize, r: usize, threshold: f64) -> f64 {
    const STEPS: usize = 200;
    let b_i32 = b as i32;
    let r_i32 = r as i32;

    let fp_step = threshold / STEPS as f64;
    let mut fp = 0.0;
    for i in 0..STEPS {
        let s = (i as f64 + 0.5) * fp_step;
        fp += 1.0 - (1.0 - s.powi(r_i32)).powi(b_i32);
    }
    fp *= fp_step;

    let fn_step = (1.0 - threshold) / STEPS as f64;
    let mut fneg = 0.0;
    for i in 0..STEPS {
        let s = threshold + (i as f64 + 0.5) * fn_step;
        fneg += (1.0 - s.powi(r_i32)).powi(b_i32);
    }
    fneg *= fn_step;

    fp + fneg
}

#[cfg(test)]
mod tests {
    use more_asserts::{assert_ge, assert_gt, assert_le, assert_lt};

    use super::LshConfig;

    #[test]
    fn default_20x13_s_curve_is_monotonic_and_matches_known_probabilities() {
        let cfg = LshConfig::default();
        assert_eq!(cfg.num_bands, 20);
        assert_eq!(cfg.rows_per_band, 13);
        assert_eq!(cfg.num_hashes(), 260);

        assert_eq!(cfg.candidate_probability(0.0), 0.0);
        assert_eq!(cfg.candidate_probability(1.0), 1.0);

        // Strictly monotonically increasing across (0, 1).
        let mut prev = 0.0;
        for step in 1..100 {
            let j = step as f64 / 100.0;
            let p = cfg.candidate_probability(j);
            assert_ge!(p, prev, "S-curve not monotonic at j={j}");
            prev = p;
        }

        // Known analytical points for (b=20, r=13):
        // 1 - (1 - 0.80^13)^20 ≈ 0.6773, 1 - (1 - 0.85^13)^20 ≈ 0.9240, J=0.30 ≈ 3.19e-6.
        let p80 = cfg.candidate_probability(0.80);
        let p85 = cfg.candidate_probability(0.85);
        let p30 = cfg.candidate_probability(0.30);
        assert_lt!((p80 - 0.6773).abs(), 1e-3);
        assert_lt!((p85 - 0.9240).abs(), 1e-3);
        assert_lt!(p30, 1e-5);
    }

    #[test]
    fn from_threshold_solves_steep_aligned_parameters_and_validates_inputs() {
        assert!(LshConfig::from_threshold(0.0, 260).is_err());
        assert!(LshConfig::from_threshold(1.0, 260).is_err());
        assert!(LshConfig::from_threshold(f64::NAN, 260).is_err());
        assert!(LshConfig::from_threshold(0.8, 0).is_err());

        for target in [0.70, 0.75, 0.80, 0.85] {
            let cfg = LshConfig::from_threshold(target, 260).expect("valid solver params");
            assert_le!(cfg.num_hashes(), 260);
            let t = cfg.inflection_threshold();
            assert_lt!(
                (t - target).abs(),
                0.06,
                "target={target}, solved=({}, {}), inflection={t:.4}",
                cfg.num_bands,
                cfg.rows_per_band
            );
            assert_gt!(cfg.candidate_probability((target + 0.10).min(0.99)), 0.85);
            assert_lt!(cfg.candidate_probability((target - 0.30).max(0.01)), 0.05);
        }
    }
}
