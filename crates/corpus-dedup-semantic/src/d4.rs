//! D4 (Document Deduplication & Diversification) cluster-density sampling weights.
//!
//! Reference:
//! - [D4: Improving LLM Pretraining via Document De-Duplication and Diversification
//!   (Tirumala et al., NeurIPS 2023)](https://arxiv.org/abs/2308.12284)
//! - [SemDeDup: Data-efficient learning at web-scale through semantic deduplication
//!   (Abbas et al., 2023)](https://arxiv.org/abs/2303.09540)

/// Computes the D4 inverse-density reweighting factor for a surviving representative
/// belonging to a semantic macro-cluster of size `cluster_size`.
///
/// Uses `weight = (cluster_size as f64).powf(-alpha as f64)` clamped to `(0.0, 1.0]`:
/// - Singleton clusters (`cluster_size <= 1`) receive weight `1.0`.
/// - Denser clusters receive monotonically smaller weights as `cluster_size` increases
///   (for `alpha > 0.0`), allowing downstream DataLoaders to down-sample crowded regions
///   of embedding space and improve pretraining diversity.
#[inline]
pub fn d4_cluster_weight(cluster_size: usize, alpha: f32) -> f32 {
    if cluster_size <= 1 || alpha == 0.0 {
        return 1.0;
    }
    let w = (cluster_size as f64).powf(-(alpha as f64)) as f32;
    w.clamp(f32::MIN_POSITIVE, 1.0)
}

#[cfg(test)]
mod tests {
    use more_asserts::{assert_gt, assert_lt};

    use super::d4_cluster_weight;

    #[test]
    fn d4_weight_is_unit_for_singletons_and_monotonically_decreases_with_density() {
        assert_eq!(d4_cluster_weight(1, 0.5), 1.0);
        assert_eq!(d4_cluster_weight(100, 0.0), 1.0);

        let w4 = d4_cluster_weight(4, 0.5);
        let w16 = d4_cluster_weight(16, 0.5);
        let w100 = d4_cluster_weight(100, 0.5);

        assert_lt!((w4 - 0.5).abs(), 1e-6);
        assert_lt!((w16 - 0.25).abs(), 1e-6);
        assert_lt!((w100 - 0.1).abs(), 1e-6);
        assert_gt!(w4, w16);
        assert_gt!(w16, w100);
        assert_gt!(w100, 0.0);
    }
}
