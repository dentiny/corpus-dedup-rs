//! 8-wide SIMD-friendly `f32` vector dot product, L2 normalization, and cosine similarity.

use corpus_dedup_core::{DedupError, Result};

/// Computes the inner product of two equal-length `f32` slices using 8 independent
/// accumulators to break floating-point loop-carried dependencies and invite AVX2/NEON FMA.
#[inline]
pub fn dot_f32_8wide(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());

    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut s4 = 0.0_f32;
    let mut s5 = 0.0_f32;
    let mut s6 = 0.0_f32;
    let mut s7 = 0.0_f32;

    let mut a_chunks = a.chunks_exact(8);
    let mut b_chunks = b.chunks_exact(8);

    for (ac, bc) in (&mut a_chunks).zip(&mut b_chunks) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
        s4 += ac[4] * bc[4];
        s5 += ac[5] * bc[5];
        s6 += ac[6] * bc[6];
        s7 += ac[7] * bc[7];
    }

    let mut rem = 0.0_f32;
    for (&x, &y) in a_chunks.remainder().iter().zip(b_chunks.remainder().iter()) {
        rem += x * y;
    }

    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + rem
}

/// Computes the Euclidean (L2) norm of `v`.
#[inline]
pub fn l2_norm(v: &[f32]) -> f32 {
    dot_f32_8wide(v, v).sqrt()
}

/// Validates and L2-normalizes an embedding vector into unit length.
///
/// Fails closed on empty vectors, non-finite coordinates (`NaN` / `Inf`), or zero norm.
pub fn normalize_l2(v: &[f32]) -> Result<Vec<f32>> {
    if v.is_empty() {
        return Err(DedupError::invalid_input(
            "embedding vector must be non-empty",
        ));
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(DedupError::invalid_input(
            "embedding vector contains non-finite coordinate (NaN or Inf)",
        ));
    }
    let norm = l2_norm(v);
    if !norm.is_finite() || norm == 0.0 {
        return Err(DedupError::invalid_input(
            "embedding vector has zero or non-finite L2 norm",
        ));
    }
    let inv = 1.0_f32 / norm;
    Ok(v.iter().map(|&x| x * inv).collect())
}

/// Computes the cosine similarity between two unnormalized vectors `a` and `b`.
///
/// Fails closed on length mismatch, empty inputs, non-finite values, or zero norms.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(DedupError::invalid_input(format!(
            "embedding dimension mismatch: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    let ua = normalize_l2(a)?;
    let ub = normalize_l2(b)?;
    Ok(dot_f32_8wide(&ua, &ub).clamp(-1.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::{cosine_similarity, dot_f32_8wide, l2_norm, normalize_l2};

    #[test]
    fn dot_8wide_matches_scalar_across_lengths_and_normalizes_to_unit_length() {
        for len in [1, 7, 8, 15, 16, 37, 128] {
            let a: Vec<f32> = (0..len).map(|i| (i as f32 + 1.0) * 0.25).collect();
            let b: Vec<f32> = (0..len).map(|i| (len - i) as f32 * 0.1).collect();
            let exact_f64: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let wide = dot_f32_8wide(&a, &b) as f64;
            let rel_err = (exact_f64 - wide).abs() / exact_f64.abs().max(1.0);
            assert!(
                rel_err < 1e-5,
                "len={len}: exact={exact_f64} vs wide={wide} (rel_err={rel_err})"
            );

            let unit = normalize_l2(&a).expect("valid vec");
            assert!((l2_norm(&unit) - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn vector_validation_rejects_empty_zero_nan_and_dimension_mismatch() {
        assert!(normalize_l2(&[]).is_err());
        assert!(normalize_l2(&[0.0, 0.0, 0.0]).is_err());
        assert!(normalize_l2(&[1.0, f32::NAN]).is_err());
        assert!(normalize_l2(&[1.0, f32::INFINITY]).is_err());
        assert!(cosine_similarity(&[1.0, 0.0], &[1.0, 0.0, 0.0]).is_err());

        let same = cosine_similarity(&[3.0, 4.0], &[6.0, 8.0]).expect("collinear");
        assert!((same - 1.0).abs() < 1e-6);
        let orth = cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).expect("orthogonal");
        assert!(orth.abs() < 1e-6);
    }
}
