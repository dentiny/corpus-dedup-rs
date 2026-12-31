//! Deterministic spherical K-Means++ clustering (exact Lloyd and Mini-Batch) over
//! L2-normalized `f32` embeddings.

use corpus_dedup_core::Result;
use rayon::prelude::*;

use crate::config::SemanticConfig;
use crate::vector::{dot_f32_8wide, l2_norm};

/// Result of spherical K-Means clustering over `N` unit-normalized embeddings.
#[derive(Debug, Clone)]
pub struct KMeansResult {
    /// Unit-normalized cluster centroids (`num_centroids * dim` flattened, or one `Vec<f32>` each).
    pub centroids: Vec<Vec<f32>>,
    /// Assigned centroid index (`0..centroids.len()`) for each input vector.
    pub assignments: Vec<usize>,
    /// Cosine similarity (`dot(x_i, centroid[assignments[i]])`) of each vector to its centroid.
    pub centroid_similarities: Vec<f32>,
}

/// Deterministic `SplitMix64` PRNG step for reproducible K-Means++ and mini-batch sampling.
#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Uniform `f64` in `[0.0, 1.0)` derived from `SplitMix64`.
#[inline]
fn next_unit_f64(state: &mut u64) -> f64 {
    (splitmix64(state) >> 11) as f64 * (1.0 / (1_u64 << 53) as f64)
}

#[inline]
fn nearest_centroid(vec: &[f32], centroids: &[Vec<f32>]) -> (usize, f32) {
    let mut best_c = 0_usize;
    let mut best_sim = f32::NEG_INFINITY;
    for (c_idx, centroid) in centroids.iter().enumerate() {
        let sim = dot_f32_8wide(vec, centroid).clamp(-1.0, 1.0);
        // Strictly greater breaks ties deterministically in favor of lower centroid index.
        if sim > best_sim {
            best_sim = sim;
            best_c = c_idx;
        }
    }
    (best_c, best_sim)
}

fn init_kmeans_pp(unit_vecs: &[Vec<f32>], k: usize, seed: u64) -> Vec<Vec<f32>> {
    let n = unit_vecs.len();
    let mut rng = seed;
    let mut centroids = Vec::with_capacity(k);

    let first_idx = (splitmix64(&mut rng) as usize) % n;
    centroids.push(unit_vecs[first_idx].clone());

    let mut min_dists = vec![f64::INFINITY; n];
    for _ in 1..k {
        let newest = centroids.last().expect("at least one centroid");
        let mut total_weight = 0.0_f64;
        for (i, v) in unit_vecs.iter().enumerate() {
            let dist = (1.0_f64 - dot_f32_8wide(v, newest).clamp(-1.0, 1.0) as f64).max(0.0);
            if dist < min_dists[i] {
                min_dists[i] = dist;
            }
            total_weight += min_dists[i];
        }

        if total_weight <= 1e-12 {
            break;
        }

        let target = next_unit_f64(&mut rng) * total_weight;
        let mut acc = 0.0_f64;
        let mut chosen = n - 1;
        for (i, &w) in min_dists.iter().enumerate() {
            acc += w;
            if acc >= target {
                chosen = i;
                break;
            }
        }
        centroids.push(unit_vecs[chosen].clone());
    }

    centroids
}

fn assign_all(
    unit_vecs: &[Vec<f32>],
    centroids: &[Vec<f32>],
    use_parallel: bool,
) -> (Vec<usize>, Vec<f32>) {
    let pairs: Vec<(usize, f32)> = if use_parallel {
        unit_vecs
            .par_iter()
            .map(|v| nearest_centroid(v, centroids))
            .collect()
    } else {
        unit_vecs
            .iter()
            .map(|v| nearest_centroid(v, centroids))
            .collect()
    };

    let mut assignments = Vec::with_capacity(pairs.len());
    let mut sims = Vec::with_capacity(pairs.len());
    for (c, s) in pairs {
        assignments.push(c);
        sims.push(s);
    }
    (assignments, sims)
}

#[inline]
fn renormalize_in_place(v: &mut [f32]) -> bool {
    let norm = l2_norm(v);
    if !norm.is_finite() || norm <= 1e-12 {
        return false;
    }
    let inv = 1.0_f32 / norm;
    for x in v.iter_mut() {
        *x *= inv;
    }
    true
}

/// Runs deterministic spherical K-Means++ clustering (Lloyd or Mini-Batch) over
/// L2-normalized embedding vectors.
pub fn fit_spherical_kmeans(
    unit_vecs: &[Vec<f32>],
    config: &SemanticConfig,
) -> Result<KMeansResult> {
    config.validate()?;
    if unit_vecs.is_empty() {
        return Ok(KMeansResult {
            centroids: Vec::new(),
            assignments: Vec::new(),
            centroid_similarities: Vec::new(),
        });
    }

    let n = unit_vecs.len();
    let dim = unit_vecs[0].len();
    let k = config.num_clusters.min(n);
    let use_parallel = n >= config.parallel_threshold;

    let mut centroids = init_kmeans_pp(unit_vecs, k, config.seed);
    let actual_k = centroids.len();

    match config.mini_batch_size {
        Some(batch_size) if batch_size < n => {
            let mut rng = config.seed ^ 0xA5A5_5A5A_1234_5678;
            let mut counts = vec![0_u64; actual_k];
            let mut batch_indices = Vec::with_capacity(batch_size);

            for _ in 0..config.max_kmeans_iters {
                batch_indices.clear();
                for _ in 0..batch_size {
                    batch_indices.push((splitmix64(&mut rng) as usize) % n);
                }

                let batch_assign: Vec<usize> =
                    if use_parallel && batch_size >= config.parallel_threshold {
                        batch_indices
                            .par_iter()
                            .map(|&idx| nearest_centroid(&unit_vecs[idx], &centroids).0)
                            .collect()
                    } else {
                        batch_indices
                            .iter()
                            .map(|&idx| nearest_centroid(&unit_vecs[idx], &centroids).0)
                            .collect()
                    };

                for (&vec_idx, &c_idx) in batch_indices.iter().zip(batch_assign.iter()) {
                    counts[c_idx] += 1;
                    let eta = 1.0_f32 / counts[c_idx] as f32;
                    let centroid = &mut centroids[c_idx];
                    let sample = &unit_vecs[vec_idx];
                    for (c_val, &s_val) in centroid.iter_mut().zip(sample.iter()) {
                        *c_val = (1.0 - eta) * *c_val + eta * s_val;
                    }
                    let _ = renormalize_in_place(centroid);
                }
            }
        }
        _ => {
            let mut prev_assignments: Vec<usize> = Vec::new();
            for _ in 0..config.max_kmeans_iters {
                let (assignments, _) = assign_all(unit_vecs, &centroids, use_parallel);
                if assignments == prev_assignments {
                    break;
                }

                let mut sums = vec![vec![0.0_f32; dim]; actual_k];
                let mut counts = vec![0_usize; actual_k];
                for (vec_idx, &c_idx) in assignments.iter().enumerate() {
                    counts[c_idx] += 1;
                    let sum = &mut sums[c_idx];
                    for (acc, &x) in sum.iter_mut().zip(unit_vecs[vec_idx].iter()) {
                        *acc += x;
                    }
                }

                for (c_idx, sum) in sums.into_iter().enumerate() {
                    if counts[c_idx] > 0 {
                        let mut next_c = sum;
                        if renormalize_in_place(&mut next_c) {
                            centroids[c_idx] = next_c;
                        }
                    }
                }

                prev_assignments = assignments;
            }
        }
    }

    let (assignments, centroid_similarities) = assign_all(unit_vecs, &centroids, use_parallel);
    Ok(KMeansResult {
        centroids,
        assignments,
        centroid_similarities,
    })
}

#[cfg(test)]
mod tests {
    use super::fit_spherical_kmeans;
    use crate::config::SemanticConfig;
    use crate::vector::normalize_l2;

    #[test]
    fn spherical_kmeans_separates_orthogonal_topics_deterministically() {
        let mut vecs = Vec::new();
        for i in 0..10 {
            let eps = i as f32 * 0.01;
            vecs.push(normalize_l2(&[1.0, eps, 0.0, 0.0]).expect("topic 0"));
        }
        for i in 0..10 {
            let eps = i as f32 * 0.01;
            vecs.push(normalize_l2(&[0.0, 0.0, 1.0, eps]).expect("topic 1"));
        }

        let cfg = SemanticConfig::new()
            .with_num_clusters(2)
            .with_max_kmeans_iters(15)
            .with_seed(77);

        let r1 = fit_spherical_kmeans(&vecs, &cfg).expect("kmeans 1");
        let r2 = fit_spherical_kmeans(&vecs, &cfg).expect("kmeans 2");
        assert_eq!(r1.assignments, r2.assignments);

        // First 10 docs share one cluster, last 10 share the other cluster.
        let c0 = r1.assignments[0];
        let c1 = r1.assignments[10];
        assert_ne!(c0, c1);
        assert!(r1.assignments[..10].iter().all(|&c| c == c0));
        assert!(r1.assignments[10..].iter().all(|&c| c == c1));
    }
}
