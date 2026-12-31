//! Tier 3 semantic deduplicator (spherical K-Means + intra-cluster cosine dedup + D4 weights).
//!
//! Inspired by:
//! - [SemDeDup (Abbas et al., 2023)](https://arxiv.org/abs/2303.09540)
//! - [D4 (Tirumala et al., NeurIPS 2023)](https://arxiv.org/abs/2308.12284)

use std::cmp::Ordering;

use corpus_dedup_core::{
    validate_doc_batch, BuiltInPolicy, DedupDecision, DedupError, DedupTier, Deduplicator,
    DocRecord, Result, WinnerPolicy,
};
use rayon::prelude::*;

use crate::config::{CentroidTieBreak, SemanticConfig};
use crate::d4::d4_cluster_weight;
use crate::kmeans::fit_spherical_kmeans;
use crate::vector::{dot_f32_8wide, normalize_l2};

/// Tier 3 semantic deduplicator operating on dense `f32` document embeddings.
///
/// # Algorithm
/// 1. Validates and L2-normalizes all provided embeddings (`embedding: Some(...)`); records with
///    `embedding: None` are preserved as unique singletons without failing.
/// 2. Partitions normalized embeddings into macro-clusters via deterministic spherical K-Means++.
/// 3. Within each macro-cluster independently (parallelized across clusters via Rayon), sorts
///    members by `P: WinnerPolicy` (breaking policy ties via centroid similarity and lowest
///    [`DocId`](corpus_dedup_core::DocId)) and greedily deduplicates members whose cosine
///    similarity against a surviving representative reaches `cosine_threshold`.
/// 4. Attaches D4 cluster-density weights (`d4_weight: Some(...)`) to every embedded document
///    (`cluster_size^(-d4_alpha)` for surviving representatives, `0.0` for flagged duplicates).
#[derive(Debug, Clone)]
pub struct SemanticDeduplicator<P: WinnerPolicy = BuiltInPolicy> {
    config: SemanticConfig,
    policy: P,
}

impl<P: WinnerPolicy + Default> Default for SemanticDeduplicator<P> {
    fn default() -> Self {
        Self::with_policy(P::default())
    }
}

impl<P: WinnerPolicy> SemanticDeduplicator<P> {
    /// Builds a validated [`SemanticDeduplicator`] with explicit configuration and policy.
    pub fn new(config: SemanticConfig, policy: P) -> Result<Self> {
        config.validate()?;
        Ok(Self { config, policy })
    }

    /// Builds a [`SemanticDeduplicator`] using [`SemanticConfig::default()`] and `policy`.
    pub fn with_policy(policy: P) -> Self {
        Self {
            config: SemanticConfig::default(),
            policy,
        }
    }

    /// Returns the active [`SemanticConfig`].
    #[inline]
    pub const fn config(&self) -> &SemanticConfig {
        &self.config
    }

    /// Returns the active [`WinnerPolicy`].
    #[inline]
    pub const fn policy(&self) -> &P {
        &self.policy
    }

    fn dedup_macro_cluster(
        &self,
        members: &[usize],
        doc_indices: &[usize],
        unit_vecs: &[Vec<f32>],
        centroid_sims: &[f32],
        docs: &[DocRecord<'_>],
    ) -> Vec<(usize, DedupDecision)> {
        if members.is_empty() {
            return Vec::new();
        }

        let macro_size = members.len();
        let rep_weight = d4_cluster_weight(macro_size, self.config.d4_alpha);

        // Sort members descending by preference: WinnerPolicy -> CentroidTieBreak -> lowest DocId.
        let mut ordered: Vec<usize> = members.to_vec();
        ordered.sort_unstable_by(|&ea, &eb| {
            let da = &docs[doc_indices[ea]].meta;
            let db = &docs[doc_indices[eb]].meta;
            self.policy
                .compare(db, da)
                .then_with(|| match self.config.centroid_tie_break {
                    CentroidTieBreak::CloserToCentroid => {
                        centroid_sims[eb].total_cmp(&centroid_sims[ea])
                    }
                    CentroidTieBreak::FartherFromCentroid => {
                        centroid_sims[ea].total_cmp(&centroid_sims[eb])
                    }
                })
                .then_with(|| da.id.cmp(&db.id))
        });

        let mut reps: Vec<usize> = Vec::new();
        let mut out: Vec<(usize, DedupDecision)> = Vec::with_capacity(macro_size);

        for &emb_idx in &ordered {
            let doc_idx = doc_indices[emb_idx];
            let doc_id = docs[doc_idx].meta.id;
            let cand_vec = &unit_vecs[emb_idx];

            let compare_limit = self
                .config
                .max_reps_per_cluster
                .map_or(reps.len(), |cap| cap.min(reps.len()));

            let mut best_match: Option<(usize, f32)> = None;
            for &rep_emb_idx in &reps[..compare_limit] {
                let sim = dot_f32_8wide(cand_vec, &unit_vecs[rep_emb_idx]).clamp(-1.0, 1.0);
                if sim >= self.config.cosine_threshold {
                    let is_better = match best_match {
                        None => true,
                        Some((_, best_sim)) => sim.total_cmp(&best_sim) == Ordering::Greater,
                    };
                    if is_better {
                        best_match = Some((rep_emb_idx, sim));
                    }
                }
            }

            let decision = match best_match {
                Some((rep_emb_idx, _)) => {
                    let rep_id = docs[doc_indices[rep_emb_idx]].meta.id;
                    DedupDecision::duplicate(doc_id, DedupTier::Semantic, rep_id.as_u64(), rep_id)
                        .with_d4_weight(0.0)
                }
                None => {
                    reps.push(emb_idx);
                    DedupDecision::representative(doc_id, doc_id.as_u64())
                        .with_d4_weight(rep_weight)
                }
            };

            out.push((doc_idx, decision));
        }

        out
    }
}

impl<P: WinnerPolicy> Deduplicator for SemanticDeduplicator<P> {
    fn name(&self) -> &'static str {
        "semantic"
    }

    fn tier(&self) -> Option<DedupTier> {
        Some(DedupTier::Semantic)
    }

    fn deduplicate(&self, docs: &[DocRecord<'_>]) -> Result<Vec<DedupDecision>> {
        self.config.validate()?;
        validate_doc_batch(docs)?;
        if docs.is_empty() {
            return Ok(Vec::new());
        }

        // Extract and L2-normalize all provided embeddings while checking uniform dimensionality.
        let mut expected_dim: Option<usize> = None;
        let mut doc_indices: Vec<usize> = Vec::with_capacity(docs.len());
        let mut unit_vecs: Vec<Vec<f32>> = Vec::with_capacity(docs.len());

        for (doc_idx, doc) in docs.iter().enumerate() {
            let Some(emb) = doc.embedding else {
                continue;
            };
            match expected_dim {
                None => expected_dim = Some(emb.len()),
                Some(dim) if emb.len() != dim => {
                    return Err(DedupError::invalid_input(format!(
                        "doc {} embedding dimension {} does not match batch dimension {dim}",
                        doc.meta.id,
                        emb.len()
                    )));
                }
                Some(_) => {}
            }
            unit_vecs.push(normalize_l2(emb)?);
            doc_indices.push(doc_idx);
        }

        let mut decisions: Vec<DedupDecision> = docs
            .iter()
            .map(|doc| DedupDecision::unique(doc.meta.id))
            .collect();

        if unit_vecs.is_empty() {
            return Ok(decisions);
        }

        let kmeans = fit_spherical_kmeans(&unit_vecs, &self.config)?;
        let num_clusters = kmeans.centroids.len();
        let mut macro_clusters: Vec<Vec<usize>> = vec![Vec::new(); num_clusters];
        for (emb_idx, &cluster_idx) in kmeans.assignments.iter().enumerate() {
            macro_clusters[cluster_idx].push(emb_idx);
        }

        let use_parallel = unit_vecs.len() >= self.config.parallel_threshold;
        let cluster_outputs: Vec<Vec<(usize, DedupDecision)>> = if use_parallel {
            macro_clusters
                .par_iter()
                .map(|members| {
                    self.dedup_macro_cluster(
                        members,
                        &doc_indices,
                        &unit_vecs,
                        &kmeans.centroid_similarities,
                        docs,
                    )
                })
                .collect()
        } else {
            macro_clusters
                .iter()
                .map(|members| {
                    self.dedup_macro_cluster(
                        members,
                        &doc_indices,
                        &unit_vecs,
                        &kmeans.centroid_similarities,
                        docs,
                    )
                })
                .collect()
        };

        for group in cluster_outputs {
            for (doc_idx, decision) in group {
                decisions[doc_idx] = decision;
            }
        }

        Ok(decisions)
    }
}

#[cfg(test)]
mod tests {
    use corpus_dedup_core::{
        BuiltInPolicy, DedupTier, Deduplicator, DocId, DocMeta, DocRecord, HighestQuality,
    };

    use super::SemanticDeduplicator;
    use crate::config::{CentroidTieBreak, SemanticConfig};

    #[test]
    fn semantic_dedup_merges_high_cosine_pairs_elects_highest_quality_and_assigns_d4_weights() {
        // Cluster 0 (crowded, 3 docs): doc 1 & doc 2 are near-identical (cos > 0.99),
        // doc 3 is nearby in same topic (~0.80 < 0.92 so kept as distinct rep in crowded cluster).
        // Cluster 1 (sparse, 1 doc): doc 4 on orthogonal topic -> higher D4 weight than cluster 0!
        let e1 = [1.0_f32, 0.02, 0.0, 0.0];
        let e2 = [1.0_f32, 0.03, 0.0, 0.0];
        let e3 = [0.80_f32, 0.60, 0.0, 0.0];
        let e4 = [0.0_f32, 0.0, 1.0, 0.0];

        let docs = [
            DocRecord::from_embedding(DocMeta::new(DocId(1), 100).with_quality_score(0.5), &e1),
            DocRecord::from_embedding(DocMeta::new(DocId(2), 100).with_quality_score(0.95), &e2),
            DocRecord::from_embedding(DocMeta::new(DocId(3), 100).with_quality_score(0.7), &e3),
            DocRecord::from_embedding(DocMeta::new(DocId(4), 100).with_quality_score(0.6), &e4),
            DocRecord::from_text(DocId(5), "no embedding"),
        ];

        let cfg = SemanticConfig::new()
            .with_cosine_threshold(0.92)
            .with_num_clusters(2)
            .with_d4_alpha(0.5);
        let dedup = SemanticDeduplicator::new(cfg, HighestQuality).expect("valid semantic dedup");

        let decisions = dedup.deduplicate(&docs).expect("semantic dedup succeeds");
        assert_eq!(decisions.len(), 5);
        for d in &decisions {
            assert!(d.validate().is_ok());
        }

        // Doc 2 beats Doc 1 under HighestQuality.
        assert!(decisions[0].is_duplicate);
        assert_eq!(decisions[0].tier, Some(DedupTier::Semantic));
        assert_eq!(decisions[0].duplicate_of, Some(DocId(2)));
        assert_eq!(decisions[0].cluster_id, 2);
        assert_eq!(decisions[0].d4_weight, Some(0.0));

        assert!(!decisions[1].is_duplicate);
        assert_eq!(decisions[1].cluster_id, 2);

        // Doc 3 is distinct (< 0.92) and Doc 4 is in sparse singleton cluster.
        assert!(!decisions[2].is_duplicate);
        assert!(!decisions[3].is_duplicate);

        // D4 weight for sparse cluster 1 (size 1 -> 1.0) strictly exceeds crowded cluster 0 (size 3 -> ~0.577).
        let w_crowded = decisions[1].d4_weight.expect("crowded weight");
        let w_sparse = decisions[3].d4_weight.expect("sparse weight");
        assert!(
            w_sparse > w_crowded,
            "w_sparse={w_sparse}, w_crowded={w_crowded}"
        );
        assert!((w_sparse - 1.0).abs() < 1e-6);

        // Doc 5 without embedding stays unique with no D4 weight.
        assert!(!decisions[4].is_duplicate);
        assert_eq!(decisions[4].d4_weight, None);
    }

    #[test]
    fn parallel_mini_batch_and_serial_lloyd_are_deterministic_and_validate_dimensions() {
        let mut embs = Vec::new();
        for cluster in 0..4 {
            for i in 0..12 {
                let mut v = vec![0.0_f32; 16];
                v[cluster * 4] = 1.0;
                v[cluster * 4 + 1] = (i % 3) as f32 * 0.01;
                embs.push(v);
            }
        }
        let docs: Vec<DocRecord<'_>> = embs
            .iter()
            .enumerate()
            .map(|(i, e)| {
                DocRecord::from_embedding(
                    DocMeta::new(DocId(i as u64 + 1), 64).with_quality_score((i % 5) as f32),
                    e,
                )
            })
            .collect();

        let base = SemanticConfig::new()
            .with_num_clusters(4)
            .with_cosine_threshold(0.95)
            .with_centroid_tie_break(CentroidTieBreak::FartherFromCentroid);

        let seq =
            SemanticDeduplicator::new(base.with_parallel_threshold(usize::MAX), HighestQuality)
                .expect("seq");
        let par = SemanticDeduplicator::new(base.with_parallel_threshold(1), HighestQuality)
            .expect("par");
        assert_eq!(
            seq.deduplicate(&docs).expect("seq run"),
            par.deduplicate(&docs).expect("par run")
        );

        let mb = SemanticDeduplicator::new(
            base.with_mini_batch_size(Some(16)),
            BuiltInPolicy::HighestQuality,
        )
        .expect("mini-batch");
        let mb_out = mb.deduplicate(&docs).expect("mini-batch run");
        assert_eq!(mb_out.len(), docs.len());
        assert!(mb_out.iter().any(|d| d.is_duplicate));

        // Fail-closed on dimension mismatch and dyn dispatch check.
        let dyn_dedup: Box<dyn Deduplicator> =
            Box::new(SemanticDeduplicator::<BuiltInPolicy>::default());
        assert_eq!(dyn_dedup.name(), "semantic");
        assert_eq!(dyn_dedup.tier(), Some(DedupTier::Semantic));

        let bad_a = [1.0_f32, 0.0];
        let bad_b = [1.0_f32, 0.0, 0.0];
        let mismatched = [
            DocRecord::from_embedding(DocMeta::new(DocId(1), 10), &bad_a),
            DocRecord::from_embedding(DocMeta::new(DocId(2), 10), &bad_b),
        ];
        assert!(dyn_dedup.deduplicate(&mismatched).is_err());
    }
}
