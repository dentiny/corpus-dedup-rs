//! 3-tier funnel orchestrator (`Exact -> Fuzzy -> Semantic`) with canonical cluster unification.

use std::collections::HashMap;

use corpus_dedup_core::{
    validate_doc_batch, BuiltInPolicy, DedupDecision, DedupTier, Deduplicator, DocId, DocRecord,
    Result, WinnerPolicy,
};
use corpus_dedup_exact::ExactDeduplicator;
use corpus_dedup_fuzzy::FuzzyDeduplicator;
use corpus_dedup_semantic::SemanticDeduplicator;

use super::config::PipelineConfig;
use super::stats::{PipelineOutput, PipelineStats};

/// Unified 3-tier deduplication funnel (`Exact -> Fuzzy -> Semantic`).
///
/// Only surviving representatives from each stage advance to the next stage, keeping total
/// compute minimal while preserving strict tier priority (`Exact > Fuzzy > Semantic`) and
/// 1:1 row conservation. After all enabled stages complete, `duplicate_of` and `cluster_id`
/// pointers are canonically resolved to the final surviving representative so cross-tier
/// duplicate chains share a single unified `cluster_id`.
#[derive(Debug, Clone)]
pub struct DedupPipeline<P: WinnerPolicy + Clone = BuiltInPolicy> {
    config: PipelineConfig,
    exact: Option<ExactDeduplicator<P>>,
    fuzzy: Option<FuzzyDeduplicator<P>>,
    semantic: Option<SemanticDeduplicator<P>>,
}

impl<P: WinnerPolicy + Clone + Default> Default for DedupPipeline<P> {
    fn default() -> Self {
        Self::with_policy(P::default())
    }
}

impl<P: WinnerPolicy + Clone> DedupPipeline<P> {
    /// Constructs a validated 3-tier [`DedupPipeline`] from `config` and `policy`.
    pub fn new(config: PipelineConfig, policy: P) -> Result<Self> {
        config.validate()?;
        let exact = config
            .exact
            .clone()
            .map(|cfg| ExactDeduplicator::new(cfg, policy.clone()));
        let fuzzy = config
            .fuzzy
            .clone()
            .map(|cfg| FuzzyDeduplicator::new(cfg, policy.clone()))
            .transpose()?;
        let semantic = config
            .semantic
            .map(|cfg| SemanticDeduplicator::new(cfg, policy.clone()))
            .transpose()?;

        Ok(Self {
            config,
            exact,
            fuzzy,
            semantic,
        })
    }

    /// Constructs a full 3-tier pipeline with default configs and the specified `policy`.
    pub fn with_policy(policy: P) -> Self {
        Self::new(PipelineConfig::default(), policy).expect("default PipelineConfig is valid")
    }

    /// Returns the active [`PipelineConfig`].
    #[inline]
    pub const fn config(&self) -> &PipelineConfig {
        &self.config
    }

    /// Executes the 3-tier funnel and returns both 1:1 aligned decisions and [`PipelineStats`].
    pub fn run(&self, docs: &[DocRecord<'_>]) -> Result<PipelineOutput> {
        let decisions = self.deduplicate(docs)?;
        let stats = PipelineStats::from_decisions(&decisions);
        Ok(PipelineOutput { decisions, stats })
    }

    fn apply_stage(
        stage: &dyn Deduplicator,
        docs: &[DocRecord<'_>],
        surviving: &mut Vec<usize>,
        decisions: &mut [DedupDecision],
    ) -> Result<()> {
        if surviving.is_empty() {
            return Ok(());
        }

        let stage_docs: Vec<DocRecord<'_>> = surviving.iter().map(|&idx| docs[idx]).collect();
        let stage_decisions = stage.deduplicate(&stage_docs)?;

        let mut next_surviving = Vec::with_capacity(surviving.len());
        for (&orig_idx, stage_decision) in surviving.iter().zip(stage_decisions) {
            if stage_decision.is_duplicate {
                decisions[orig_idx] = stage_decision;
            } else {
                if let Some(weight) = stage_decision.d4_weight {
                    decisions[orig_idx].d4_weight = Some(weight);
                }
                next_surviving.push(orig_idx);
            }
        }

        *surviving = next_surviving;
        Ok(())
    }

    /// Resolves multi-tier `duplicate_of` chains so every duplicate points directly to its
    /// final surviving representative and shares that representative's canonical `cluster_id`,
    /// while preserving the earliest `DedupTier` (`Exact > Fuzzy > Semantic`) that caught it.
    fn canonicalize_cross_tier_clusters(docs: &[DocRecord<'_>], decisions: &mut [DedupDecision]) {
        let id_to_idx: HashMap<DocId, usize> = docs
            .iter()
            .enumerate()
            .map(|(i, doc)| (doc.meta.id, i))
            .collect();
        let any_d4 = decisions.iter().any(|d| d.d4_weight.is_some());

        for idx in 0..decisions.len() {
            if !decisions[idx].is_duplicate {
                decisions[idx].cluster_id = decisions[idx].doc_id.as_u64();
                continue;
            }

            let mut cur_idx = idx;
            let mut steps = 0_usize;
            while decisions[cur_idx].is_duplicate && steps < decisions.len() {
                let Some(parent_id) = decisions[cur_idx].duplicate_of else {
                    break;
                };
                let Some(&parent_idx) = id_to_idx.get(&parent_id) else {
                    break;
                };
                cur_idx = parent_idx;
                steps += 1;
            }

            let final_rep_id = decisions[cur_idx].doc_id;
            decisions[idx].duplicate_of = Some(final_rep_id);
            decisions[idx].cluster_id = final_rep_id.as_u64();
            if any_d4 && decisions[idx].d4_weight.is_none() {
                decisions[idx].d4_weight = Some(0.0);
            }
        }
    }
}

impl<P: WinnerPolicy + Clone> Deduplicator for DedupPipeline<P> {
    fn name(&self) -> &'static str {
        "pipeline"
    }

    fn tier(&self) -> Option<DedupTier> {
        None
    }

    fn deduplicate(&self, docs: &[DocRecord<'_>]) -> Result<Vec<DedupDecision>> {
        validate_doc_batch(docs)?;
        if docs.is_empty() {
            return Ok(Vec::new());
        }

        let mut decisions: Vec<DedupDecision> = docs
            .iter()
            .map(|doc| DedupDecision::unique(doc.meta.id))
            .collect();
        let mut surviving: Vec<usize> = (0..docs.len()).collect();

        if let Some(ref exact) = self.exact {
            Self::apply_stage(exact, docs, &mut surviving, &mut decisions)?;
        }
        if let Some(ref fuzzy) = self.fuzzy {
            Self::apply_stage(fuzzy, docs, &mut surviving, &mut decisions)?;
        }
        if let Some(ref semantic) = self.semantic {
            Self::apply_stage(semantic, docs, &mut surviving, &mut decisions)?;
        }

        Self::canonicalize_cross_tier_clusters(docs, &mut decisions);
        Ok(decisions)
    }
}

#[cfg(test)]
mod tests {
    use corpus_dedup_core::{
        BuiltInPolicy, DedupTier, Deduplicator, DocId, DocRecord, HighestQuality, LowestId,
    };
    use corpus_dedup_fuzzy::{FuzzyConfig, LshConfig, MinHashConfig, ShingleMode};
    use corpus_dedup_semantic::SemanticConfig;

    use super::DedupPipeline;
    use crate::pipeline::PipelineConfig;

    #[test]
    fn three_tier_funnel_respects_priority_order_unifies_clusters_and_conserves_all_rows() {
        // Doc 1 & Doc 2: exact duplicates (after normalization). Doc 1 wins Exact (higher quality).
        // Doc 3: fuzzy near-duplicate of Doc 1 with HIGHER quality than Doc 1 -> Doc 3 wins Fuzzy!
        //        Cross-tier chain: Doc 2 (Exact -> Doc 1) and Doc 1 (Fuzzy -> Doc 3)
        //        => canonical cluster_id for Doc 1, 2, 3 must unify to Doc 3 while Doc 2 keeps Exact!
        // Doc 4: completely different wording (escapes Exact & Fuzzy), but nearly identical embedding
        //        to Doc 3 with LOWER quality -> caught by Semantic against Doc 3!
        // Doc 5: completely unique topic & embedding -> survives all 3 tiers.
        let text_a =
            "Apache Arrow provides a language independent columnar memory format for flat \
                      and hierarchical data organized for efficient analytic operations on modern \
                      CPUs and GPUs across distributed engines and storage layers.";
        let text_a_exact_copy = "  APACHE ARROW provides a language independent columnar memory \
                                 format for flat and hierarchical data organized for efficient \
                                 analytic operations on modern CPUs and GPUs across distributed \
                                 engines and storage layers!!  ";
        let text_a_fuzzy_better = "Apache Arrow provides a language independent columnar memory \
                                   format for flat and hierarchical data organized for efficient \
                                   analytic operations on modern CPUs and GPUs across distributed \
                                   engines and query layers.";
        let text_a_paraphrase = "Columnar in memory interchange standards let analytics systems \
                                 share buffers across languages without serialization overhead.";
        let text_unrelated = "Baking sourdough bread requires flour water salt natural starter \
                              culture patient bulk fermentation and a very hot Dutch oven.";

        let emb_arrow_1 = [1.0_f32, 0.01, 0.0, 0.0];
        let emb_arrow_2 = [1.0_f32, 0.01, 0.0, 0.0];
        let emb_arrow_3 = [1.0_f32, 0.02, 0.0, 0.0];
        let emb_arrow_para = [1.0_f32, 0.03, 0.0, 0.0];
        let emb_bread = [0.0_f32, 0.0, 1.0, 0.0];

        let docs = [
            DocRecord::from_text(DocId(1), text_a)
                .with_quality_score(0.70)
                .with_embedding(&emb_arrow_1),
            DocRecord::from_text(DocId(2), text_a_exact_copy)
                .with_quality_score(0.50)
                .with_embedding(&emb_arrow_2),
            DocRecord::from_text(DocId(3), text_a_fuzzy_better)
                .with_quality_score(0.95)
                .with_embedding(&emb_arrow_3),
            DocRecord::from_text(DocId(4), text_a_paraphrase)
                .with_quality_score(0.60)
                .with_embedding(&emb_arrow_para),
            DocRecord::from_text(DocId(5), text_unrelated)
                .with_quality_score(0.80)
                .with_embedding(&emb_bread),
        ];

        let cfg = PipelineConfig::new()
            .with_fuzzy(Some(
                FuzzyConfig::new()
                    .with_minhash(MinHashConfig::new().with_shingle_mode(ShingleMode::WordNgram(3)))
                    .with_lsh(LshConfig::new(26, 10).expect("valid lsh")),
            ))
            .with_semantic(Some(
                SemanticConfig::new()
                    .with_num_clusters(2)
                    .with_cosine_threshold(0.92),
            ));

        let pipeline = DedupPipeline::new(cfg, HighestQuality).expect("valid pipeline");
        let output = pipeline.run(&docs).expect("pipeline run succeeds");
        let d = &output.decisions;

        // Strict 1:1 row conservation and decision invariant checks.
        assert_eq!(d.len(), docs.len());
        for (idx, decision) in d.iter().enumerate() {
            assert_eq!(decision.doc_id, docs[idx].meta.id);
            assert!(decision.validate().is_ok());
        }

        // Doc 1 caught by Fuzzy against Doc 3.
        assert!(d[0].is_duplicate);
        assert_eq!(d[0].tier, Some(DedupTier::Fuzzy));
        assert_eq!(d[0].duplicate_of, Some(DocId(3)));
        assert_eq!(d[0].cluster_id, 3);

        // Doc 2 caught by Exact (priority Exact > Fuzzy), with cluster_id & duplicate_of
        // canonically resolved to final surviving representative Doc 3!
        assert!(d[1].is_duplicate);
        assert_eq!(d[1].tier, Some(DedupTier::Exact));
        assert_eq!(d[1].duplicate_of, Some(DocId(3)));
        assert_eq!(d[1].cluster_id, 3);

        // Doc 3 survives all 3 tiers as canonical representative of cluster 3.
        assert!(!d[2].is_duplicate);
        assert_eq!(d[2].tier, None);
        assert_eq!(d[2].duplicate_of, None);
        assert_eq!(d[2].cluster_id, 3);
        assert!(d[2].d4_weight.is_some());

        // Doc 4 caught by Semantic against Doc 3.
        assert!(d[3].is_duplicate);
        assert_eq!(d[3].tier, Some(DedupTier::Semantic));
        assert_eq!(d[3].duplicate_of, Some(DocId(3)));
        assert_eq!(d[3].cluster_id, 3);
        assert_eq!(d[3].d4_weight, Some(0.0));

        // Doc 5 survives uniquely in its own singleton cluster.
        assert!(!d[4].is_duplicate);
        assert_eq!(d[4].cluster_id, 5);
        assert_eq!(d[4].d4_weight, Some(1.0));

        // Verify per-tier telemetry summary.
        assert_eq!(output.stats.total_docs, 5);
        assert_eq!(output.stats.kept_docs, 2);
        assert_eq!(output.stats.exact_duplicates, 1);
        assert_eq!(output.stats.fuzzy_duplicates, 1);
        assert_eq!(output.stats.semantic_duplicates, 1);
        assert_eq!(output.stats.total_duplicates(), 3);
        assert!((output.stats.dedup_ratio() - 0.6).abs() < 1e-12);
    }

    #[test]
    fn preset_pipelines_exact_and_fuzzy_and_exact_and_semantic_work_as_configured() {
        let pipeline =
            DedupPipeline::new(PipelineConfig::exact_and_fuzzy(), LowestId).expect("valid");
        let dyn_dedup: Box<dyn Deduplicator> = Box::new(pipeline);
        assert_eq!(dyn_dedup.name(), "pipeline");
        assert_eq!(dyn_dedup.tier(), None);

        let docs = [
            DocRecord::from_text(DocId(10), "Exact same sentence!"),
            DocRecord::from_text(DocId(20), "exact same sentence"),
            DocRecord::from_text(DocId(30), "Something completely unique."),
        ];
        let decisions = dyn_dedup.deduplicate(&docs).expect("exact_and_fuzzy run");
        assert_eq!(decisions.len(), 3);
        assert!(!decisions[0].is_duplicate);
        assert!(decisions[1].is_duplicate);
        assert_eq!(decisions[1].tier, Some(DedupTier::Exact));
        assert!(!decisions[2].is_duplicate);

        // `exact_and_semantic` skips Fuzzy and catches exact + semantic duplicates directly.
        let e1 = [1.0_f32, 0.0, 0.0, 0.0];
        let e2 = [1.0_f32, 0.0, 0.0, 0.0];
        let e3 = [0.99_f32, 0.05, 0.0, 0.0];
        let sft_docs = [
            DocRecord::from_text(DocId(1), "What is Rust?").with_embedding(&e1),
            DocRecord::from_text(DocId(2), "what is rust").with_embedding(&e2),
            DocRecord::from_text(DocId(3), "Explain the Rust programming language.")
                .with_embedding(&e3),
        ];
        let es_cfg = PipelineConfig::exact_and_semantic().with_semantic(Some(
            SemanticConfig::new()
                .with_num_clusters(1)
                .with_cosine_threshold(0.92),
        ));
        assert!(es_cfg.fuzzy.is_none());
        let es_out = DedupPipeline::new(es_cfg, LowestId)
            .expect("valid exact_and_semantic")
            .run(&sft_docs)
            .expect("exact_and_semantic run");
        assert_eq!(es_out.stats.exact_duplicates, 1);
        assert_eq!(es_out.stats.fuzzy_duplicates, 0);
        assert_eq!(es_out.stats.semantic_duplicates, 1);
        assert_eq!(es_out.stats.kept_docs, 1);

        // Verify remaining single-tier presets construct and validate cleanly.
        assert!(PipelineConfig::exact_only().validate().is_ok());
        assert!(PipelineConfig::semantic_only().validate().is_ok());

        // Empty batch returns empty output.
        let default_pipe = DedupPipeline::<BuiltInPolicy>::default();
        let empty = default_pipe.run(&[]).expect("empty run");
        assert!(empty.decisions.is_empty());
        assert_eq!(empty.stats.dedup_ratio(), 0.0);
    }
}
