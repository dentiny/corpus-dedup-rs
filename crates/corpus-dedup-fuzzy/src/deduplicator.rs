//! Tier 2 fuzzy deduplicator combining MinHash, LSH star-graph emission, lock-free DSU,
//! winner election, optional non-transitive rescue, and optional NVMe out-of-core spilling.

use std::collections::HashMap;

use corpus_dedup_core::{
    validate_doc_batch, BuiltInPolicy, DedupDecision, DedupError, DedupTier, Deduplicator,
    DocRecord, ExternalBucketSorter, Result, SpillConfig, WinnerPolicy,
};
use rayon::prelude::*;

use crate::config::FuzzyConfig;
use crate::dsu::{ParallelDsu, SerialDsu};
use crate::lsh::{
    emit_signature_bands, emit_star_edges_from_sorted, BandEntry, CandidateEdge,
    StreamingStarEmitter,
};
use crate::minhash::{MinHashSignature, MinHasher};
use crate::rescue::resolve_cluster;

struct ComponentResult {
    roots: Vec<u32>,
    retained_signatures: Option<Vec<Option<MinHashSignature>>>,
}

/// Tier 2 fuzzy near-duplicate detector (`MinHash + LSH + Star Graph + Lock-Free DSU`).
#[derive(Debug, Clone)]
pub struct FuzzyDeduplicator<P: WinnerPolicy = BuiltInPolicy> {
    config: FuzzyConfig,
    hasher: MinHasher,
    policy: P,
}

impl<P: WinnerPolicy + Default> Default for FuzzyDeduplicator<P> {
    fn default() -> Self {
        Self::with_policy(P::default())
    }
}

impl<P: WinnerPolicy> FuzzyDeduplicator<P> {
    /// Builds a validated [`FuzzyDeduplicator`] from `config` and `policy`.
    pub fn new(config: FuzzyConfig, policy: P) -> Result<Self> {
        config.validate()?;
        let hasher = MinHasher::new(config.minhash)?;
        Ok(Self {
            config,
            hasher,
            policy,
        })
    }

    /// Builds a [`FuzzyDeduplicator`] using [`FuzzyConfig::default()`] and `policy`.
    pub fn with_policy(policy: P) -> Self {
        let config = FuzzyConfig::default();
        let hasher = MinHasher::new(config.minhash).expect("default FuzzyConfig is always valid");
        Self {
            config,
            hasher,
            policy,
        }
    }

    /// Returns the active [`FuzzyConfig`].
    #[inline]
    pub const fn config(&self) -> &FuzzyConfig {
        &self.config
    }

    /// Returns the active [`WinnerPolicy`].
    #[inline]
    pub const fn policy(&self) -> &P {
        &self.policy
    }

    fn sketch_batch(
        &self,
        docs: &[DocRecord<'_>],
        use_parallel: bool,
    ) -> Vec<Option<MinHashSignature>> {
        if use_parallel {
            docs.par_iter()
                .map(|doc| self.hasher.sketch_text(doc.text))
                .collect()
        } else {
            docs.iter()
                .map(|doc| self.hasher.sketch_text(doc.text))
                .collect()
        }
    }

    fn build_band_entries(
        &self,
        signatures: &[Option<MinHashSignature>],
        use_parallel: bool,
    ) -> Result<Vec<BandEntry>> {
        let lsh = &self.config.lsh;
        if use_parallel {
            let per_doc: Vec<Result<Vec<BandEntry>>> = signatures
                .par_iter()
                .enumerate()
                .filter_map(|(idx, sig)| {
                    sig.as_ref().map(|s| {
                        let mut buf = Vec::with_capacity(lsh.num_bands);
                        emit_signature_bands(idx as u32, s, lsh, &mut buf)?;
                        Ok(buf)
                    })
                })
                .collect();

            let total: usize = per_doc
                .iter()
                .filter_map(|r| r.as_ref().ok().map(Vec::len))
                .sum();
            let mut entries = Vec::with_capacity(total);
            for chunk in per_doc {
                entries.extend(chunk?);
            }
            Ok(entries)
        } else {
            let mut entries = Vec::with_capacity(signatures.len() * lsh.num_bands);
            for (idx, sig) in signatures.iter().enumerate() {
                if let Some(s) = sig {
                    emit_signature_bands(idx as u32, s, lsh, &mut entries)?;
                }
            }
            Ok(entries)
        }
    }

    fn compute_components_in_memory(
        &self,
        docs: &[DocRecord<'_>],
        use_parallel: bool,
    ) -> Result<ComponentResult> {
        let signatures = self.sketch_batch(docs, use_parallel);
        let mut entries = self.build_band_entries(&signatures, use_parallel)?;

        // Drop signatures early when non-transitive rescue is disabled to minimize peak RAM.
        let retained_signatures = if self.config.non_transitive_rescue_threshold.is_some() {
            Some(signatures)
        } else {
            drop(signatures);
            None
        };

        if use_parallel {
            entries.par_sort_unstable();
        } else {
            entries.sort_unstable();
        }

        let roots = if use_parallel {
            let mut edges: Vec<CandidateEdge> = Vec::new();
            let _stats = emit_star_edges_from_sorted(&entries, &self.config.lsh, |e| edges.push(e));
            drop(entries);
            let dsu = ParallelDsu::new(docs.len())?;
            dsu.union_edges_par(&edges);
            dsu.into_components()
        } else {
            let mut dsu = SerialDsu::new(docs.len())?;
            let _stats = emit_star_edges_from_sorted(&entries, &self.config.lsh, |edge| {
                dsu.union(edge.u, edge.v);
            });
            drop(entries);
            dsu.into_components()
        };

        Ok(ComponentResult {
            roots,
            retained_signatures,
        })
    }

    fn compute_components_out_of_core(
        &self,
        docs: &[DocRecord<'_>],
        spill_config: &SpillConfig,
        use_parallel: bool,
    ) -> Result<ComponentResult> {
        let mut sorter = ExternalBucketSorter::<BandEntry>::new(spill_config.clone())?;
        let retain_sigs = self.config.non_transitive_rescue_threshold.is_some();
        let mut retained_signatures = retain_sigs.then(|| Vec::with_capacity(docs.len()));

        // Stream document sketching and band emission in bounded chunks so we never hold
        // all `num_bands * N` band entries (or unneeded signatures) in RAM at once.
        let docs_per_chunk = (sorter.max_buffer_records() / self.config.lsh.num_bands).max(16);
        let mut doc_bands = Vec::with_capacity(self.config.lsh.num_bands);

        for (chunk_idx, chunk) in docs.chunks(docs_per_chunk).enumerate() {
            let base = chunk_idx * docs_per_chunk;
            let chunk_sigs = self.sketch_batch(chunk, use_parallel);
            for (offset, sig) in chunk_sigs.into_iter().enumerate() {
                if let Some(ref s) = sig {
                    doc_bands.clear();
                    emit_signature_bands(
                        (base + offset) as u32,
                        s,
                        &self.config.lsh,
                        &mut doc_bands,
                    )?;
                    for &entry in &doc_bands {
                        sorter.push(entry)?;
                    }
                }
                if let Some(ref mut all_sigs) = retained_signatures {
                    all_sigs.push(sig);
                }
            }
        }

        // Stream sorted partitions through StreamingStarEmitter directly into compact DSU.
        let mut dsu = SerialDsu::new(docs.len())?;
        {
            let mut emitter = StreamingStarEmitter::new(self.config.lsh, |edge| {
                dsu.union(edge.u, edge.v);
            });
            sorter.finish_sorted(|entry| {
                emitter.push(entry);
                Ok(())
            })?;
            let _stats = emitter.finish();
        }

        Ok(ComponentResult {
            roots: dsu.into_components(),
            retained_signatures,
        })
    }
}

impl<P: WinnerPolicy> Deduplicator for FuzzyDeduplicator<P> {
    fn name(&self) -> &'static str {
        "fuzzy"
    }

    fn tier(&self) -> Option<DedupTier> {
        Some(DedupTier::Fuzzy)
    }

    fn deduplicate(&self, docs: &[DocRecord<'_>]) -> Result<Vec<DedupDecision>> {
        validate_doc_batch(docs)?;
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        if docs.len() > u32::MAX as usize {
            return Err(DedupError::CapacityExceeded {
                count: docs.len(),
                max: u32::MAX as usize,
            });
        }

        let use_parallel = docs.len() >= self.config.parallel_threshold;
        let ComponentResult {
            roots,
            retained_signatures,
        } = match self.config.spill.as_ref() {
            Some(spill) => self.compute_components_out_of_core(docs, spill, use_parallel)?,
            None => self.compute_components_in_memory(docs, use_parallel)?,
        };

        // Fast singleton bypass: count component sizes in O(N) so singleton documents never
        // allocate cluster Vecs or touch a HashMap.
        let mut comp_sizes = vec![0_u32; docs.len()];
        for &r in &roots {
            comp_sizes[r as usize] += 1;
        }

        let mut clusters: HashMap<u32, Vec<u32>> = HashMap::new();
        for (idx, &r) in roots.iter().enumerate() {
            if comp_sizes[r as usize] > 1 {
                clusters
                    .entry(r)
                    .or_insert_with(|| Vec::with_capacity(comp_sizes[r as usize] as usize))
                    .push(idx as u32);
            }
        }

        let mut decisions: Vec<DedupDecision> = docs
            .iter()
            .map(|doc| DedupDecision::unique(doc.meta.id))
            .collect();

        for members in clusters.values() {
            resolve_cluster(
                members,
                docs,
                retained_signatures.as_deref(),
                &self.policy,
                self.config.non_transitive_rescue_threshold,
                &mut decisions,
            )?;
        }

        Ok(decisions)
    }
}

#[cfg(test)]
mod tests {
    use corpus_dedup_core::{
        BuiltInPolicy, DedupTier, Deduplicator, DocId, DocRecord, HighestQuality, LowestId,
        SpillConfig,
    };

    use super::FuzzyDeduplicator;
    use crate::config::FuzzyConfig;
    use crate::lsh::{HotBucketPolicy, LshConfig};
    use crate::minhash::{MinHashAlgorithm, MinHashConfig};
    use crate::shingling::ShingleMode;

    fn token_doc(prefix: &str, start: usize, end: usize) -> String {
        (start..end)
            .map(|i| format!("{prefix}_{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn near_duplicate_web_page_is_caught_and_highest_quality_wins() {
        let doc1 = "Apache Arrow provides a language independent columnar memory format for flat \
                    and hierarchical data organized for efficient analytic operations on modern \
                    CPUs and GPUs across distributed data processing engines and storage layers.";
        let doc2 = "Apache Arrow provides a language independent columnar memory format for flat \
                    and hierarchical data organized for efficient analytic operations on modern \
                    CPUs and GPUs across distributed data processing engines and query layers.";
        let unrelated = "Sourdough fermentation relies on wild yeast and lactobacilli converting \
                         starches into organic acids carbon dioxide and complex aromatic flavor \
                         compounds over slow cold proofing cycles inside a bakery kitchen.";

        let cfg = FuzzyConfig::new()
            .with_minhash(MinHashConfig::new().with_shingle_mode(ShingleMode::WordNgram(3)))
            .with_lsh(LshConfig::new(26, 10).expect("valid lsh"));
        let dedup = FuzzyDeduplicator::new(cfg, HighestQuality).expect("valid fuzzy dedup");

        let docs = [
            DocRecord::from_text(DocId(1), doc1).with_quality_score(0.4),
            DocRecord::from_text(DocId(2), doc2).with_quality_score(0.95),
            DocRecord::from_text(DocId(3), unrelated).with_quality_score(0.99),
            DocRecord::from_text(DocId(4), "short"), // skipped by Fuzzy
        ];

        let decisions = dedup.deduplicate(&docs).expect("fuzzy dedup succeeds");
        assert_eq!(decisions.len(), 4);
        for d in &decisions {
            assert!(d.validate().is_ok());
        }

        // DocId(2) beats DocId(1) under HighestQuality.
        assert!(decisions[0].is_duplicate);
        assert_eq!(decisions[0].tier, Some(DedupTier::Fuzzy));
        assert_eq!(decisions[0].duplicate_of, Some(DocId(2)));
        assert_eq!(decisions[0].cluster_id, 2);

        assert!(!decisions[1].is_duplicate);
        assert_eq!(decisions[1].cluster_id, 2);

        // Unrelated and short docs remain unique.
        assert!(!decisions[2].is_duplicate);
        assert_eq!(decisions[2].cluster_id, 3);
        assert!(!decisions[3].is_duplicate);
        assert_eq!(decisions[3].cluster_id, 4);
    }

    #[test]
    fn non_transitive_rescue_saves_endpoint_of_a_b_c_chain() {
        // Construct overlapping token ranges (3-grams):
        // A = 0..100, B = 20..120 (J(A,B) ≈ 0.67), C = 40..140 (J(B,C) ≈ 0.67, J(A,C) ≈ 0.43).
        let text_a = token_doc("tok", 0, 100);
        let text_b = token_doc("tok", 20, 120);
        let text_c = token_doc("tok", 40, 140);

        let docs = [
            DocRecord::from_text(DocId(1), &text_a),
            DocRecord::from_text(DocId(2), &text_b),
            DocRecord::from_text(DocId(3), &text_c),
        ];

        // Permissive LSH (threshold ~0.55) chains A-B and B-C into one connected component.
        let base_cfg = FuzzyConfig::from_threshold(0.55, 260)
            .expect("valid threshold")
            .with_minhash(
                MinHashConfig::new()
                    .with_num_hashes(260)
                    .with_shingle_mode(ShingleMode::WordNgram(3)),
            );

        // Without rescue: transitive closure merges all three under DocId(1).
        let no_rescue = FuzzyDeduplicator::new(base_cfg.clone(), LowestId).expect("valid");
        let d_no_rescue = no_rescue.deduplicate(&docs).expect("dedup without rescue");
        assert!(!d_no_rescue[0].is_duplicate);
        assert!(d_no_rescue[1].is_duplicate);
        assert!(d_no_rescue[2].is_duplicate);

        // With rescue at 0.58: B still matches A (~0.67 >= 0.58), while C (~0.43 < 0.58) is rescued!
        let rescue_cfg = base_cfg.with_non_transitive_rescue(0.58);
        let with_rescue = FuzzyDeduplicator::new(rescue_cfg, LowestId).expect("valid");
        let d_rescue = with_rescue.deduplicate(&docs).expect("dedup with rescue");
        assert!(!d_rescue[0].is_duplicate);
        assert!(d_rescue[1].is_duplicate);
        assert_eq!(d_rescue[1].duplicate_of, Some(DocId(1)));
        assert!(!d_rescue[2].is_duplicate);
        assert_eq!(d_rescue[2].cluster_id, 3);
    }

    #[test]
    fn parallel_and_serial_fuzzy_dedup_produce_identical_decisions() {
        let mut texts = Vec::with_capacity(120);
        for cluster in 0..20 {
            let base = token_doc(&format!("c{cluster}"), 0, 60);
            texts.push(base);
            for variant in 1..6 {
                let perturbed = format!(
                    "{} tail_{cluster}_{variant}",
                    token_doc(&format!("c{cluster}"), 0, 58)
                );
                texts.push(perturbed);
            }
        }

        let docs: Vec<DocRecord<'_>> = texts
            .iter()
            .enumerate()
            .map(|(i, text)| {
                DocRecord::from_text(DocId(i as u64 + 10), text)
                    .with_quality_score((i % 7) as f32 * 0.15)
            })
            .collect();

        for algorithm in [
            MinHashAlgorithm::Universal,
            MinHashAlgorithm::OnePermutation,
        ] {
            let base_cfg = FuzzyConfig::new()
                .with_minhash(
                    MinHashConfig::new()
                        .with_algorithm(algorithm)
                        .with_shingle_mode(ShingleMode::WordNgram(3)),
                )
                .with_non_transitive_rescue(0.75);

            let serial = FuzzyDeduplicator::new(
                base_cfg.clone().with_parallel_threshold(usize::MAX),
                HighestQuality,
            )
            .expect("serial fuzzy");
            let parallel =
                FuzzyDeduplicator::new(base_cfg.with_parallel_threshold(1), HighestQuality)
                    .expect("parallel fuzzy");

            let out_serial = serial.deduplicate(&docs).expect("serial run");
            let out_parallel = parallel.deduplicate(&docs).expect("parallel run");
            assert_eq!(out_serial, out_parallel);
        }
    }

    #[test]
    fn out_of_core_spill_mode_matches_in_memory_byte_for_byte() {
        let spill_root = tempfile::tempdir().expect("temp spill root");
        let mut texts = Vec::with_capacity(100);
        for cluster in 0..16 {
            for variant in 0..6 {
                texts.push(format!(
                    "{} v_{cluster}_{variant}",
                    token_doc(&format!("g{cluster}"), 0, 55)
                ));
            }
        }
        texts.push("too short".to_owned());

        let docs: Vec<DocRecord<'_>> = texts
            .iter()
            .enumerate()
            .map(|(i, text)| {
                DocRecord::from_text(DocId(500 + i as u64), text)
                    .with_quality_score((i % 9) as f32 * 0.11)
            })
            .collect();

        let spill = SpillConfig::with_memory_budget_bytes(512)
            .with_num_partitions(8)
            .with_spill_dir(spill_root.path());

        for (rescue, hot_policy) in [
            (None, HotBucketPolicy::Truncate),
            (Some(0.75), HotBucketPolicy::Truncate),
            (None, HotBucketPolicy::Skip),
        ] {
            let mut base_cfg = FuzzyConfig::new()
                .with_minhash(MinHashConfig::new().with_shingle_mode(ShingleMode::WordNgram(3)))
                .with_lsh(
                    LshConfig::default()
                        .with_max_bucket_size(Some(4))
                        .with_hot_bucket_policy(hot_policy),
                );
            if let Some(t) = rescue {
                base_cfg = base_cfg.with_non_transitive_rescue(t);
            }

            let mem = FuzzyDeduplicator::new(base_cfg.clone(), HighestQuality).expect("mem");
            let ooc = FuzzyDeduplicator::new(base_cfg.with_spill(spill.clone()), HighestQuality)
                .expect("ooc");

            let mem_out = mem.deduplicate(&docs).expect("in-memory fuzzy");
            let ooc_out = ooc.deduplicate(&docs).expect("out-of-core fuzzy");
            assert_eq!(mem_out, ooc_out);
        }
    }

    #[test]
    fn dyn_dispatch_empty_batch_and_config_validation() {
        let dedup: Box<dyn Deduplicator> = Box::new(FuzzyDeduplicator::<BuiltInPolicy>::default());
        assert_eq!(dedup.name(), "fuzzy");
        assert_eq!(dedup.tier(), Some(DedupTier::Fuzzy));
        assert!(dedup.deduplicate(&[]).expect("empty").is_empty());

        let invalid = FuzzyConfig::new()
            .with_minhash(MinHashConfig::new().with_num_hashes(10))
            .with_lsh(LshConfig::new(20, 13).expect("valid lsh"));
        assert!(FuzzyDeduplicator::new(invalid, LowestId).is_err());
    }
}
