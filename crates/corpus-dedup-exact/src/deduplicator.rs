//! Tier 1 exact deduplicator implementation with Rayon parallel hashing, winner election,
//! and optional NVMe out-of-core external bucket sorting.

use std::collections::HashMap;

use corpus_dedup_core::{
    validate_doc_batch, BuiltInPolicy, DedupDecision, DedupError, DedupTier, Deduplicator,
    DocRecord, ExternalBucketSorter, FixedRecord, Result, SpillConfig, WinnerPolicy,
};
use rayon::prelude::*;

use crate::config::ExactConfig;
use crate::hasher::hash_document_128;

/// Compact 20-byte sortable record used when exact deduplication spills to NVMe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ExactRecord {
    digest: u128,
    doc_index: u32,
}

impl FixedRecord for ExactRecord {
    const BYTE_LEN: usize = 20;

    #[inline]
    fn partition_hash(&self) -> u64 {
        ((self.digest >> 64) as u64) ^ (self.digest as u64)
    }

    #[inline]
    fn encode(&self, dst: &mut [u8]) {
        dst[0..16].copy_from_slice(&self.digest.to_le_bytes());
        dst[16..20].copy_from_slice(&self.doc_index.to_le_bytes());
    }

    #[inline]
    fn decode(src: &[u8]) -> Self {
        let mut d = [0_u8; 16];
        let mut i = [0_u8; 4];
        d.copy_from_slice(&src[0..16]);
        i.copy_from_slice(&src[16..20]);
        Self {
            digest: u128::from_le_bytes(d),
            doc_index: u32::from_le_bytes(i),
        }
    }
}

/// Tier 1 exact deduplicator backed by 128-bit digests (`XXH3-128` or `BLAKE3`).
///
/// Groups documents with identical 128-bit digests into clusters and elects a single
/// surviving representative per cluster according to `P: WinnerPolicy`.
#[derive(Debug, Clone)]
pub struct ExactDeduplicator<P: WinnerPolicy = BuiltInPolicy> {
    config: ExactConfig,
    policy: P,
}

impl<P: WinnerPolicy + Default> Default for ExactDeduplicator<P> {
    fn default() -> Self {
        Self {
            config: ExactConfig::default(),
            policy: P::default(),
        }
    }
}

impl<P: WinnerPolicy> ExactDeduplicator<P> {
    /// Creates an exact deduplicator with explicit configuration and winner policy.
    #[inline]
    pub const fn new(config: ExactConfig, policy: P) -> Self {
        Self { config, policy }
    }

    /// Creates an exact deduplicator with default configuration (`XXH3-128`, `Normalized`)
    /// and the specified winner policy.
    #[inline]
    pub fn with_policy(policy: P) -> Self {
        Self {
            config: ExactConfig::default(),
            policy,
        }
    }

    /// Returns the active exact deduplication configuration.
    #[inline]
    pub const fn config(&self) -> &ExactConfig {
        &self.config
    }

    /// Returns the active winner election policy.
    #[inline]
    pub const fn policy(&self) -> &P {
        &self.policy
    }

    fn compute_digests(&self, docs: &[DocRecord<'_>]) -> Vec<u128> {
        if docs.len() >= self.config.parallel_threshold {
            docs.par_iter()
                .map(|doc| hash_document_128(doc.text, &self.config))
                .collect()
        } else {
            docs.iter()
                .map(|doc| hash_document_128(doc.text, &self.config))
                .collect()
        }
    }

    fn deduplicate_in_memory(&self, docs: &[DocRecord<'_>]) -> Vec<DedupDecision> {
        let digests = self.compute_digests(docs);

        // Pass 1: elect the unique winning index for each 128-bit digest without
        // allocating per-cluster Vecs. Because `WinnerPolicy::is_better` is a strict
        // total order (with lowest `DocId` tie-breaker), winner selection is invariant
        // to iteration order.
        let mut winners: HashMap<u128, usize> = HashMap::with_capacity(docs.len());
        for (idx, &digest) in digests.iter().enumerate() {
            winners
                .entry(digest)
                .and_modify(|incumbent_idx| {
                    if self
                        .policy
                        .is_better(&docs[idx].meta, &docs[*incumbent_idx].meta)
                    {
                        *incumbent_idx = idx;
                    }
                })
                .or_insert(idx);
        }

        // Pass 2: emit 1:1 row-aligned non-destructive tagging decisions.
        let mut decisions = Vec::with_capacity(docs.len());
        for (idx, (doc, &digest)) in docs.iter().zip(digests.iter()).enumerate() {
            let winner_idx = winners[&digest];
            let winner_id = docs[winner_idx].meta.id;
            let cluster_id = winner_id.as_u64();

            let decision = if idx == winner_idx {
                DedupDecision::representative(doc.meta.id, cluster_id)
            } else {
                DedupDecision::duplicate(doc.meta.id, DedupTier::Exact, cluster_id, winner_id)
            };
            decisions.push(decision);
        }

        decisions
    }

    fn deduplicate_out_of_core(
        &self,
        docs: &[DocRecord<'_>],
        spill_config: &SpillConfig,
    ) -> Result<Vec<DedupDecision>> {
        if docs.len() > u32::MAX as usize {
            return Err(DedupError::CapacityExceeded {
                count: docs.len(),
                max: u32::MAX as usize,
            });
        }

        let mut sorter = ExternalBucketSorter::<ExactRecord>::new(spill_config.clone())?;
        let chunk_size = sorter.max_buffer_records().max(16);

        for (chunk_idx, chunk) in docs.chunks(chunk_size).enumerate() {
            let base = chunk_idx * chunk_size;
            let digests = self.compute_digests(chunk);
            for (offset, digest) in digests.into_iter().enumerate() {
                sorter.push(ExactRecord {
                    digest,
                    doc_index: (base + offset) as u32,
                })?;
            }
        }

        let mut decisions: Vec<DedupDecision> = docs
            .iter()
            .map(|doc| DedupDecision::unique(doc.meta.id))
            .collect();

        let mut current_digest: Option<u128> = None;
        let mut group_indices: Vec<usize> = Vec::new();
        let policy = &self.policy;

        let flush_group = |indices: &mut Vec<usize>, decisions: &mut [DedupDecision]| {
            if indices.len() >= 2 {
                let mut winner_idx = indices[0];
                for &cand in &indices[1..] {
                    if policy.is_better(&docs[cand].meta, &docs[winner_idx].meta) {
                        winner_idx = cand;
                    }
                }
                let winner_id = docs[winner_idx].meta.id;
                let cluster_id = winner_id.as_u64();
                for &idx in indices.iter() {
                    let doc_id = docs[idx].meta.id;
                    decisions[idx] = if idx == winner_idx {
                        DedupDecision::representative(doc_id, cluster_id)
                    } else {
                        DedupDecision::duplicate(doc_id, DedupTier::Exact, cluster_id, winner_id)
                    };
                }
            }
            indices.clear();
        };

        sorter.finish_sorted(|rec| {
            if current_digest != Some(rec.digest) {
                flush_group(&mut group_indices, &mut decisions);
                current_digest = Some(rec.digest);
            }
            group_indices.push(rec.doc_index as usize);
            Ok(())
        })?;
        flush_group(&mut group_indices, &mut decisions);

        Ok(decisions)
    }
}

impl<P: WinnerPolicy> Deduplicator for ExactDeduplicator<P> {
    fn name(&self) -> &'static str {
        "exact"
    }

    fn tier(&self) -> Option<DedupTier> {
        Some(DedupTier::Exact)
    }

    fn deduplicate(&self, docs: &[DocRecord<'_>]) -> Result<Vec<DedupDecision>> {
        self.config.validate()?;
        validate_doc_batch(docs)?;
        if docs.is_empty() {
            return Ok(Vec::new());
        }

        match self.config.spill.as_ref() {
            Some(spill) => self.deduplicate_out_of_core(docs, spill),
            None => Ok(self.deduplicate_in_memory(docs)),
        }
    }
}

#[cfg(test)]
mod tests {
    use corpus_dedup_core::{
        BuiltInPolicy, DedupError, DedupTier, Deduplicator, DocId, DocRecord, HighestQuality,
        LongestDoc, LowestId, SpillConfig,
    };

    use super::ExactDeduplicator;
    use crate::config::{ExactConfig, HashAlgorithm, NormalizationMode};

    #[test]
    fn normalized_exact_dedup_merges_case_and_punctuation_variants() {
        let dedup = ExactDeduplicator::with_policy(LowestId);
        let docs = [
            DocRecord::from_text(DocId(10), "Hello, WORLD!!"),
            DocRecord::from_text(DocId(2), "  hello   world "),
            DocRecord::from_text(DocId(5), "Completely different text."),
        ];

        let decisions = dedup.deduplicate(&docs).expect("exact dedup succeeds");
        assert_eq!(decisions.len(), 3);
        for d in &decisions {
            assert!(d.validate().is_ok());
        }

        // DocId(2) wins the duplicate cluster under LowestId.
        assert_eq!(decisions[0].doc_id, DocId(10));
        assert!(decisions[0].is_duplicate);
        assert_eq!(decisions[0].tier, Some(DedupTier::Exact));
        assert_eq!(decisions[0].cluster_id, 2);
        assert_eq!(decisions[0].duplicate_of, Some(DocId(2)));

        assert_eq!(decisions[1].doc_id, DocId(2));
        assert!(!decisions[1].is_duplicate);
        assert_eq!(decisions[1].tier, None);
        assert_eq!(decisions[1].cluster_id, 2);
        assert_eq!(decisions[1].duplicate_of, None);

        // DocId(5) is a unique singleton.
        assert_eq!(decisions[2].doc_id, DocId(5));
        assert!(!decisions[2].is_duplicate);
        assert_eq!(decisions[2].cluster_id, 5);
        assert_eq!(decisions[2].duplicate_of, None);
    }

    #[test]
    fn highest_quality_winner_beats_lower_doc_id() {
        let dedup = ExactDeduplicator::with_policy(HighestQuality);
        let docs = [
            DocRecord::from_text(DocId(1), "Rust makes systems programming fast.")
                .with_quality_score(0.4),
            DocRecord::from_text(DocId(99), "rust makes systems programming fast")
                .with_quality_score(0.95),
            DocRecord::from_text(DocId(50), "RUST MAKES SYSTEMS PROGRAMMING FAST!")
                .with_quality_score(0.95),
        ];

        let decisions = dedup.deduplicate(&docs).expect("exact dedup succeeds");

        // DocId(50) and DocId(99) tie at 0.95; lowest DocId(50) wins deterministically.
        assert!(decisions[0].is_duplicate);
        assert_eq!(decisions[0].duplicate_of, Some(DocId(50)));
        assert_eq!(decisions[0].cluster_id, 50);

        assert!(decisions[1].is_duplicate);
        assert_eq!(decisions[1].duplicate_of, Some(DocId(50)));
        assert_eq!(decisions[1].cluster_id, 50);

        assert!(!decisions[2].is_duplicate);
        assert_eq!(decisions[2].duplicate_of, None);
        assert_eq!(decisions[2].cluster_id, 50);
    }

    #[test]
    fn longest_doc_and_raw_mode_respect_byte_length_and_exact_bytes() {
        let norm_longest = ExactDeduplicator::with_policy(LongestDoc);
        let docs = [
            DocRecord::from_text(DocId(1), "alpha beta"),
            DocRecord::from_text(DocId(2), "  Alpha,   Beta!!!  "),
        ];
        let decisions = norm_longest.deduplicate(&docs).expect("dedup succeeds");
        assert!(decisions[0].is_duplicate);
        assert_eq!(decisions[0].duplicate_of, Some(DocId(2)));
        assert!(!decisions[1].is_duplicate);

        let raw = ExactDeduplicator::new(
            ExactConfig::new()
                .with_normalization(NormalizationMode::Raw)
                .with_hash_algorithm(HashAlgorithm::Blake3),
            BuiltInPolicy::LowestId,
        );
        let raw_decisions = raw.deduplicate(&docs).expect("raw dedup succeeds");
        assert!(!raw_decisions[0].is_duplicate);
        assert!(!raw_decisions[1].is_duplicate);
    }

    #[test]
    fn parallel_and_sequential_modes_produce_identical_decisions() {
        let texts: Vec<String> = (0..256)
            .map(|i| format!("Document template number {} with repeated payload.", i % 37))
            .collect();
        let docs: Vec<DocRecord<'_>> = texts
            .iter()
            .enumerate()
            .map(|(i, text)| {
                DocRecord::from_text(DocId(i as u64 + 1), text)
                    .with_quality_score((i % 11) as f32 * 0.1)
            })
            .collect();

        let seq = ExactDeduplicator::new(
            ExactConfig::new().with_parallel_threshold(usize::MAX),
            HighestQuality,
        );
        let par = ExactDeduplicator::new(
            ExactConfig::new().with_parallel_threshold(1),
            HighestQuality,
        );

        let seq_out = seq.deduplicate(&docs).expect("seq dedup");
        let par_out = par.deduplicate(&docs).expect("par dedup");
        assert_eq!(seq_out, par_out);
    }

    #[test]
    fn out_of_core_spill_mode_matches_in_memory_byte_for_byte() {
        let spill_root = tempfile::tempdir().expect("temp spill root");
        let texts: Vec<String> = (0..300)
            .map(|i| {
                let bucket = i % 41;
                if i % 2 == 0 {
                    format!("  Repeated Web Page #{bucket}!!  ")
                } else {
                    format!("repeated web page {bucket}")
                }
            })
            .collect();
        let docs: Vec<DocRecord<'_>> = texts
            .iter()
            .enumerate()
            .map(|(i, text)| {
                DocRecord::from_text(DocId(1000 - i as u64), text)
                    .with_quality_score((i % 13) as f32 * 0.07)
            })
            .collect();

        let spill = SpillConfig::with_memory_budget_bytes(320)
            .with_num_partitions(8)
            .with_spill_dir(spill_root.path());

        for policy in [
            BuiltInPolicy::LowestId,
            BuiltInPolicy::HighestQuality,
            BuiltInPolicy::LongestDoc,
        ] {
            let mem = ExactDeduplicator::new(ExactConfig::new(), policy);
            let ooc = ExactDeduplicator::new(ExactConfig::new().with_spill(spill.clone()), policy);

            let mem_out = mem.deduplicate(&docs).expect("in-memory exact");
            let ooc_out = ooc.deduplicate(&docs).expect("out-of-core exact");
            assert_eq!(mem_out, ooc_out);
        }
    }

    #[test]
    fn handles_empty_batch_fail_closed_validation_and_dyn_dispatch() {
        let dedup: Box<dyn Deduplicator> = Box::new(ExactDeduplicator::<BuiltInPolicy>::default());
        assert_eq!(dedup.name(), "exact");
        assert_eq!(dedup.tier(), Some(DedupTier::Exact));
        assert!(dedup.deduplicate(&[]).expect("empty batch").is_empty());

        let dup_ids = [
            DocRecord::from_text(DocId(7), "a"),
            DocRecord::from_text(DocId(7), "b"),
        ];
        assert!(matches!(
            dedup.deduplicate(&dup_ids),
            Err(DedupError::DuplicateDocId(DocId(7)))
        ));

        let nan_score = [DocRecord::from_text(DocId(1), "a").with_quality_score(f32::NAN)];
        assert!(matches!(
            dedup.deduplicate(&nan_score),
            Err(DedupError::InvalidInput { .. })
        ));
    }
}
