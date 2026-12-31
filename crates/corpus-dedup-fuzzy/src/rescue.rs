//! Cluster representative election and optional Non-Transitive Rescue.
//!
//! Union-Find connected components are transitive (`A ≈ B` and `B ≈ C` merges `A` and `C`),
//! which can occasionally chain moderately similar documents into over-merged clusters.
//! Non-transitive rescue re-verifies each cluster member's estimated MinHash Jaccard
//! similarity against the elected representatives and promotes non-matching members back
//! into independent representatives.

use corpus_dedup_core::{DedupDecision, DedupTier, DocRecord, Result, WinnerPolicy};

use crate::minhash::MinHashSignature;

/// Resolves a single connected component (`members.len() >= 2`) into deterministic
/// [`DedupDecision`] entries, writing them into `decisions` at each member's dense index.
///
/// When `rescue_min_jaccard` is `None`, the single best member under `policy` becomes the
/// cluster representative and all others are tagged as [`DedupTier::Fuzzy`] duplicates.
///
/// When `rescue_min_jaccard` is `Some(threshold)`, members are ordered canonically from
/// best to worst under `policy`; each member is matched against already-accepted
/// representatives by MinHash estimated Jaccard and only flagged as duplicate if the best
/// match meets `threshold`, rescuing unrelated endpoints of transitive `A-B-C` chains.
pub fn resolve_cluster<P: WinnerPolicy>(
    members: &[u32],
    docs: &[DocRecord<'_>],
    signatures: Option<&[Option<MinHashSignature>]>,
    policy: &P,
    rescue_min_jaccard: Option<f64>,
    decisions: &mut [DedupDecision],
) -> Result<()> {
    if members.len() < 2 {
        return Ok(());
    }

    match rescue_min_jaccard {
        None => {
            let mut winner_idx = members[0];
            for &cand in &members[1..] {
                if policy.is_better(&docs[cand as usize].meta, &docs[winner_idx as usize].meta) {
                    winner_idx = cand;
                }
            }
            let winner_id = docs[winner_idx as usize].meta.id;
            let cluster_id = winner_id.as_u64();

            for &idx in members {
                let doc_id = docs[idx as usize].meta.id;
                decisions[idx as usize] = if idx == winner_idx {
                    DedupDecision::representative(doc_id, cluster_id)
                } else {
                    DedupDecision::duplicate(doc_id, DedupTier::Fuzzy, cluster_id, winner_id)
                };
            }
            Ok(())
        }
        Some(min_jaccard) => {
            let sigs = signatures.expect("signatures must be retained when rescue is enabled");

            // Canonical descending preference order ensures 100% deterministic sub-clustering.
            let mut ordered: Vec<u32> = members.to_vec();
            ordered.sort_unstable_by(|&a, &b| {
                policy.compare_deterministic(&docs[b as usize].meta, &docs[a as usize].meta)
            });

            let mut reps: Vec<u32> = Vec::with_capacity(4);
            let first = ordered[0];
            let first_id = docs[first as usize].meta.id;
            decisions[first as usize] = DedupDecision::representative(first_id, first_id.as_u64());
            reps.push(first);

            for &cand in &ordered[1..] {
                let cand_id = docs[cand as usize].meta.id;
                let Some(cand_sig) = sigs[cand as usize].as_ref() else {
                    decisions[cand as usize] = DedupDecision::unique(cand_id);
                    continue;
                };

                let mut best_match: Option<(u32, f64)> = None;
                for &rep in &reps {
                    if let Some(rep_sig) = sigs[rep as usize].as_ref() {
                        let sim = cand_sig.estimate_jaccard(rep_sig)?;
                        if sim >= min_jaccard {
                            let replace = match best_match {
                                None => true,
                                Some((_, best_sim)) => sim > best_sim,
                            };
                            if replace {
                                best_match = Some((rep, sim));
                            }
                        }
                    }
                }

                match best_match {
                    Some((rep_idx, _)) => {
                        let rep_id = docs[rep_idx as usize].meta.id;
                        decisions[cand as usize] = DedupDecision::duplicate(
                            cand_id,
                            DedupTier::Fuzzy,
                            rep_id.as_u64(),
                            rep_id,
                        );
                    }
                    None => {
                        // Rescued from transitive chain: promote to its own representative.
                        decisions[cand as usize] =
                            DedupDecision::representative(cand_id, cand_id.as_u64());
                        reps.push(cand);
                    }
                }
            }

            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use corpus_dedup_core::{DedupDecision, DocId, DocRecord, LowestId};

    use super::resolve_cluster;
    use crate::minhash::MinHashSignature;

    #[test]
    fn non_transitive_rescue_breaks_false_a_b_c_chain() {
        // Construct 3 signatures of length 10:
        // A = [0..10], B = [0..8, 100, 101] (J(A,B)=0.8), C = [0..3, 200..205, 100, 101] (J(A,C)=0.3, J(B,C)=0.5)
        let sig_a = MinHashSignature::new(vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let sig_b = MinHashSignature::new(vec![0, 1, 2, 3, 4, 5, 6, 7, 100, 101]);
        let sig_c = MinHashSignature::new(vec![0, 1, 2, 200, 201, 202, 203, 204, 100, 101]);

        let docs = [
            DocRecord::from_text(DocId(1), "doc a"),
            DocRecord::from_text(DocId(2), "doc b"),
            DocRecord::from_text(DocId(3), "doc c"),
        ];
        let sigs = [Some(sig_a), Some(sig_b), Some(sig_c)];
        let mut decisions: Vec<DedupDecision> = docs
            .iter()
            .map(|d| DedupDecision::unique(d.meta.id))
            .collect();

        resolve_cluster(
            &[0, 1, 2],
            &docs,
            Some(&sigs),
            &LowestId,
            Some(0.75),
            &mut decisions,
        )
        .expect("rescue succeeds");

        // A stays representative, B deduplicates against A (J=0.8 >= 0.75), C is rescued (J(A,C)=0.3 < 0.75).
        assert!(!decisions[0].is_duplicate);
        assert!(decisions[1].is_duplicate);
        assert_eq!(decisions[1].duplicate_of, Some(DocId(1)));
        assert!(!decisions[2].is_duplicate);
        assert_eq!(decisions[2].cluster_id, 3);
    }
}
