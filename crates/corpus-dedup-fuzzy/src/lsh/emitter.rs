//! Star-graph candidate edge emitter (`(min_id, other_id)`) with hot-bucket protection.

use rayon::prelude::*;

use super::band::BandEntry;
use super::config::{HotBucketPolicy, LshConfig};

/// Undirected candidate duplicate edge between two dense document indices (`u < v`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CandidateEdge {
    /// Smaller dense document index (star-graph hub).
    pub u: u32,
    /// Larger dense document index linked to `u`.
    pub v: u32,
}

impl CandidateEdge {
    /// Creates a canonical undirected edge with `u <= v`.
    #[inline]
    pub const fn new(a: u32, b: u32) -> Self {
        if a <= b {
            Self { u: a, v: b }
        } else {
            Self { u: b, v: a }
        }
    }
}

/// Telemetry collected during star-graph edge emission.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EmissionStats {
    /// Total distinct `(band_id, bucket_hash)` buckets inspected.
    pub buckets_visited: usize,
    /// Number of oversized buckets truncated under [`HotBucketPolicy::Truncate`].
    pub hot_buckets_capped: usize,
    /// Number of oversized buckets skipped under [`HotBucketPolicy::Skip`].
    pub hot_buckets_skipped: usize,
    /// Total candidate star edges emitted.
    pub edges_emitted: usize,
}

/// Streams star-graph candidate edges `(min_id, other_id)` from `entries` that are already
/// sorted in ascending `(band_id, bucket_hash, doc_index)` order.
///
/// For any bucket containing `k` distinct documents, emits only `k - 1` star edges rooted
/// at the minimum `doc_index` instead of `k * (k - 1) / 2` clique edges—mathematically
/// equivalent for connected components while avoiding quadratic blow-up on hotspot buckets.
pub fn emit_star_edges_from_sorted(
    entries: &[BandEntry],
    config: &LshConfig,
    mut on_edge: impl FnMut(CandidateEdge),
) -> EmissionStats {
    let mut stats = EmissionStats::default();
    let mut idx = 0_usize;

    while idx < entries.len() {
        let key = entries[idx].key();
        let start = idx;
        idx += 1;
        while idx < entries.len() && entries[idx].key() == key {
            idx += 1;
        }

        stats.buckets_visited += 1;
        let run = &entries[start..idx];
        if run.len() < 2 {
            continue;
        }

        // Count distinct doc indices in this sorted run (defensive against duplicate entries).
        let distinct_len = count_distinct_sorted(run);
        if distinct_len < 2 {
            continue;
        }

        let limit = match config.max_bucket_size {
            Some(cap) if distinct_len > cap => match config.hot_bucket_policy {
                HotBucketPolicy::Skip => {
                    stats.hot_buckets_skipped += 1;
                    continue;
                }
                HotBucketPolicy::Truncate => {
                    stats.hot_buckets_capped += 1;
                    cap
                }
            },
            _ => distinct_len,
        };

        let hub = run[0].doc_index;
        let mut prev = hub;
        let mut emitted_members = 1_usize;

        for entry in &run[1..] {
            if emitted_members >= limit {
                break;
            }
            let doc = entry.doc_index;
            if doc == prev {
                continue;
            }
            prev = doc;
            emitted_members += 1;
            on_edge(CandidateEdge::new(hub, doc));
            stats.edges_emitted += 1;
        }
    }

    stats
}

/// Sorts `entries` in-place by `(band_id, bucket_hash, doc_index)` and collects all
/// emitted star-graph edges alongside [`EmissionStats`].
pub fn emit_star_edges(
    entries: &mut [BandEntry],
    config: &LshConfig,
) -> (Vec<CandidateEdge>, EmissionStats) {
    const PAR_SORT_THRESHOLD: usize = 8_192;
    if entries.len() >= PAR_SORT_THRESHOLD {
        entries.par_sort_unstable();
    } else {
        entries.sort_unstable();
    }

    let mut edges = Vec::new();
    let stats = emit_star_edges_from_sorted(entries, config, |edge| edges.push(edge));
    (edges, stats)
}

#[inline]
fn count_distinct_sorted(run: &[BandEntry]) -> usize {
    if run.is_empty() {
        return 0;
    }
    let mut count = 1_usize;
    let mut prev = run[0].doc_index;
    for entry in &run[1..] {
        if entry.doc_index != prev {
            count += 1;
            prev = entry.doc_index;
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::{emit_star_edges, CandidateEdge};
    use crate::lsh::band::BandEntry;
    use crate::lsh::config::{HotBucketPolicy, LshConfig};

    #[test]
    fn emits_exact_k_minus_one_star_edges_rooted_at_min_id() {
        let cfg = LshConfig::default();
        // Unsorted input with a 5-doc bucket, a singleton bucket, and a same-hash different-band doc.
        let mut entries = vec![
            BandEntry::new(0, 0xAAAA, 42),
            BandEntry::new(0, 0xAAAA, 10),
            BandEntry::new(0, 0xAAAA, 7),
            BandEntry::new(0, 0xAAAA, 99),
            BandEntry::new(0, 0xAAAA, 15),
            BandEntry::new(0, 0xAAAA, 15), // duplicate defensive entry
            BandEntry::new(0, 0xBBBB, 3),  // singleton
            BandEntry::new(1, 0xAAAA, 50), // different band_id must NOT collide with band 0
        ];

        let (edges, stats) = emit_star_edges(&mut entries, &cfg);
        assert_eq!(stats.buckets_visited, 3);
        assert_eq!(stats.hot_buckets_capped, 0);
        assert_eq!(stats.hot_buckets_skipped, 0);
        assert_eq!(stats.edges_emitted, 4);

        assert_eq!(
            edges,
            vec![
                CandidateEdge::new(7, 10),
                CandidateEdge::new(7, 15),
                CandidateEdge::new(7, 42),
                CandidateEdge::new(7, 99),
            ]
        );
    }

    #[test]
    fn hot_bucket_truncate_and_skip_policies_bound_oversized_buckets() {
        let base_entries: Vec<BandEntry> = (0_u32..100)
            .rev()
            .map(|doc| BandEntry::new(2, 0xDEAD, doc))
            .collect();

        // Truncate policy keeps the 10 lowest-index docs -> 9 star edges.
        let truncate_cfg = LshConfig::default()
            .with_max_bucket_size(Some(10))
            .with_hot_bucket_policy(HotBucketPolicy::Truncate);
        let mut e1 = base_entries.clone();
        let (edges_trunc, stats_trunc) = emit_star_edges(&mut e1, &truncate_cfg);
        assert_eq!(stats_trunc.hot_buckets_capped, 1);
        assert_eq!(stats_trunc.hot_buckets_skipped, 0);
        assert_eq!(edges_trunc.len(), 9);
        assert_eq!(edges_trunc[0], CandidateEdge::new(0, 1));
        assert_eq!(edges_trunc[8], CandidateEdge::new(0, 9));

        // Skip policy emits 0 edges for the oversized bucket.
        let skip_cfg = LshConfig::default()
            .with_max_bucket_size(Some(10))
            .with_hot_bucket_policy(HotBucketPolicy::Skip);
        let mut e2 = base_entries;
        let (edges_skip, stats_skip) = emit_star_edges(&mut e2, &skip_cfg);
        assert_eq!(stats_skip.hot_buckets_capped, 0);
        assert_eq!(stats_skip.hot_buckets_skipped, 1);
        assert!(edges_skip.is_empty());
    }
}
