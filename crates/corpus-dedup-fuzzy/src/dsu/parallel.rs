//! Lock-free concurrent Disjoint-Set Union (`Vec<AtomicU64>`) for Rayon multi-core clustering.

use std::sync::atomic::{AtomicU64, Ordering};

use corpus_dedup_core::{DedupError, Result};
use rayon::prelude::*;

use crate::lsh::CandidateEdge;

#[inline]
const fn pack(parent: u32, rank: u32) -> u64 {
    ((rank as u64) << 32) | (parent as u64)
}

#[inline]
const fn unpack_parent(word: u64) -> u32 {
    word as u32
}

#[inline]
const fn unpack_rank(word: u64) -> u32 {
    (word >> 32) as u32
}

/// Wait-free / lock-free concurrent Union-Find backed by a flat `Vec<AtomicU64>`.
///
/// Each `AtomicU64` packs `(parent: u32, rank: u32)` so both parent pointers and ranks
/// update atomically via CAS (Anderson–Woll algorithm). Strict total ordering on
/// `(rank, node_id)` makes cycles mathematically impossible under arbitrary concurrent
/// `union` calls with zero mutexes.
#[derive(Debug)]
pub struct ParallelDsu {
    nodes: Vec<AtomicU64>,
}

impl ParallelDsu {
    /// Creates a lock-free disjoint-set forest with `len` singleton elements (`0..len`).
    ///
    /// Fails closed if `len > u32::MAX as usize`.
    pub fn new(len: usize) -> Result<Self> {
        if len > u32::MAX as usize {
            return Err(DedupError::CapacityExceeded {
                count: len,
                max: u32::MAX as usize,
            });
        }
        let mut nodes = Vec::with_capacity(len);
        for i in 0..len as u32 {
            nodes.push(AtomicU64::new(pack(i, 0)));
        }
        Ok(Self { nodes })
    }

    /// Number of elements tracked by this DSU.
    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if the DSU tracks zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Lock-free `find` with best-effort atomic path halving.
    #[inline]
    pub fn find(&self, mut x: u32) -> u32 {
        loop {
            let word = self.nodes[x as usize].load(Ordering::Acquire);
            let parent = unpack_parent(word);
            if parent == x {
                return x;
            }
            let gp = unpack_parent(self.nodes[parent as usize].load(Ordering::Acquire));
            if gp != parent {
                let _ = self.nodes[x as usize].compare_exchange_weak(
                    word,
                    pack(gp, unpack_rank(word)),
                    Ordering::Release,
                    Ordering::Relaxed,
                );
            }
            x = parent;
        }
    }

    /// Lock-free concurrent `union` of `a` and `b`.
    ///
    /// Returns `true` if this call successfully linked two distinct roots, or `false` if
    /// `a` and `b` were already connected (possibly by a concurrent thread).
    pub fn union(&self, mut a: u32, mut b: u32) -> bool {
        loop {
            a = self.find(a);
            b = self.find(b);
            if a == b {
                return false;
            }

            let word_a = self.nodes[a as usize].load(Ordering::Acquire);
            if unpack_parent(word_a) != a {
                continue;
            }
            let word_b = self.nodes[b as usize].load(Ordering::Acquire);
            if unpack_parent(word_b) != b {
                continue;
            }

            let rank_a = unpack_rank(word_a);
            let rank_b = unpack_rank(word_b);

            // Enforce strict total order `(child_rank, child) < (parent_rank, parent)`
            // so concurrent threads can never form a cycle.
            let (child, child_word, child_rank, parent, parent_word, parent_rank) =
                if (rank_a, a) < (rank_b, b) {
                    (a, word_a, rank_a, b, word_b, rank_b)
                } else {
                    (b, word_b, rank_b, a, word_a, rank_a)
                };

            let linked = pack(parent, child_rank);
            if self.nodes[child as usize]
                .compare_exchange(child_word, linked, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                continue;
            }

            if child_rank == parent_rank {
                let bumped = pack(parent, parent_rank.saturating_add(1));
                let _ = self.nodes[parent as usize].compare_exchange(
                    parent_word,
                    bumped,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                );
            }

            return true;
        }
    }

    /// Concurrently ingests a slice of [`CandidateEdge`]s across Rayon worker threads.
    pub fn union_edges_par(&self, edges: &[CandidateEdge]) {
        edges.par_iter().for_each(|edge| {
            self.union(edge.u, edge.v);
        });
    }

    /// Finalizes all paths after concurrent updates complete and returns `roots[i] = root(i)`.
    pub fn into_components(self) -> Vec<u32> {
        let mut parent: Vec<u32> = self
            .nodes
            .into_iter()
            .map(|atom| unpack_parent(atom.into_inner()))
            .collect();

        let n = parent.len();
        for i in 0..n {
            let mut cur = i as u32;
            while parent[cur as usize] != cur {
                cur = parent[cur as usize];
            }
            let root = cur;
            let mut walk = i as u32;
            while parent[walk as usize] != root {
                let next = parent[walk as usize];
                parent[walk as usize] = root;
                walk = next;
            }
        }

        parent
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::ParallelDsu;
    use crate::dsu::SerialDsu;
    use crate::lsh::CandidateEdge;

    fn canonicalize_components(roots: &[u32]) -> Vec<u32> {
        let mut min_per_root: HashMap<u32, u32> = HashMap::new();
        for (idx, &r) in roots.iter().enumerate() {
            let node = idx as u32;
            min_per_root
                .entry(r)
                .and_modify(|m| *m = (*m).min(node))
                .or_insert(node);
        }
        roots.iter().map(|r| min_per_root[r]).collect()
    }

    #[test]
    fn parallel_dsu_matches_serial_dsu_on_dense_concurrent_edge_stream() {
        const N: usize = 4_000;
        let mut edges = Vec::with_capacity(12_000);
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..12_000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let a = ((state >> 32) as usize % N) as u32;
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let b = ((state >> 32) as usize % N) as u32;
            edges.push(CandidateEdge::new(a, b));
        }

        let mut serial = SerialDsu::new(N).expect("serial dsu");
        for edge in &edges {
            serial.union(edge.u, edge.v);
        }
        let serial_canon = canonicalize_components(&serial.into_components());

        let parallel = ParallelDsu::new(N).expect("parallel dsu");
        parallel.union_edges_par(&edges);
        let parallel_canon = canonicalize_components(&parallel.into_components());

        assert_eq!(serial_canon, parallel_canon);
    }
}
