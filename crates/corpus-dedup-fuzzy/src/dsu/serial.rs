//! Serial flat-array Disjoint-Set Union (Union-Find) with path halving and union by rank.

use corpus_dedup_core::{DedupError, Result};

/// Compact single-threaded Union-Find (`5` bytes per element: `u32` parent + `u8` rank).
///
/// Serves as both the low-overhead small-batch path and the reference oracle for
/// testing parallel lock-free DSU equivalence.
#[derive(Debug, Clone)]
pub struct SerialDsu {
    parent: Vec<u32>,
    rank: Vec<u8>,
}

impl SerialDsu {
    /// Creates a disjoint-set forest with `len` singleton elements (`0..len`).
    ///
    /// Fails closed if `len > u32::MAX as usize`.
    pub fn new(len: usize) -> Result<Self> {
        if len > u32::MAX as usize {
            return Err(DedupError::CapacityExceeded {
                count: len,
                max: u32::MAX as usize,
            });
        }
        Ok(Self {
            parent: (0..len as u32).collect(),
            rank: vec![0; len],
        })
    }

    /// Number of elements tracked by this DSU.
    #[inline]
    pub fn len(&self) -> usize {
        self.parent.len()
    }

    /// Returns `true` if the DSU tracks zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.parent.is_empty()
    }

    /// Finds the representative root of `x` using iterative path halving.
    #[inline]
    pub fn find(&mut self, mut x: u32) -> u32 {
        loop {
            let p = self.parent[x as usize];
            if p == x {
                return x;
            }
            let gp = self.parent[p as usize];
            self.parent[x as usize] = gp;
            x = gp;
        }
    }

    /// Merges the sets containing `a` and `b`, returning `true` if they were distinct.
    #[inline]
    pub fn union(&mut self, a: u32, b: u32) -> bool {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return false;
        }
        let rank_a = self.rank[ra as usize];
        let rank_b = self.rank[rb as usize];
        if rank_a < rank_b {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb as usize] = ra;
        if rank_a == rank_b {
            self.rank[ra as usize] = rank_a.saturating_add(1);
        }
        true
    }

    /// Compresses every element directly to its root and returns `roots[i] = root(i)`.
    pub fn into_components(mut self) -> Vec<u32> {
        let n = self.parent.len();
        let mut roots = Vec::with_capacity(n);
        for i in 0..n as u32 {
            roots.push(self.find(i));
        }
        roots
    }
}

#[cfg(test)]
mod tests {
    use super::SerialDsu;

    #[test]
    fn serial_dsu_merges_chains_and_preserves_disjoint_components() {
        let mut dsu = SerialDsu::new(6).expect("valid size");
        assert!(dsu.union(0, 1));
        assert!(dsu.union(1, 2));
        assert!(!dsu.union(0, 2));
        assert!(dsu.union(3, 4));

        let roots = dsu.into_components();
        assert_eq!(roots[0], roots[1]);
        assert_eq!(roots[1], roots[2]);
        assert_eq!(roots[3], roots[4]);
        assert_ne!(roots[0], roots[3]);
        assert_ne!(roots[0], roots[5]);
        assert_ne!(roots[3], roots[5]);
    }
}
