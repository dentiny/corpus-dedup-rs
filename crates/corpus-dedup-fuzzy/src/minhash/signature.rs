//! MinHash signature representation and unbiased Jaccard estimation.

use corpus_dedup_core::{DedupError, Result};
use serde::{Deserialize, Serialize};

/// Fixed-length MinHash sketch of a document's shingle set.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MinHashSignature {
    values: Vec<u64>,
}

impl MinHashSignature {
    /// Wraps raw signature values into a [`MinHashSignature`].
    #[inline]
    pub fn new(values: Vec<u64>) -> Self {
        Self { values }
    }

    /// Returns the underlying hash values as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[u64] {
        &self.values
    }

    /// Number of hash components (`K`) in this signature.
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` if the signature has length zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Estimates the Jaccard similarity between two signatures as the fraction of matching lanes.
    ///
    /// Fails closed if the signatures have different lengths or are empty.
    pub fn estimate_jaccard(&self, other: &Self) -> Result<f64> {
        if self.values.len() != other.values.len() {
            return Err(DedupError::invalid_input(format!(
                "minhash signature length mismatch: {} vs {}",
                self.values.len(),
                other.values.len()
            )));
        }
        if self.values.is_empty() {
            return Err(DedupError::invalid_input(
                "cannot estimate Jaccard similarity for empty signatures",
            ));
        }

        let matches = self
            .values
            .iter()
            .zip(other.values.iter())
            .filter(|(a, b)| a == b)
            .count();

        Ok(matches as f64 / self.values.len() as f64)
    }
}

#[cfg(test)]
mod tests {
    use more_asserts::assert_lt;

    use super::MinHashSignature;

    #[test]
    fn estimate_jaccard_computes_exact_lane_agreement_and_validates_lengths() {
        let a = MinHashSignature::new(vec![1, 2, 3, 4]);
        let b = MinHashSignature::new(vec![1, 9, 3, 8]);
        assert_lt!(
            (a.estimate_jaccard(&b).expect("same length") - 0.5).abs(),
            1e-12
        );
        assert_lt!((a.estimate_jaccard(&a).expect("self") - 1.0).abs(), 1e-12);

        let mismatch = MinHashSignature::new(vec![1, 2]);
        assert!(a.estimate_jaccard(&mismatch).is_err());

        let empty = MinHashSignature::new(Vec::new());
        assert!(empty.estimate_jaccard(&empty).is_err());
    }
}
