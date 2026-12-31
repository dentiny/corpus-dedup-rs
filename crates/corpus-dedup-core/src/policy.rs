//! Deterministic winner-election policies for duplicate clusters.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::types::DocMeta;

/// Policy governing which document survives as the representative of a duplicate cluster.
///
/// # Contract
/// - [`WinnerPolicy::compare`] returns [`Ordering::Greater`] when `candidate` is strictly
///   preferred over `incumbent`, [`Ordering::Less`] when `incumbent` is preferred, and
///   [`Ordering::Equal`] when the policy considers them tied.
/// - Any [`Ordering::Equal`] tie is broken deterministically by preferring the **smaller
///   [`DocId`](crate::types::DocId)** via [`WinnerPolicy::compare_deterministic`] and
///   [`WinnerPolicy::select_winner`], guaranteeing identical results regardless of thread
///   scheduling or out-of-core partition order.
pub trait WinnerPolicy: Send + Sync {
    /// Compares `candidate` against `incumbent`.
    ///
    /// Returning [`Ordering::Greater`] means `candidate` should replace `incumbent` as winner.
    fn compare(&self, candidate: &DocMeta, incumbent: &DocMeta) -> Ordering;

    /// Total, deterministic preference ordering with lowest [`DocId`](crate::types::DocId)
    /// as the final tie-breaker.
    #[inline]
    fn compare_deterministic(&self, candidate: &DocMeta, incumbent: &DocMeta) -> Ordering {
        self.compare(candidate, incumbent)
            .then_with(|| incumbent.id.cmp(&candidate.id))
    }

    /// Returns `true` if `candidate` should replace `incumbent` under deterministic tie-breaking.
    #[inline]
    fn is_better(&self, candidate: &DocMeta, incumbent: &DocMeta) -> bool {
        self.compare_deterministic(candidate, incumbent) == Ordering::Greater
    }

    /// Selects the unique winning representative from a non-empty cluster of documents.
    ///
    /// Returns `None` if `members` is empty.
    fn select_winner<'a>(
        &self,
        members: impl IntoIterator<Item = &'a DocMeta>,
    ) -> Option<&'a DocMeta>
    where
        Self: Sized,
    {
        let mut iter = members.into_iter();
        let mut best = iter.next()?;
        for candidate in iter {
            if self.is_better(candidate, best) {
                best = candidate;
            }
        }
        Some(best)
    }

    /// Dyn-compatible helper that selects the unique winning representative from a slice.
    ///
    /// Returns `None` if `members` is empty.
    fn select_winner_slice<'a>(&self, members: &'a [DocMeta]) -> Option<&'a DocMeta> {
        let mut iter = members.iter();
        let mut best = iter.next()?;
        for candidate in iter {
            if self.is_better(candidate, best) {
                best = candidate;
            }
        }
        Some(best)
    }
}

impl<T: WinnerPolicy + ?Sized> WinnerPolicy for &T {
    #[inline]
    fn compare(&self, candidate: &DocMeta, incumbent: &DocMeta) -> Ordering {
        (**self).compare(candidate, incumbent)
    }
}

impl<T: WinnerPolicy + ?Sized> WinnerPolicy for Box<T> {
    #[inline]
    fn compare(&self, candidate: &DocMeta, incumbent: &DocMeta) -> Ordering {
        (**self).compare(candidate, incumbent)
    }
}

/// Prefers the document with the smallest [`DocId`](crate::types::DocId).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LowestId;

impl WinnerPolicy for LowestId {
    #[inline]
    fn compare(&self, candidate: &DocMeta, incumbent: &DocMeta) -> Ordering {
        incumbent.id.cmp(&candidate.id)
    }
}

/// Prefers the document with the highest `quality_score`.
///
/// A document with `Some(score)` always beats one with `None`. Finite scores are
/// compared with [`f32::total_cmp`], and ties fall back to lowest [`DocId`](crate::types::DocId).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HighestQuality;

impl WinnerPolicy for HighestQuality {
    #[inline]
    fn compare(&self, candidate: &DocMeta, incumbent: &DocMeta) -> Ordering {
        match (candidate.quality_score, incumbent.quality_score) {
            (Some(c), Some(i)) => c.total_cmp(&i),
            (Some(_), None) => Ordering::Greater,
            (None, Some(_)) => Ordering::Less,
            (None, None) => Ordering::Equal,
        }
    }
}

/// Prefers the document with the largest `byte_len`, breaking ties by lowest
/// [`DocId`](crate::types::DocId).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LongestDoc;

impl WinnerPolicy for LongestDoc {
    #[inline]
    fn compare(&self, candidate: &DocMeta, incumbent: &DocMeta) -> Ordering {
        candidate.byte_len.cmp(&incumbent.byte_len)
    }
}

/// Serializable enum selecting one of the built-in [`WinnerPolicy`] implementations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuiltInPolicy {
    /// Keep the document with the lowest [`DocId`](crate::types::DocId).
    #[default]
    LowestId,
    /// Keep the document with the highest quality score.
    HighestQuality,
    /// Keep the longest document by UTF-8 byte length.
    LongestDoc,
}

impl WinnerPolicy for BuiltInPolicy {
    #[inline]
    fn compare(&self, candidate: &DocMeta, incumbent: &DocMeta) -> Ordering {
        match self {
            Self::LowestId => LowestId.compare(candidate, incumbent),
            Self::HighestQuality => HighestQuality.compare(candidate, incumbent),
            Self::LongestDoc => LongestDoc.compare(candidate, incumbent),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BuiltInPolicy, HighestQuality, LongestDoc, LowestId, WinnerPolicy};
    use crate::types::{DocId, DocMeta};

    #[test]
    fn lowest_id_selects_smallest_doc_id() {
        let members = [
            DocMeta::new(DocId(30), 500),
            DocMeta::new(DocId(5), 10),
            DocMeta::new(DocId(12), 900),
        ];
        let winner = LowestId.select_winner(&members).expect("non-empty cluster");
        assert_eq!(winner.id, DocId(5));
    }

    #[test]
    fn highest_quality_prefers_scored_and_breaks_ties_deterministically() {
        let a = DocMeta::new(DocId(10), 100);
        let b = DocMeta::new(DocId(20), 50).with_quality_score(0.75);
        let c = DocMeta::new(DocId(3), 25).with_quality_score(0.90);
        let d = DocMeta::new(DocId(1), 200).with_quality_score(0.90);

        // Permuting input order must yield the exact same winner (DocId(1)).
        let order_1 = [a, b, c, d];
        let order_2 = [d, c, b, a];
        let order_3 = [b, d, a, c];

        assert_eq!(
            HighestQuality.select_winner(&order_1).map(|m| m.id),
            Some(DocId(1))
        );
        assert_eq!(
            HighestQuality.select_winner(&order_2).map(|m| m.id),
            Some(DocId(1))
        );
        assert_eq!(
            HighestQuality.select_winner(&order_3).map(|m| m.id),
            Some(DocId(1))
        );
    }

    #[test]
    fn longest_doc_selects_largest_byte_len_with_lowest_id_tiebreak() {
        let members = [
            DocMeta::new(DocId(9), 120),
            DocMeta::new(DocId(4), 256),
            DocMeta::new(DocId(2), 256),
        ];
        let winner = LongestDoc
            .select_winner(&members)
            .expect("non-empty cluster");
        assert_eq!(winner.id, DocId(2));
    }

    #[test]
    fn builtin_policy_and_dyn_dispatch_match_concrete_policies() {
        let members = [
            DocMeta::new(DocId(8), 40).with_quality_score(0.4),
            DocMeta::new(DocId(2), 100).with_quality_score(0.8),
        ];

        let dyn_policy: Box<dyn WinnerPolicy> = Box::new(BuiltInPolicy::HighestQuality);
        let dyn_ref: &dyn WinnerPolicy = dyn_policy.as_ref();
        assert_eq!(
            dyn_policy.select_winner(&members).map(|m| m.id),
            Some(DocId(2))
        );
        assert_eq!(
            dyn_ref.select_winner_slice(&members).map(|m| m.id),
            Some(DocId(2))
        );
        assert_eq!(
            BuiltInPolicy::LongestDoc
                .select_winner(&members)
                .map(|m| m.id),
            Some(DocId(2))
        );
        assert_eq!(
            BuiltInPolicy::LowestId
                .select_winner(&members)
                .map(|m| m.id),
            Some(DocId(2))
        );
        assert!(LowestId.select_winner(std::iter::empty()).is_none());
    }
}
