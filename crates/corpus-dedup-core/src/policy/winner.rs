//! Winner-election trait governing cluster representative selection.

use std::cmp::Ordering;

use crate::dedup::DocMeta;

/// Policy governing which document survives as the representative of a duplicate cluster.
///
/// # Contract
/// - [`WinnerPolicy::compare`] returns [`Ordering::Greater`] when `candidate` is strictly
///   preferred over `incumbent`, [`Ordering::Less`] when `incumbent` is preferred, and
///   [`Ordering::Equal`] when the policy considers them tied.
/// - Any [`Ordering::Equal`] tie is broken deterministically by preferring the **smaller
///   [`DocId`](crate::dedup::DocId)** via [`WinnerPolicy::compare_deterministic`] and
///   [`WinnerPolicy::select_winner`], guaranteeing identical results regardless of thread
///   scheduling or out-of-core partition order.
pub trait WinnerPolicy: Send + Sync {
    /// Compares `candidate` against `incumbent`.
    ///
    /// Returning [`Ordering::Greater`] means `candidate` should replace `incumbent` as winner.
    fn compare(&self, candidate: &DocMeta, incumbent: &DocMeta) -> Ordering;

    /// Total, deterministic preference ordering with lowest [`DocId`](crate::dedup::DocId)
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

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use super::WinnerPolicy;
    use crate::dedup::{DocId, DocMeta};

    struct AlwaysTiePolicy;

    impl WinnerPolicy for AlwaysTiePolicy {
        fn compare(&self, _candidate: &DocMeta, _incumbent: &DocMeta) -> Ordering {
            Ordering::Equal
        }
    }

    #[test]
    fn tie_breaking_is_deterministic_and_trait_is_dyn_compatible() {
        let members = [
            DocMeta::new(DocId(40), 100),
            DocMeta::new(DocId(7), 100),
            DocMeta::new(DocId(25), 100),
        ];

        let dyn_policy: Box<dyn WinnerPolicy> = Box::new(AlwaysTiePolicy);
        let dyn_ref: &dyn WinnerPolicy = dyn_policy.as_ref();

        assert_eq!(
            dyn_policy.select_winner(&members).map(|m| m.id),
            Some(DocId(7))
        );
        assert_eq!(
            dyn_ref.select_winner_slice(&members).map(|m| m.id),
            Some(DocId(7))
        );
        assert!(AlwaysTiePolicy.select_winner(std::iter::empty()).is_none());
    }
}
