//! Policy preferring the document with the highest `quality_score`.

use std::cmp::Ordering;

use crate::dedup::DocMeta;

use super::winner::WinnerPolicy;

/// Prefers the document with the highest `quality_score`.
///
/// A document with `Some(score)` always beats one with `None`. Finite scores are
/// compared with [`f32::total_cmp`], and ties fall back to lowest [`DocId`](crate::dedup::DocId).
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

#[cfg(test)]
mod tests {
    use super::HighestQuality;
    use crate::dedup::{DocId, DocMeta};
    use crate::policy::WinnerPolicy;

    #[test]
    fn highest_quality_prefers_scored_and_breaks_ties_deterministically() {
        let a = DocMeta::new(DocId(10), 100);
        let b = DocMeta::new(DocId(20), 50).with_quality_score(0.75);
        let c = DocMeta::new(DocId(3), 25).with_quality_score(0.90);
        let d = DocMeta::new(DocId(1), 200).with_quality_score(0.90);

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
}
