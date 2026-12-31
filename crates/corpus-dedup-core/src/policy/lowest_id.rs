//! Policy preferring the document with the lowest [`DocId`](crate::dedup::DocId).

use std::cmp::Ordering;

use crate::dedup::DocMeta;

use super::winner::WinnerPolicy;

/// Prefers the document with the smallest [`DocId`](crate::dedup::DocId).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LowestId;

impl WinnerPolicy for LowestId {
    #[inline]
    fn compare(&self, candidate: &DocMeta, incumbent: &DocMeta) -> Ordering {
        incumbent.id.cmp(&candidate.id)
    }
}

#[cfg(test)]
mod tests {
    use super::LowestId;
    use crate::dedup::{DocId, DocMeta};
    use crate::policy::WinnerPolicy;

    #[test]
    fn lowest_id_selects_smallest_doc_id() {
        let members = [
            DocMeta::new(DocId(30), 500),
            DocMeta::new(DocId(5), 10),
            DocMeta::new(DocId(12), 900),
        ];
        let winner = LowestId.select_winner(&members).expect("non-empty cluster");
        assert_eq!(winner.id, DocId(5));
        assert!(LowestId.select_winner(std::iter::empty()).is_none());
    }
}
