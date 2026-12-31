//! Policy preferring the longest document by UTF-8 byte length.

use std::cmp::Ordering;

use crate::dedup::DocMeta;

use super::winner::WinnerPolicy;

/// Prefers the document with the largest `byte_len`, breaking ties by lowest
/// [`DocId`](crate::dedup::DocId).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LongestDoc;

impl WinnerPolicy for LongestDoc {
    #[inline]
    fn compare(&self, candidate: &DocMeta, incumbent: &DocMeta) -> Ordering {
        candidate.byte_len.cmp(&incumbent.byte_len)
    }
}

#[cfg(test)]
mod tests {
    use super::LongestDoc;
    use crate::dedup::{DocId, DocMeta};
    use crate::policy::WinnerPolicy;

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
}
