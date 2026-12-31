//! Serializable enum selecting one of the built-in [`WinnerPolicy`] implementations.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::dedup::DocMeta;

use super::highest_quality::HighestQuality;
use super::longest_doc::LongestDoc;
use super::lowest_id::LowestId;
use super::winner::WinnerPolicy;

/// Serializable enum selecting one of the built-in [`WinnerPolicy`] implementations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuiltInPolicy {
    /// Keep the document with the lowest [`DocId`](crate::dedup::DocId).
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
    use super::BuiltInPolicy;
    use crate::dedup::{DocId, DocMeta};
    use crate::policy::WinnerPolicy;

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
    }
}
