//! Core deduplicator trait shared across exact, fuzzy, semantic, and pipeline stages.

use crate::error::Result;

use super::decision::{DedupDecision, DedupTier};
use super::document::DocRecord;

/// Object-safe, non-destructive deduplication operator.
///
/// # Contract
/// Implementations must uphold the following invariants:
/// 1. **Row conservation & 1:1 alignment**: `output.len() == docs.len()` and
///    `output[i].doc_id == docs[i].meta.id` for every index `i`.
/// 2. **Fail-closed validation**: invalid inputs (such as duplicate [`DocId`](super::DocId)s
///    or non-finite scores/embeddings) return `Err(DedupError)` rather than silently dropping rows.
/// 3. **Determinism**: identical inputs produce identical [`DedupDecision`] outputs across
///    thread counts and in-memory vs. out-of-core execution modes.
pub trait Deduplicator: Send + Sync {
    /// Human-readable identifier for logging and metrics (e.g., `"exact"`, `"fuzzy"`, `"pipeline"`).
    fn name(&self) -> &'static str;

    /// Primary [`DedupTier`] produced by this deduplicator, or `None` for multi-tier pipelines.
    fn tier(&self) -> Option<DedupTier>;

    /// Evaluates a batch of documents and returns a 1:1 aligned [`DedupDecision`] per document.
    fn deduplicate(&self, docs: &[DocRecord<'_>]) -> Result<Vec<DedupDecision>>;
}

#[cfg(test)]
mod tests {
    use super::Deduplicator;
    use crate::dedup::{validate_doc_batch, DedupDecision, DedupTier, DocId, DocRecord};
    use crate::error::Result;

    struct PassThroughDeduplicator;

    impl Deduplicator for PassThroughDeduplicator {
        fn name(&self) -> &'static str {
            "passthrough"
        }

        fn tier(&self) -> Option<DedupTier> {
            None
        }

        fn deduplicate(&self, docs: &[DocRecord<'_>]) -> Result<Vec<DedupDecision>> {
            validate_doc_batch(docs)?;
            Ok(docs
                .iter()
                .map(|doc| DedupDecision::unique(doc.meta.id))
                .collect())
        }
    }

    #[test]
    fn deduplicator_trait_is_object_safe_and_preserves_alignment() {
        let dedup: Box<dyn Deduplicator> = Box::new(PassThroughDeduplicator);
        assert_eq!(dedup.name(), "passthrough");
        assert_eq!(dedup.tier(), None);

        let docs = [
            DocRecord::from_text(DocId(100), "alpha"),
            DocRecord::from_text(DocId(200), "beta"),
        ];
        let decisions = dedup.deduplicate(&docs).expect("valid batch");
        assert_eq!(decisions.len(), docs.len());
        assert_eq!(decisions[0].doc_id, DocId(100));
        assert_eq!(decisions[1].doc_id, DocId(200));
        assert!(!decisions[0].is_duplicate);
        assert!(!decisions[1].is_duplicate);
    }
}
