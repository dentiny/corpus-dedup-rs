//! Object-safe Arrow `RecordBatch` deduplication trait and generic adapter.

use arrow_array::RecordBatch;
use corpus_dedup_core::Deduplicator;

use crate::builder::{append_decision_columns, validate_output_columns};
use crate::columns::extract_doc_records;
use crate::config::ArrowConfig;
use crate::error::ArrowResult;

/// Object-safe Apache Arrow `RecordBatch` deduplication operator.
///
/// Implementations preserve all input columns via zero-copy `Arc::clone` and append
/// non-destructive row-aligned tagging columns (`dedup_is_duplicate`, `dedup_tier`,
/// `dedup_cluster_id`, `duplicate_of`, and optional `dedup_d4_weight`).
pub trait RecordBatchDeduplicator: Send + Sync {
    /// Evaluates `batch` and returns a new `RecordBatch` with tagging columns appended.
    fn deduplicate_batch(&self, batch: &RecordBatch) -> ArrowResult<RecordBatch>;
}

/// Adapts any [`Deduplicator`] (`ExactDeduplicator`, `FuzzyDeduplicator`,
/// `SemanticDeduplicator`, `DedupPipeline`, or `Box<dyn Deduplicator>`) to operate
/// zero-copy on Apache Arrow `RecordBatch`es.
#[derive(Debug, Clone)]
pub struct ArrowDeduplicator<D: Deduplicator> {
    inner: D,
    config: ArrowConfig,
}

impl<D: Deduplicator> ArrowDeduplicator<D> {
    /// Wraps `inner` with the column bindings specified in `config`.
    #[inline]
    pub const fn new(inner: D, config: ArrowConfig) -> Self {
        Self { inner, config }
    }

    /// Returns a reference to the wrapped [`Deduplicator`].
    #[inline]
    pub const fn inner(&self) -> &D {
        &self.inner
    }

    /// Returns the active [`ArrowConfig`].
    #[inline]
    pub const fn config(&self) -> &ArrowConfig {
        &self.config
    }
}

impl<D: Deduplicator> RecordBatchDeduplicator for ArrowDeduplicator<D> {
    fn deduplicate_batch(&self, batch: &RecordBatch) -> ArrowResult<RecordBatch> {
        validate_output_columns(batch, &self.config)?;
        let records = extract_doc_records(batch, &self.config)?;
        let decisions = self.inner.deduplicate(&records)?;
        append_decision_columns(batch, &decisions, &self.config)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{
        Array, BooleanArray, FixedSizeListArray, Float32Array, LargeStringArray, RecordBatch,
        StringArray, StringViewArray, UInt64Array,
    };
    use arrow_schema::{DataType, Field, Schema};
    use corpus_dedup_core::{HighestQuality, LowestId};
    use corpus_dedup_exact::ExactDeduplicator;
    use corpus_dedup_fuzzy::{FuzzyConfig, LshConfig, MinHashConfig, ShingleMode};
    use corpus_dedup_rs::{DedupPipeline, PipelineConfig};
    use corpus_dedup_semantic::SemanticConfig;

    use super::{ArrowDeduplicator, RecordBatchDeduplicator};
    use crate::config::ArrowConfig;
    use crate::error::ArrowDedupError;

    fn make_fsl_f32(rows: &[Option<[f32; 4]>]) -> FixedSizeListArray {
        let mut flat = Vec::with_capacity(rows.len() * 4);
        let mut nulls = Vec::with_capacity(rows.len());
        for row in rows {
            match row {
                Some(vals) => {
                    flat.extend_from_slice(vals);
                    nulls.push(true);
                }
                None => {
                    flat.extend_from_slice(&[0.0; 4]);
                    nulls.push(false);
                }
            }
        }
        let values = Arc::new(Float32Array::from(flat));
        let field = Arc::new(Field::new("item", DataType::Float32, false));
        FixedSizeListArray::try_new(field, 4, values, Some(nulls.into()))
            .expect("valid fixed size list")
    }

    #[test]
    fn supports_utf8_large_utf8_and_utf8_view_zero_copy_with_arc_cloned_input_columns() {
        let exact = ExactDeduplicator::with_policy(LowestId);
        let cfg = ArrowConfig::for_text_column("body").with_d4_weight_column(false);
        let op: Box<dyn RecordBatchDeduplicator> = Box::new(ArrowDeduplicator::new(exact, cfg));

        let texts = [
            Some("Hello, World!"),
            Some("hello world"),
            None,
            Some("Unique"),
        ];

        let batches = [
            RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new("body", DataType::Utf8, true)])),
                vec![Arc::new(StringArray::from(texts.to_vec()))],
            )
            .expect("utf8 batch"),
            RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    "body",
                    DataType::LargeUtf8,
                    true,
                )])),
                vec![Arc::new(LargeStringArray::from(texts.to_vec()))],
            )
            .expect("large utf8 batch"),
            RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    "body",
                    DataType::Utf8View,
                    true,
                )])),
                vec![Arc::new(StringViewArray::from(texts.to_vec()))],
            )
            .expect("utf8 view batch"),
        ];

        for batch in batches {
            let out = op.deduplicate_batch(&batch).expect("dedup batch");
            // Original column buffer pointer preserved via Arc::clone (zero copy).
            assert!(Arc::ptr_eq(batch.column(0), out.column(0)));
            assert_eq!(out.num_rows(), 4);
            assert_eq!(out.num_columns(), 5);

            let is_dup = out
                .column_by_name("dedup_is_duplicate")
                .expect("is_dup")
                .as_any()
                .downcast_ref::<BooleanArray>()
                .expect("bool");
            let tier = out
                .column_by_name("dedup_tier")
                .expect("tier")
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("utf8");
            let dup_of = out
                .column_by_name("duplicate_of")
                .expect("dup_of")
                .as_any()
                .downcast_ref::<UInt64Array>()
                .expect("u64");

            assert!(!is_dup.value(0));
            assert!(is_dup.value(1));
            assert_eq!(tier.value(1), "exact");
            assert_eq!(dup_of.value(1), 0);
            assert!(!is_dup.value(2));
            assert!(!is_dup.value(3));
        }
    }

    #[test]
    fn three_tier_pipeline_on_sliced_batch_with_fixed_size_list_embeddings_and_quality() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc_id", DataType::UInt64, false),
            Field::new("text", DataType::Utf8View, true),
            Field::new("quality", DataType::Float32, true),
            Field::new(
                "embedding",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), 4),
                true,
            ),
        ]));

        // Row 0 is a dummy row sliced off via `.slice(1, 5)` to verify non-zero offset handling!
        let doc_ids = UInt64Array::from(vec![999, 10, 20, 30, 40, 50]);
        let texts = StringViewArray::from(vec![
            Some("sliced away row"),
            Some(
                "Apache Arrow columnar memory format enables efficient analytic operations on \
                 modern CPUs and GPUs across distributed data processing engines and storage.",
            ),
            Some(
                "  APACHE ARROW columnar memory format enables efficient analytic operations on \
                 modern CPUs and GPUs across distributed data processing engines and storage!! ",
            ),
            Some(
                "Apache Arrow columnar memory format enables efficient analytic operations on \
                 modern CPUs and GPUs across distributed data processing engines and queries.",
            ),
            Some("Columnar in memory buffers let engines share analytic tables zero copy."),
            Some("Baking sourdough bread requires flour water salt starter and a hot Dutch oven."),
        ]);
        let quality = Float32Array::from(vec![
            Some(0.0),
            Some(0.7),
            Some(0.4),
            Some(0.95),
            Some(0.6),
            Some(0.8),
        ]);
        let embeddings = make_fsl_f32(&[
            Some([0.0, 1.0, 0.0, 0.0]),
            Some([1.0, 0.01, 0.0, 0.0]),
            Some([1.0, 0.01, 0.0, 0.0]),
            Some([1.0, 0.02, 0.0, 0.0]),
            Some([1.0, 0.03, 0.0, 0.0]),
            Some([0.0, 0.0, 1.0, 0.0]),
        ]);

        let full_batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(doc_ids),
                Arc::new(texts),
                Arc::new(quality),
                Arc::new(embeddings),
            ],
        )
        .expect("full batch");
        let sliced = full_batch.slice(1, 5);

        let pipe_cfg = PipelineConfig::full()
            .with_fuzzy(Some(
                FuzzyConfig::new()
                    .with_minhash(MinHashConfig::new().with_shingle_mode(ShingleMode::WordNgram(3)))
                    .with_lsh(LshConfig::new(26, 10).expect("lsh")),
            ))
            .with_semantic(Some(
                SemanticConfig::new()
                    .with_num_clusters(2)
                    .with_cosine_threshold(0.92),
            ));
        let pipeline = DedupPipeline::new(pipe_cfg, HighestQuality).expect("valid pipeline");
        let arrow_cfg = ArrowConfig::for_text_column("text")
            .with_doc_id_column("doc_id")
            .with_quality_column("quality")
            .with_embedding_column("embedding");
        let op = ArrowDeduplicator::new(pipeline, arrow_cfg);

        let out = op.deduplicate_batch(&sliced).expect("sliced dedup");
        assert_eq!(out.num_rows(), 5);
        assert_eq!(out.num_columns(), 9);

        let is_dup = out
            .column_by_name("dedup_is_duplicate")
            .expect("is_dup")
            .as_any()
            .downcast_ref::<BooleanArray>()
            .expect("bool");
        let tier = out
            .column_by_name("dedup_tier")
            .expect("tier")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("tier");
        let cluster = out
            .column_by_name("dedup_cluster_id")
            .expect("cluster")
            .as_any()
            .downcast_ref::<UInt64Array>()
            .expect("u64");
        let d4 = out
            .column_by_name("dedup_d4_weight")
            .expect("d4")
            .as_any()
            .downcast_ref::<Float32Array>()
            .expect("f32");

        // Doc 30 (row 2) wins cluster 30; doc 10 = Fuzzy, doc 20 = Exact, doc 40 = Semantic.
        assert!(is_dup.value(0));
        assert_eq!(tier.value(0), "fuzzy");
        assert_eq!(cluster.value(0), 30);

        assert!(is_dup.value(1));
        assert_eq!(tier.value(1), "exact");
        assert_eq!(cluster.value(1), 30);

        assert!(!is_dup.value(2));
        assert!(tier.is_null(2));
        assert_eq!(cluster.value(2), 30);
        more_asserts::assert_gt!(d4.value(2), 0.0);

        assert!(is_dup.value(3));
        assert_eq!(tier.value(3), "semantic");
        assert_eq!(cluster.value(3), 30);
        assert_eq!(d4.value(3), 0.0);

        assert!(!is_dup.value(4));
        assert_eq!(cluster.value(4), 50);
        more_asserts::assert_lt!((d4.value(4) - 1.0).abs(), 1e-6);
    }

    #[test]
    fn rejects_missing_column_wrong_type_and_duplicate_output_column() {
        let exact = ExactDeduplicator::with_policy(LowestId);
        let op = ArrowDeduplicator::new(exact, ArrowConfig::for_text_column("text"));

        // Wrong type (UInt64 instead of Utf8).
        let bad_type = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "text",
                DataType::UInt64,
                false,
            )])),
            vec![Arc::new(UInt64Array::from(vec![1_u64]))],
        )
        .expect("bad type batch");
        assert!(matches!(
            op.deduplicate_batch(&bad_type),
            Err(ArrowDedupError::UnsupportedColumnType { .. })
        ));

        // Duplicate output column already present.
        let dup_col = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("text", DataType::Utf8, false),
                Field::new("dedup_is_duplicate", DataType::Boolean, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["a"])),
                Arc::new(BooleanArray::from(vec![false])),
            ],
        )
        .expect("dup col batch");
        assert!(matches!(
            op.deduplicate_batch(&dup_col),
            Err(ArrowDedupError::DuplicateOutputColumn(_))
        ));

        // Missing column.
        let missing = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "other",
                DataType::Utf8,
                false,
            )])),
            vec![Arc::new(StringArray::from(vec!["a"]))],
        )
        .expect("missing col batch");
        assert!(matches!(
            op.deduplicate_batch(&missing),
            Err(ArrowDedupError::MissingColumn(_))
        ));
    }
}
