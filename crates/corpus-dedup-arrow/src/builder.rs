//! Zero-copy `RecordBatch` augmentation appending non-destructive deduplication tag columns.

use std::sync::Arc;

use arrow_array::{ArrayRef, BooleanArray, Float32Array, RecordBatch, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use corpus_dedup_core::DedupDecision;

use crate::config::ArrowConfig;
use crate::error::{ArrowDedupError, ArrowResult};

/// Validates that none of the configured output tagging column names already exist in `batch`.
pub fn validate_output_columns(batch: &RecordBatch, config: &ArrowConfig) -> ArrowResult<()> {
    let schema = batch.schema();
    let names = &config.output_columns;
    let mut candidates = vec![
        names.is_duplicate.as_str(),
        names.tier.as_str(),
        names.cluster_id.as_str(),
        names.duplicate_of.as_str(),
    ];
    if config.include_d4_weight {
        candidates.push(names.d4_weight.as_str());
    }

    for name in candidates {
        if schema.index_of(name).is_ok() {
            return Err(ArrowDedupError::DuplicateOutputColumn(name.to_owned()));
        }
    }
    Ok(())
}

/// Retains every original column in `batch` via `Arc::clone` (zero copy) and appends the
/// non-destructive deduplication tagging arrays derived from `decisions`.
pub fn append_decision_columns(
    batch: &RecordBatch,
    decisions: &[DedupDecision],
    config: &ArrowConfig,
) -> ArrowResult<RecordBatch> {
    let names = &config.output_columns;
    let extra_cols = if config.include_d4_weight { 5 } else { 4 };

    let input_schema = batch.schema();
    let mut fields: Vec<Arc<Field>> = Vec::with_capacity(input_schema.fields().len() + extra_cols);
    fields.extend(input_schema.fields().iter().cloned());

    let mut columns: Vec<ArrayRef> = Vec::with_capacity(batch.num_columns() + extra_cols);
    columns.extend(batch.columns().iter().cloned());

    let is_dup: BooleanArray = decisions.iter().map(|d| Some(d.is_duplicate)).collect();
    let tier: StringArray = decisions
        .iter()
        .map(|d| d.tier.map(|t| t.as_str()))
        .collect();
    let cluster_id: UInt64Array = decisions.iter().map(|d| d.cluster_id).collect();
    let duplicate_of: UInt64Array = decisions
        .iter()
        .map(|d| d.duplicate_of.map(|id| id.as_u64()))
        .collect();

    fields.push(Arc::new(Field::new(
        &names.is_duplicate,
        DataType::Boolean,
        false,
    )));
    columns.push(Arc::new(is_dup));

    fields.push(Arc::new(Field::new(&names.tier, DataType::Utf8, true)));
    columns.push(Arc::new(tier));

    fields.push(Arc::new(Field::new(
        &names.cluster_id,
        DataType::UInt64,
        false,
    )));
    columns.push(Arc::new(cluster_id));

    fields.push(Arc::new(Field::new(
        &names.duplicate_of,
        DataType::UInt64,
        true,
    )));
    columns.push(Arc::new(duplicate_of));

    if config.include_d4_weight {
        let d4_weight: Float32Array = decisions.iter().map(|d| d.d4_weight).collect();
        fields.push(Arc::new(Field::new(
            &names.d4_weight,
            DataType::Float32,
            true,
        )));
        columns.push(Arc::new(d4_weight));
    }

    let output_schema = Arc::new(Schema::new_with_metadata(
        fields,
        input_schema.metadata().clone(),
    ));
    Ok(RecordBatch::try_new(output_schema, columns)?)
}
