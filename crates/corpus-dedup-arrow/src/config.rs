//! Column mapping configuration for Arrow `RecordBatch` deduplication.

/// Names of the non-destructive tagging columns appended to output `RecordBatch`es.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputColumnNames {
    /// Non-nullable `Boolean` column (`true` if flagged duplicate).
    pub is_duplicate: String,
    /// Nullable `Utf8` column (`"exact"` / `"fuzzy"` / `"semantic"`, or `null`).
    pub tier: String,
    /// Non-nullable `UInt64` cluster identifier column.
    pub cluster_id: String,
    /// Nullable `UInt64` winning representative `DocId` column.
    pub duplicate_of: String,
    /// Nullable `Float32` D4 cluster-density sampling weight column (`(0.0, 1.0]` for surviving
    /// representatives, `0.0` for duplicates, `null` when semantic weighting is not run).
    ///
    /// Reference: [D4: Improving LLM Pretraining via Document De-Duplication and Diversification
    /// (Tirumala et al., NeurIPS 2023)](https://arxiv.org/abs/2308.12284).
    pub d4_weight: String,
}

impl Default for OutputColumnNames {
    fn default() -> Self {
        Self {
            is_duplicate: "dedup_is_duplicate".to_owned(),
            tier: "dedup_tier".to_owned(),
            cluster_id: "dedup_cluster_id".to_owned(),
            duplicate_of: "duplicate_of".to_owned(),
            d4_weight: "dedup_d4_weight".to_owned(),
        }
    }
}

/// Configuration specifying input column bindings and appended output tagging columns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrowConfig {
    /// Optional text column name (`Utf8`, `LargeUtf8`, or `Utf8View`).
    pub text_column: Option<String>,
    /// Optional dense embedding column name (`FixedSizeList(Float32)`).
    pub embedding_column: Option<String>,
    /// Optional document ID column name (`UInt64` or non-negative `Int64`); when `None`,
    /// row indices `0..num_rows` are used as [`DocId`](corpus_dedup_core::DocId).
    pub doc_id_column: Option<String>,
    /// Optional quality score column name (`Float32` or `Float64`, nullable).
    pub quality_column: Option<String>,
    /// Whether to append the nullable `Float32` D4 diversity reweighting column (default `true`).
    ///
    /// See [D4 (Tirumala et al., 2023)](https://arxiv.org/abs/2308.12284).
    pub include_d4_weight: bool,
    /// Names of appended non-destructive output tagging columns.
    pub output_columns: OutputColumnNames,
}

impl Default for ArrowConfig {
    fn default() -> Self {
        Self {
            text_column: Some("text".to_owned()),
            embedding_column: None,
            doc_id_column: None,
            quality_column: None,
            include_d4_weight: true,
            output_columns: OutputColumnNames::default(),
        }
    }
}

impl ArrowConfig {
    /// Creates a config binding a text column (defaults to `"text"` in [`Default`]).
    pub fn for_text_column(text_column: impl Into<String>) -> Self {
        Self {
            text_column: Some(text_column.into()),
            ..Self::default()
        }
    }

    /// Creates a config binding an embedding-only column (`FixedSizeList(Float32)`).
    pub fn for_embedding_column(embedding_column: impl Into<String>) -> Self {
        Self {
            text_column: None,
            embedding_column: Some(embedding_column.into()),
            ..Self::default()
        }
    }

    /// Sets or clears the text column binding.
    pub fn with_text_column(mut self, text_column: Option<impl Into<String>>) -> Self {
        self.text_column = text_column.map(Into::into);
        self
    }

    /// Sets the `FixedSizeList(Float32)` embedding column binding.
    pub fn with_embedding_column(mut self, embedding_column: impl Into<String>) -> Self {
        self.embedding_column = Some(embedding_column.into());
        self
    }

    /// Sets the document ID column binding (`UInt64` or non-negative `Int64`).
    pub fn with_doc_id_column(mut self, doc_id_column: impl Into<String>) -> Self {
        self.doc_id_column = Some(doc_id_column.into());
        self
    }

    /// Sets the quality score column binding (`Float32` or `Float64`).
    pub fn with_quality_column(mut self, quality_column: impl Into<String>) -> Self {
        self.quality_column = Some(quality_column.into());
        self
    }

    /// Controls whether the `dedup_d4_weight` column is appended.
    #[inline]
    pub const fn with_d4_weight_column(mut self, include: bool) -> Self {
        self.include_d4_weight = include;
        self
    }

    /// Overrides output column names.
    pub fn with_output_columns(mut self, output_columns: OutputColumnNames) -> Self {
        self.output_columns = output_columns;
        self
    }
}
