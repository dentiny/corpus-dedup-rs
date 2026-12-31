//! Zero-copy Arrow column extractors supporting `Utf8`, `LargeUtf8`, `Utf8View`,
//! `FixedSizeList(Float32)`, `UInt64`/`Int64` IDs, and `Float32`/`Float64` quality scores.

use arrow_array::{
    Array, FixedSizeListArray, Float32Array, Float64Array, Int64Array, LargeStringArray,
    RecordBatch, StringArray, StringViewArray, UInt64Array,
};
use arrow_schema::DataType;
use corpus_dedup_core::{DocId, DocMeta, DocRecord};

use crate::config::ArrowConfig;
use crate::error::{ArrowDedupError, ArrowResult};

/// Zero-copy borrowed view over an Arrow string column (`Utf8`, `LargeUtf8`, or `Utf8View`).
pub enum TextColumn<'a> {
    /// Standard 32-bit offset `Utf8` array.
    Utf8(&'a StringArray),
    /// 64-bit offset `LargeUtf8` array.
    LargeUtf8(&'a LargeStringArray),
    /// German-style `Utf8View` array.
    Utf8View(&'a StringViewArray),
}

impl<'a> TextColumn<'a> {
    /// Extracts a zero-copy [`TextColumn`] by name from `batch`.
    pub fn extract(batch: &'a RecordBatch, name: &str) -> ArrowResult<Self> {
        let col = batch
            .column_by_name(name)
            .ok_or_else(|| ArrowDedupError::MissingColumn(name.to_owned()))?;
        match col.data_type() {
            DataType::Utf8 => Ok(Self::Utf8(
                col.as_any()
                    .downcast_ref::<StringArray>()
                    .expect("Utf8 downcast matches DataType"),
            )),
            DataType::LargeUtf8 => Ok(Self::LargeUtf8(
                col.as_any()
                    .downcast_ref::<LargeStringArray>()
                    .expect("LargeUtf8 downcast matches DataType"),
            )),
            DataType::Utf8View => Ok(Self::Utf8View(
                col.as_any()
                    .downcast_ref::<StringViewArray>()
                    .expect("Utf8View downcast matches DataType"),
            )),
            other => Err(ArrowDedupError::UnsupportedColumnType {
                column: name.to_owned(),
                expected: "Utf8, LargeUtf8, or Utf8View",
                actual: format!("{other:?}"),
            }),
        }
    }

    /// Borrows the UTF-8 string at `row` with zero allocation (`""` if the cell is null).
    #[inline]
    pub fn value_or_empty(&self, row: usize) -> &'a str {
        match self {
            Self::Utf8(arr) => {
                if arr.is_null(row) {
                    ""
                } else {
                    arr.value(row)
                }
            }
            Self::LargeUtf8(arr) => {
                if arr.is_null(row) {
                    ""
                } else {
                    arr.value(row)
                }
            }
            Self::Utf8View(arr) => {
                if arr.is_null(row) {
                    ""
                } else {
                    arr.value(row)
                }
            }
        }
    }
}

/// Zero-copy borrowed view over a `FixedSizeList(Float32)` embedding column.
pub struct EmbeddingColumn<'a> {
    name: &'a str,
    list: &'a FixedSizeListArray,
    values: &'a Float32Array,
    dim: usize,
}

impl<'a> EmbeddingColumn<'a> {
    /// Extracts a zero-copy [`EmbeddingColumn`] by name from `batch`.
    pub fn extract(batch: &'a RecordBatch, name: &'a str) -> ArrowResult<Self> {
        let col = batch
            .column_by_name(name)
            .ok_or_else(|| ArrowDedupError::MissingColumn(name.to_owned()))?;
        let DataType::FixedSizeList(field, width) = col.data_type() else {
            return Err(ArrowDedupError::UnsupportedColumnType {
                column: name.to_owned(),
                expected: "FixedSizeList(Float32)",
                actual: format!("{:?}", col.data_type()),
            });
        };
        if field.data_type() != &DataType::Float32 || *width <= 0 {
            return Err(ArrowDedupError::UnsupportedColumnType {
                column: name.to_owned(),
                expected: "FixedSizeList(Float32) with positive width",
                actual: format!("{:?}", col.data_type()),
            });
        }
        let list = col
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .expect("FixedSizeList downcast matches DataType");
        let values = list
            .values()
            .as_any()
            .downcast_ref::<Float32Array>()
            .expect("Float32 child downcast matches DataType");

        Ok(Self {
            name,
            list,
            values,
            dim: *width as usize,
        })
    }

    /// Borrows the `&[f32]` embedding slice for `row` with zero copying (`Ok(None)` if the list
    /// row is null; fails closed if a non-null list row contains any null `f32` element).
    pub fn slice_at(&self, row: usize) -> ArrowResult<Option<&'a [f32]>> {
        if self.list.is_null(row) {
            return Ok(None);
        }
        let start = self.list.value_offset(row) as usize;
        let end = start + self.dim;
        if self.values.null_count() > 0 {
            for pos in start..end {
                if self.values.is_null(pos) {
                    return Err(ArrowDedupError::InvalidColumnValue {
                        column: self.name.to_owned(),
                        row,
                        message: "embedding list contains null Float32 coordinate".to_owned(),
                    });
                }
            }
        }
        Ok(Some(&self.values.values().as_ref()[start..end]))
    }
}

/// Borrowed view over an optional document ID column (`UInt64` or non-negative `Int64`).
pub enum DocIdColumn<'a> {
    /// Unsigned 64-bit identifiers.
    UInt64 {
        /// Column name for error diagnostics.
        name: &'a str,
        /// Underlying Arrow array.
        array: &'a UInt64Array,
    },
    /// Signed 64-bit identifiers (must be non-negative).
    Int64 {
        /// Column name for error diagnostics.
        name: &'a str,
        /// Underlying Arrow array.
        array: &'a Int64Array,
    },
}

impl<'a> DocIdColumn<'a> {
    /// Extracts a [`DocIdColumn`] by name from `batch`.
    pub fn extract(batch: &'a RecordBatch, name: &'a str) -> ArrowResult<Self> {
        let col = batch
            .column_by_name(name)
            .ok_or_else(|| ArrowDedupError::MissingColumn(name.to_owned()))?;
        match col.data_type() {
            DataType::UInt64 => Ok(Self::UInt64 {
                name,
                array: col
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .expect("UInt64 downcast matches DataType"),
            }),
            DataType::Int64 => Ok(Self::Int64 {
                name,
                array: col
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("Int64 downcast matches DataType"),
            }),
            other => Err(ArrowDedupError::UnsupportedColumnType {
                column: name.to_owned(),
                expected: "UInt64 or Int64",
                actual: format!("{other:?}"),
            }),
        }
    }

    /// Reads the [`DocId`] at `row` (fails closed on null or negative `Int64`).
    pub fn id_at(&self, row: usize) -> ArrowResult<DocId> {
        match self {
            Self::UInt64 { name, array } => {
                if array.is_null(row) {
                    return Err(ArrowDedupError::InvalidColumnValue {
                        column: (*name).to_owned(),
                        row,
                        message: "doc_id must not be null".to_owned(),
                    });
                }
                Ok(DocId::new(array.value(row)))
            }
            Self::Int64 { name, array } => {
                if array.is_null(row) {
                    return Err(ArrowDedupError::InvalidColumnValue {
                        column: (*name).to_owned(),
                        row,
                        message: "doc_id must not be null".to_owned(),
                    });
                }
                let raw = array.value(row);
                if raw < 0 {
                    return Err(ArrowDedupError::InvalidColumnValue {
                        column: (*name).to_owned(),
                        row,
                        message: format!("Int64 doc_id must be non-negative, got {raw}"),
                    });
                }
                Ok(DocId::new(raw as u64))
            }
        }
    }
}

/// Borrowed view over an optional scalar quality score column (`Float32` or `Float64`).
pub enum QualityColumn<'a> {
    /// 32-bit float quality scores.
    Float32(&'a Float32Array),
    /// 64-bit float quality scores narrowed to `f32`.
    Float64(&'a Float64Array),
}

impl<'a> QualityColumn<'a> {
    /// Extracts a [`QualityColumn`] by name from `batch`.
    pub fn extract(batch: &'a RecordBatch, name: &str) -> ArrowResult<Self> {
        let col = batch
            .column_by_name(name)
            .ok_or_else(|| ArrowDedupError::MissingColumn(name.to_owned()))?;
        match col.data_type() {
            DataType::Float32 => Ok(Self::Float32(
                col.as_any()
                    .downcast_ref::<Float32Array>()
                    .expect("Float32 downcast matches DataType"),
            )),
            DataType::Float64 => Ok(Self::Float64(
                col.as_any()
                    .downcast_ref::<Float64Array>()
                    .expect("Float64 downcast matches DataType"),
            )),
            other => Err(ArrowDedupError::UnsupportedColumnType {
                column: name.to_owned(),
                expected: "Float32 or Float64",
                actual: format!("{other:?}"),
            }),
        }
    }

    /// Reads the optional quality score at `row` (`None` if null).
    #[inline]
    pub fn score_at(&self, row: usize) -> Option<f32> {
        match self {
            Self::Float32(arr) => (!arr.is_null(row)).then(|| arr.value(row)),
            Self::Float64(arr) => (!arr.is_null(row)).then(|| arr.value(row) as f32),
        }
    }
}

/// Builds a `Vec<DocRecord<'a>>` borrowing text and embedding slices directly from `batch`
/// with zero payload copying.
pub fn extract_doc_records<'a>(
    batch: &'a RecordBatch,
    config: &'a ArrowConfig,
) -> ArrowResult<Vec<DocRecord<'a>>> {
    let text_col = config
        .text_column
        .as_deref()
        .map(|name| TextColumn::extract(batch, name))
        .transpose()?;
    let emb_col = config
        .embedding_column
        .as_deref()
        .map(|name| EmbeddingColumn::extract(batch, name))
        .transpose()?;
    let id_col = config
        .doc_id_column
        .as_deref()
        .map(|name| DocIdColumn::extract(batch, name))
        .transpose()?;
    let quality_col = config
        .quality_column
        .as_deref()
        .map(|name| QualityColumn::extract(batch, name))
        .transpose()?;

    let num_rows = batch.num_rows();
    let mut records = Vec::with_capacity(num_rows);

    for row in 0..num_rows {
        let id = match &id_col {
            Some(col) => col.id_at(row)?,
            None => DocId::new(row as u64),
        };
        let text = text_col.as_ref().map_or("", |col| col.value_or_empty(row));
        let mut meta = DocMeta::new(id, text.len());
        if let Some(score) = quality_col.as_ref().and_then(|col| col.score_at(row)) {
            meta = meta.with_quality_score(score);
        }
        let mut record = DocRecord::with_meta(meta, text);
        if let Some(ref col) = emb_col {
            if let Some(slice) = col.slice_at(row)? {
                record = record.with_embedding(slice);
            }
        }
        records.push(record);
    }

    Ok(records)
}
