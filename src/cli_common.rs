//! Shared JSONL I/O, CLI argument types, and non-destructive tagging helpers for `corpus-dedup`.

use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

use clap::{Args, ValueEnum};
use corpus_dedup_core::{
    BuiltInPolicy, DedupDecision, DedupError, Deduplicator, DocId, DocMeta, DocRecord, Result,
    SpillConfig,
};
use serde_json::{Map, Value};

use crate::pipeline::PipelineStats;

/// CLI-selectable built-in winner election policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum CliPolicy {
    /// Keep the document with the lowest `DocId`.
    #[default]
    LowestId,
    /// Keep the document with the highest `quality_score`.
    HighestQuality,
    /// Keep the longest document by UTF-8 byte length.
    LongestDoc,
}

impl From<CliPolicy> for BuiltInPolicy {
    #[inline]
    fn from(value: CliPolicy) -> Self {
        match value {
            CliPolicy::LowestId => Self::LowestId,
            CliPolicy::HighestQuality => Self::HighestQuality,
            CliPolicy::LongestDoc => Self::LongestDoc,
        }
    }
}

/// Shared I/O and field-mapping flags accepted by every `corpus-dedup` subcommand.
#[derive(Debug, Clone, Args)]
pub struct IoArgs {
    /// Input JSONL file path (omit or pass `-` to read from stdin).
    #[arg(short, long)]
    pub input: Option<PathBuf>,

    /// Output JSONL file path (omit or pass `-` to write to stdout).
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// JSON field name containing document text.
    #[arg(long, default_value = "text")]
    pub text_field: String,

    /// Optional JSON field name containing unsigned 64-bit document IDs (defaults to line index).
    #[arg(long)]
    pub id_field: Option<String>,

    /// Optional JSON field name containing numeric document quality scores.
    #[arg(long)]
    pub quality_field: Option<String>,

    /// Optional JSON field name containing float array embeddings.
    #[arg(long)]
    pub embedding_field: Option<String>,

    /// Cluster winner election policy.
    #[arg(long, value_enum, default_value_t = CliPolicy::LowestId)]
    pub policy: CliPolicy,

    /// Emit summary statistics to stderr as compact JSON instead of human-readable text.
    #[arg(long, default_value_t = false)]
    pub stats_json: bool,
}

/// Shared optional NVMe out-of-core spilling flags.
#[derive(Debug, Clone, Args)]
pub struct SpillArgs {
    /// Directory for temporary NVMe spill shards (enables out-of-core sorting when set).
    #[arg(long)]
    pub spill_dir: Option<PathBuf>,

    /// Approximate memory budget in MiB for out-of-core sorting (enables spilling when set).
    #[arg(long)]
    pub memory_budget_mb: Option<usize>,

    /// Number of hash partitions used when spilling to disk.
    #[arg(long)]
    pub spill_partitions: Option<usize>,
}

impl SpillArgs {
    /// Builds an optional [`SpillConfig`] if any spill flag was supplied.
    pub fn to_spill_config(&self) -> Result<Option<SpillConfig>> {
        if self.spill_dir.is_none()
            && self.memory_budget_mb.is_none()
            && self.spill_partitions.is_none()
        {
            return Ok(None);
        }

        let mut cfg = match self.memory_budget_mb {
            Some(mb) => SpillConfig::with_memory_budget_mb(mb),
            None => SpillConfig::default(),
        };
        if let Some(ref dir) = self.spill_dir {
            cfg = cfg.with_spill_dir(dir);
        }
        if let Some(parts) = self.spill_partitions {
            cfg = cfg.with_num_partitions(parts);
        }
        cfg.validate()?;
        Ok(Some(cfg))
    }
}

/// Owned JSONL row parsed into original JSON fields plus extracted deduplication inputs.
#[derive(Debug, Clone)]
pub struct OwnedJsonlRow {
    /// Original JSON object preserved verbatim in non-destructive output.
    pub raw: Map<String, Value>,
    /// Extracted document metadata.
    pub meta: DocMeta,
    /// Extracted text content.
    pub text: String,
    /// Optional extracted dense embedding vector.
    pub embedding: Option<Vec<f32>>,
}

/// Reads all non-empty JSONL lines from `reader`, preserving original JSON fields and
/// extracting deduplication inputs according to `io_args`.
pub fn read_jsonl_rows(
    reader: impl BufRead,
    io_args: &IoArgs,
    default_embedding_field: Option<&str>,
) -> Result<Vec<OwnedJsonlRow>> {
    let emb_field = io_args
        .embedding_field
        .as_deref()
        .or(default_embedding_field);
    let mut rows = Vec::new();

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let value: Value = serde_json::from_str(trimmed).map_err(|err| {
            DedupError::invalid_input(format!("invalid JSON on line {}: {err}", line_idx + 1))
        })?;
        let obj = value.as_object().ok_or_else(|| {
            DedupError::invalid_input(format!("expected JSON object on line {}", line_idx + 1))
        })?;

        let doc_id = match io_args.id_field.as_deref() {
            Some(field) => {
                let raw_id = obj.get(field).ok_or_else(|| {
                    DedupError::invalid_input(format!(
                        "missing id field '{field}' on line {}",
                        line_idx + 1
                    ))
                })?;
                let id_u64 = raw_id.as_u64().ok_or_else(|| {
                    DedupError::invalid_input(format!(
                        "id field '{field}' must be an unsigned integer on line {}",
                        line_idx + 1
                    ))
                })?;
                DocId::new(id_u64)
            }
            None => DocId::new(rows.len() as u64),
        };

        let text = match obj.get(&io_args.text_field) {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Null) | None => String::new(),
            Some(_) => {
                return Err(DedupError::invalid_input(format!(
                    "text field '{}' must be a string on line {}",
                    io_args.text_field,
                    line_idx + 1
                )));
            }
        };

        let mut meta = DocMeta::new(doc_id, text.len());
        if let Some(field) = io_args.quality_field.as_deref() {
            if let Some(val) = obj.get(field) {
                if !val.is_null() {
                    let score = val.as_f64().ok_or_else(|| {
                        DedupError::invalid_input(format!(
                            "quality field '{field}' must be numeric on line {}",
                            line_idx + 1
                        ))
                    })?;
                    meta = meta.with_quality_score(score as f32);
                }
            }
        }

        let embedding = match emb_field {
            Some(field) => match obj.get(field) {
                Some(Value::Array(arr)) => {
                    let mut vec = Vec::with_capacity(arr.len());
                    for item in arr {
                        let coord = item.as_f64().ok_or_else(|| {
                            DedupError::invalid_input(format!(
                                "embedding field '{field}' contains non-numeric element on line {}",
                                line_idx + 1
                            ))
                        })?;
                        vec.push(coord as f32);
                    }
                    Some(vec)
                }
                Some(Value::Null) | None => None,
                Some(_) => {
                    return Err(DedupError::invalid_input(format!(
                        "embedding field '{field}' must be a JSON array on line {}",
                        line_idx + 1
                    )));
                }
            },
            None => None,
        };

        rows.push(OwnedJsonlRow {
            raw: obj.clone(),
            meta,
            text,
            embedding,
        });
    }

    Ok(rows)
}

/// Borrows [`DocRecord`] views over `rows` with zero payload copying.
pub fn borrow_doc_records(rows: &[OwnedJsonlRow]) -> Vec<DocRecord<'_>> {
    rows.iter()
        .map(|row| {
            let mut rec = DocRecord::with_meta(row.meta, &row.text);
            if let Some(ref emb) = row.embedding {
                rec = rec.with_embedding(emb.as_slice());
            }
            rec
        })
        .collect()
}

/// Writes non-destructive tagged JSONL rows into `writer` (1:1 aligned with `rows`).
pub fn write_tagged_jsonl(
    mut writer: impl Write,
    rows: &[OwnedJsonlRow],
    decisions: &[DedupDecision],
) -> Result<()> {
    for (row, decision) in rows.iter().zip(decisions.iter()) {
        let mut out = row.raw.clone();
        out.insert(
            "dedup_is_duplicate".to_owned(),
            Value::Bool(decision.is_duplicate),
        );
        out.insert(
            "dedup_tier".to_owned(),
            match decision.tier {
                Some(t) => Value::String(t.as_str().to_owned()),
                None => Value::Null,
            },
        );
        out.insert(
            "dedup_cluster_id".to_owned(),
            Value::Number(decision.cluster_id.into()),
        );
        out.insert(
            "duplicate_of".to_owned(),
            match decision.duplicate_of {
                Some(id) => Value::Number(id.as_u64().into()),
                None => Value::Null,
            },
        );
        out.insert(
            "dedup_d4_weight".to_owned(),
            match decision.d4_weight {
                Some(w) => serde_json::json!(w),
                None => Value::Null,
            },
        );

        serde_json::to_writer(&mut writer, &Value::Object(out)).map_err(|err| {
            DedupError::invalid_input(format!("failed to serialize tagged JSON row: {err}"))
        })?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}

/// Executes `deduplicator` end-to-end on the JSONL stream configured by `io_args`, writing
/// tagged JSONL to output and returning [`PipelineStats`] for stderr summary reporting.
pub fn run_jsonl_dedup(
    deduplicator: &dyn Deduplicator,
    io_args: &IoArgs,
    default_embedding_field: Option<&str>,
) -> Result<PipelineStats> {
    let rows = match io_args.input.as_deref() {
        Some(path) if path.as_os_str() != "-" => {
            let file = File::open(path)?;
            read_jsonl_rows(BufReader::new(file), io_args, default_embedding_field)?
        }
        _ => {
            let stdin = io::stdin();
            read_jsonl_rows(stdin.lock(), io_args, default_embedding_field)?
        }
    };

    let records = borrow_doc_records(&rows);
    let decisions = deduplicator.deduplicate(&records)?;
    let stats = PipelineStats::from_decisions(&decisions);

    match io_args.output.as_deref() {
        Some(path) if path.as_os_str() != "-" => {
            let file = File::create(path)?;
            write_tagged_jsonl(BufWriter::new(file), &rows, &decisions)?;
        }
        _ => {
            let stdout = io::stdout();
            write_tagged_jsonl(BufWriter::new(stdout.lock()), &rows, &decisions)?;
        }
    }

    report_stats(deduplicator.name(), &stats, io_args.stats_json)?;
    Ok(stats)
}

fn report_stats(stage_name: &str, stats: &PipelineStats, as_json: bool) -> Result<()> {
    let mut stderr = io::stderr().lock();
    if as_json {
        serde_json::to_writer(&mut stderr, stats).map_err(|err| {
            DedupError::invalid_input(format!("failed to serialize stats JSON: {err}"))
        })?;
        writeln!(stderr)?;
    } else {
        writeln!(
            stderr,
            "[{stage_name}] total={} kept={} duplicates={} (exact={} fuzzy={} semantic={}) dedup_ratio={:.2}%",
            stats.total_docs,
            stats.kept_docs,
            stats.total_duplicates(),
            stats.exact_duplicates,
            stats.fuzzy_duplicates,
            stats.semantic_duplicates,
            stats.dedup_ratio() * 100.0
        )?;
    }
    Ok(())
}
