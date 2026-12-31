//! `corpus-dedup` CLI binary supporting `exact`, `fuzzy`, `semantic`, and multi-tier `run`.

use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use corpus_dedup_rs::cli_common::{run_jsonl_dedup, IoArgs, SpillArgs};
use corpus_dedup_rs::{
    BuiltInPolicy, DedupPipeline, ExactConfig, ExactDeduplicator, FuzzyConfig, FuzzyDeduplicator,
    HashAlgorithm, HotBucketPolicy, LshConfig, MinHashAlgorithm, MinHashConfig, NormalizationMode,
    PipelineConfig, Result, SemanticConfig, SemanticDeduplicator, ShingleMode,
};

#[derive(Debug, Parser)]
#[command(
    name = "corpus-dedup",
    version,
    about = "High-performance CPU MinHash and multi-tier deduplication CLI (non-destructive JSONL tagging)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Tier 1 exact 128-bit deduplication (XXH3-128 / BLAKE3).
    Exact {
        #[command(flatten)]
        io: IoArgs,
        #[command(flatten)]
        spill: SpillArgs,
        /// 128-bit hash algorithm.
        #[arg(long, value_enum, default_value_t = CliHashAlgo::Xxh3_128)]
        hash: CliHashAlgo,
        /// Text normalization mode prior to hashing.
        #[arg(long, value_enum, default_value_t = CliNormMode::Normalized)]
        norm: CliNormMode,
    },

    /// Tier 2 fuzzy near-duplicate detection (MinHash / OPH + LSH + parallel DSU).
    Fuzzy {
        #[command(flatten)]
        io: IoArgs,
        #[command(flatten)]
        spill: SpillArgs,
        /// Target Jaccard threshold in (0, 1); auto-solves optimal (bands, rows).
        #[arg(long)]
        threshold: Option<f64>,
        /// Number of LSH bands (used when --threshold is omitted).
        #[arg(long, default_value_t = 20)]
        bands: usize,
        /// Rows per LSH band (used when --threshold is omitted).
        #[arg(long, default_value_t = 13)]
        rows: usize,
        /// Total MinHash signature length K (used with --threshold or explicit banding).
        #[arg(long, default_value_t = 260)]
        num_hashes: usize,
        /// Shingle n-gram width.
        #[arg(long, default_value_t = 5)]
        shingle_size: usize,
        /// Use character n-grams instead of word n-grams.
        #[arg(long, default_value_t = false)]
        char_shingles: bool,
        /// Use O(L + K) One-Permutation Hashing (OPH) instead of standard Universal MinHash.
        #[arg(long, default_value_t = false)]
        oph: bool,
        /// Optional minimum estimated Jaccard for Non-Transitive Rescue.
        #[arg(long)]
        rescue_threshold: Option<f64>,
        /// Maximum documents allowed per LSH bucket (0 disables capping).
        #[arg(long, default_value_t = 10_000)]
        max_bucket_size: usize,
        /// Skip oversized hotspot buckets instead of truncating them.
        #[arg(long, default_value_t = false)]
        skip_hot_buckets: bool,
    },

    /// Tier 3 semantic embedding deduplication (spherical K-Means + cosine + D4 weights).
    Semantic {
        #[command(flatten)]
        io: IoArgs,
        /// Cosine similarity duplicate threshold in [-1.0, 1.0].
        #[arg(long, default_value_t = 0.92)]
        cosine_threshold: f32,
        /// Number of spherical K-Means macro-clusters.
        #[arg(long, default_value_t = 64)]
        clusters: usize,
        /// Maximum K-Means iterations.
        #[arg(long, default_value_t = 20)]
        max_iters: usize,
        /// Optional Mini-Batch K-Means batch size.
        #[arg(long)]
        mini_batch_size: Option<usize>,
        /// D4 inverse-density exponent alpha >= 0.0 (`weight = cluster_size^(-alpha)`).
        #[arg(long, default_value_t = 0.5)]
        d4_alpha: f32,
    },

    /// Multi-tier funnel pipeline (Exact -> Fuzzy -> Semantic).
    Run {
        #[command(flatten)]
        io: IoArgs,
        #[command(flatten)]
        spill: SpillArgs,
        /// Pipeline tier preset.
        #[arg(long, value_enum, default_value_t = CliPreset::ExactFuzzy)]
        preset: CliPreset,
        /// Optional Fuzzy Jaccard threshold in (0, 1) (auto-solves LSH bands/rows).
        #[arg(long)]
        threshold: Option<f64>,
        /// Fuzzy shingle n-gram width.
        #[arg(long, default_value_t = 5)]
        shingle_size: usize,
        /// Use O(L + K) OPH in the Fuzzy tier.
        #[arg(long, default_value_t = false)]
        oph: bool,
        /// Optional Non-Transitive Rescue threshold in the Fuzzy tier.
        #[arg(long)]
        rescue_threshold: Option<f64>,
        /// Semantic cosine similarity threshold.
        #[arg(long, default_value_t = 0.92)]
        cosine_threshold: f32,
        /// Number of K-Means macro-clusters in the Semantic tier.
        #[arg(long, default_value_t = 64)]
        clusters: usize,
        /// D4 inverse-density exponent in the Semantic tier.
        #[arg(long, default_value_t = 0.5)]
        d4_alpha: f32,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliHashAlgo {
    Xxh3_128,
    Blake3,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliNormMode {
    Normalized,
    CompactAlnum,
    Raw,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliPreset {
    Full,
    ExactFuzzy,
    ExactSemantic,
    ExactOnly,
    SemanticOnly,
}

fn dispatch(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Exact {
            io,
            spill,
            hash,
            norm,
        } => {
            let mut cfg = ExactConfig::new()
                .with_hash_algorithm(match hash {
                    CliHashAlgo::Xxh3_128 => HashAlgorithm::Xxh3_128,
                    CliHashAlgo::Blake3 => HashAlgorithm::Blake3,
                })
                .with_normalization(match norm {
                    CliNormMode::Normalized => NormalizationMode::Normalized,
                    CliNormMode::CompactAlnum => NormalizationMode::CompactAlnum,
                    CliNormMode::Raw => NormalizationMode::Raw,
                });
            if let Some(spill_cfg) = spill.to_spill_config()? {
                cfg = cfg.with_spill(spill_cfg);
            }
            let dedup = ExactDeduplicator::new(cfg, BuiltInPolicy::from(io.policy));
            let _ = run_jsonl_dedup(&dedup, &io, None)?;
        }

        Command::Fuzzy {
            io,
            spill,
            threshold,
            bands,
            rows,
            num_hashes,
            shingle_size,
            char_shingles,
            oph,
            rescue_threshold,
            max_bucket_size,
            skip_hot_buckets,
        } => {
            let mut lsh = match threshold {
                Some(t) => LshConfig::from_threshold(t, num_hashes)?,
                None => LshConfig::new(bands, rows)?,
            };
            lsh = lsh
                .with_max_bucket_size((max_bucket_size > 0).then_some(max_bucket_size))
                .with_hot_bucket_policy(if skip_hot_buckets {
                    HotBucketPolicy::Skip
                } else {
                    HotBucketPolicy::Truncate
                });

            let shingle_mode = if char_shingles {
                ShingleMode::CharNgram(shingle_size)
            } else {
                ShingleMode::WordNgram(shingle_size)
            };
            let minhash = MinHashConfig::new()
                .with_num_hashes(num_hashes.max(lsh.num_hashes()))
                .with_shingle_mode(shingle_mode)
                .with_algorithm(if oph {
                    MinHashAlgorithm::OnePermutation
                } else {
                    MinHashAlgorithm::Universal
                });

            let mut cfg = FuzzyConfig::new().with_minhash(minhash).with_lsh(lsh);
            if let Some(t) = rescue_threshold {
                cfg = cfg.with_non_transitive_rescue(t);
            }
            if let Some(spill_cfg) = spill.to_spill_config()? {
                cfg = cfg.with_spill(spill_cfg);
            }

            let dedup = FuzzyDeduplicator::new(cfg, BuiltInPolicy::from(io.policy))?;
            let _ = run_jsonl_dedup(&dedup, &io, None)?;
        }

        Command::Semantic {
            io,
            cosine_threshold,
            clusters,
            max_iters,
            mini_batch_size,
            d4_alpha,
        } => {
            let cfg = SemanticConfig::new()
                .with_cosine_threshold(cosine_threshold)
                .with_num_clusters(clusters)
                .with_max_kmeans_iters(max_iters)
                .with_mini_batch_size(mini_batch_size)
                .with_d4_alpha(d4_alpha);
            let dedup = SemanticDeduplicator::new(cfg, BuiltInPolicy::from(io.policy))?;
            let _ = run_jsonl_dedup(&dedup, &io, Some("embedding"))?;
        }

        Command::Run {
            io,
            spill,
            preset,
            threshold,
            shingle_size,
            oph,
            rescue_threshold,
            cosine_threshold,
            clusters,
            d4_alpha,
        } => {
            let spill_cfg = spill.to_spill_config()?;
            let mut pipe_cfg = match preset {
                CliPreset::Full => PipelineConfig::full(),
                CliPreset::ExactFuzzy => PipelineConfig::exact_and_fuzzy(),
                CliPreset::ExactSemantic => PipelineConfig::exact_and_semantic(),
                CliPreset::ExactOnly => PipelineConfig::exact_only(),
                CliPreset::SemanticOnly => PipelineConfig::semantic_only(),
            };

            if let Some(ref mut exact_cfg) = pipe_cfg.exact {
                if let Some(ref sc) = spill_cfg {
                    *exact_cfg = exact_cfg.clone().with_spill(sc.clone());
                }
            }

            if let Some(ref mut fuzzy_cfg) = pipe_cfg.fuzzy {
                let mut fcfg = match threshold {
                    Some(t) => FuzzyConfig::from_threshold(t, fuzzy_cfg.minhash.num_hashes)?,
                    None => fuzzy_cfg.clone(),
                };
                fcfg.minhash = fcfg
                    .minhash
                    .with_shingle_mode(ShingleMode::WordNgram(shingle_size))
                    .with_algorithm(if oph {
                        MinHashAlgorithm::OnePermutation
                    } else {
                        MinHashAlgorithm::Universal
                    });
                if let Some(t) = rescue_threshold {
                    fcfg = fcfg.with_non_transitive_rescue(t);
                }
                if let Some(ref sc) = spill_cfg {
                    fcfg = fcfg.with_spill(sc.clone());
                }
                *fuzzy_cfg = fcfg;
            }

            let uses_semantic = pipe_cfg.semantic.is_some();
            if let Some(ref mut sem_cfg) = pipe_cfg.semantic {
                *sem_cfg = sem_cfg
                    .with_cosine_threshold(cosine_threshold)
                    .with_num_clusters(clusters)
                    .with_d4_alpha(d4_alpha);
            }

            let pipeline = DedupPipeline::new(pipe_cfg, BuiltInPolicy::from(io.policy))?;
            let default_emb = uses_semantic.then_some("embedding");
            let _ = run_jsonl_dedup(&pipeline, &io, default_emb)?;
        }
    }

    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match dispatch(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
