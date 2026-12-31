//! High-performance CPU MinHash and multi-tier deduplication for LLM pretraining corpora.
//!
//! `corpus-dedup-rs` provides a non-destructive, row-level tagging deduplication stack
//! spanning exact hashing, fuzzy MinHash + LSH with bounded-memory external partitioning,
//! and semantic embedding deduplication.

pub mod cli_common;
pub mod pipeline;

pub use corpus_dedup_core as core;
pub use corpus_dedup_core::{
    assign_cluster_decisions, check_u32_capacity, fast_range, init_unique_decisions, mix64,
    validate_decisions, validate_doc_batch, BuiltInPolicy, DedupDecision, DedupError, DedupTier,
    Deduplicator, DocId, DocMeta, DocRecord, ExternalBucketSorter, FixedRecord, HighestQuality,
    LongestDoc, LowestId, Result, SpillConfig, SpillReader, SpillStats, SpillWriter, SplitMix64,
    WinnerPolicy,
};
pub use corpus_dedup_exact as exact;
pub use corpus_dedup_exact::{ExactConfig, ExactDeduplicator, HashAlgorithm, NormalizationMode};
pub use corpus_dedup_fuzzy as fuzzy;
pub use corpus_dedup_fuzzy::{
    BandEntry, BandKey, CandidateEdge, EmissionStats, FuzzyConfig, FuzzyDeduplicator,
    HotBucketPolicy, LshConfig, MersenneMinHasher, MinHashAlgorithm, MinHashConfig,
    MinHashSignature, MinHashSketcher, MinHasher, OphMinHasher, ParallelDsu, SerialDsu,
    ShingleMode, StreamingStarEmitter,
};
pub use corpus_dedup_semantic as semantic;
pub use corpus_dedup_semantic::{
    cosine_similarity, d4_cluster_weight, dot_f32_8wide, normalize_l2, CentroidTieBreak,
    KMeansResult, SemanticConfig, SemanticDeduplicator,
};
pub use decontam_norm;
pub use pipeline::{DedupPipeline, PipelineConfig, PipelineOutput, PipelineStats};
