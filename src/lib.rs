//! High-performance CPU MinHash and multi-tier deduplication for LLM pretraining corpora.
//!
//! `corpus-dedup-rs` provides a non-destructive, row-level tagging deduplication stack
//! spanning exact hashing, fuzzy MinHash + LSH with bounded-memory external partitioning,
//! and semantic embedding deduplication.

pub use corpus_dedup_core as core;
pub use corpus_dedup_core::{
    BuiltInPolicy, DedupDecision, DedupError, DedupTier, Deduplicator, DocId, DocMeta, DocRecord,
    HighestQuality, LongestDoc, LowestId, Result, WinnerPolicy,
};
pub use corpus_dedup_exact as exact;
pub use corpus_dedup_exact::{ExactConfig, ExactDeduplicator, HashAlgorithm, NormalizationMode};
pub use corpus_dedup_fuzzy as fuzzy;
pub use corpus_dedup_fuzzy::{
    BandEntry, BandKey, CandidateEdge, EmissionStats, FuzzyConfig, FuzzyDeduplicator,
    HotBucketPolicy, LshConfig, MersenneMinHasher, MinHashAlgorithm, MinHashConfig,
    MinHashSignature, MinHasher, OphMinHasher, ParallelDsu, SerialDsu, ShingleMode,
};
pub use decontam_norm;
