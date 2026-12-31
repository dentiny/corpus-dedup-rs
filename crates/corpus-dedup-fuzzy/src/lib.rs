//! Tier 2 fuzzy near-duplicate detection (MinHash, OPH, LSH, and connected components).

pub mod config;
pub mod deduplicator;
pub mod dsu;
pub mod lsh;
pub mod minhash;
pub mod rescue;
pub mod shingling;

pub use config::FuzzyConfig;
pub use deduplicator::FuzzyDeduplicator;
pub use dsu::{ParallelDsu, SerialDsu};
pub use lsh::{
    emit_signature_bands, emit_star_edges, emit_star_edges_from_sorted, hash_band, BandEntry,
    BandKey, CandidateEdge, EmissionStats, HotBucketPolicy, LshConfig, StreamingStarEmitter,
};
pub use minhash::{
    MersenneMinHasher, MinHashAlgorithm, MinHashConfig, MinHashSignature, MinHashSketcher,
    MinHasher, OphMinHasher,
};
pub use shingling::ShingleMode;
