//! Tier 2 fuzzy near-duplicate detection (MinHash, OPH, LSH, and connected components).

pub mod lsh;
pub mod minhash;
pub mod shingling;

pub use lsh::{
    emit_signature_bands, emit_star_edges, emit_star_edges_from_sorted, hash_band, BandEntry,
    BandKey, CandidateEdge, EmissionStats, HotBucketPolicy, LshConfig,
};
pub use minhash::{
    MersenneMinHasher, MinHashAlgorithm, MinHashConfig, MinHashSignature, MinHasher, OphMinHasher,
};
pub use shingling::ShingleMode;
