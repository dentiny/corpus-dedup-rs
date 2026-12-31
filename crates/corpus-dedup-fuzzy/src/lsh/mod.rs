//! Locality-Sensitive Hashing (LSH) banding, S-curve parameter solving, and star-graph edge emission.

pub mod band;
pub mod config;
pub mod emitter;

pub use band::{emit_signature_bands, hash_band, BandEntry, BandKey};
pub use config::{HotBucketPolicy, LshConfig};
pub use emitter::{
    emit_star_edges, emit_star_edges_from_sorted, CandidateEdge, EmissionStats,
    StreamingStarEmitter,
};
