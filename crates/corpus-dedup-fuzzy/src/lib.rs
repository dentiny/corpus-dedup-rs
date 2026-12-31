//! Tier 2 fuzzy near-duplicate detection (MinHash, OPH, LSH, and connected components).

pub mod minhash;
pub mod shingling;

pub use minhash::{
    MersenneMinHasher, MinHashAlgorithm, MinHashConfig, MinHashSignature, MinHasher, OphMinHasher,
};
pub use shingling::ShingleMode;
