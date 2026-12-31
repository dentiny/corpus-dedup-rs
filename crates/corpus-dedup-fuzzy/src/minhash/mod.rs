//! MinHash sketching algorithms (Mersenne `2^61 - 1` Universal MinHash and OPH).

pub mod config;
pub mod hasher;
pub mod mersenne;
pub mod oph;
pub mod signature;
pub mod sketcher;

pub use config::{MinHashAlgorithm, MinHashConfig};
pub use hasher::MinHasher;
pub use mersenne::MersenneMinHasher;
pub use oph::OphMinHasher;
pub use signature::MinHashSignature;
pub use sketcher::MinHashSketcher;
