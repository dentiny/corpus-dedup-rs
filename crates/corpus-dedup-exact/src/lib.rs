//! Tier 1 exact deduplication using 128-bit digests (`XXH3-128` / `BLAKE3`).
//!
//! Uses 128-bit hashes to avoid 64-bit birthday-paradox collisions at billion-document
//! scale, with optional Unicode text normalization via `decontam-norm` and deterministic
//! winner election via [`corpus_dedup_core::WinnerPolicy`].

pub mod config;
pub mod deduplicator;
pub mod hasher;

pub use config::{ExactConfig, HashAlgorithm, NormalizationMode};
pub use deduplicator::ExactDeduplicator;
pub use hasher::{hash_bytes_128, hash_document_128};
