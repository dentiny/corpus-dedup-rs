//! 128-bit document fingerprinting with `XXH3-128` and `BLAKE3`.

use decontam_norm::{compact_alnum, normalize_text};
use xxhash_rust::xxh3::xxh3_128;

use crate::config::{ExactConfig, HashAlgorithm, NormalizationMode};

/// Computes a deterministic 128-bit digest for raw bytes using `algorithm`.
#[inline]
pub fn hash_bytes_128(bytes: &[u8], algorithm: HashAlgorithm) -> u128 {
    match algorithm {
        HashAlgorithm::Xxh3_128 => xxh3_128(bytes),
        HashAlgorithm::Blake3 => {
            let digest = blake3::hash(bytes);
            let mut prefix = [0_u8; 16];
            prefix.copy_from_slice(&digest.as_bytes()[..16]);
            u128::from_le_bytes(prefix)
        }
    }
}

/// Computes a deterministic 128-bit digest for `text` under the normalization and
/// hashing settings in `config`.
pub fn hash_document_128(text: &str, config: &ExactConfig) -> u128 {
    match config.normalization {
        NormalizationMode::Raw => hash_bytes_128(text.as_bytes(), config.hash_algorithm),
        NormalizationMode::Normalized => {
            let normalized = normalize_text(text);
            hash_bytes_128(normalized.as_bytes(), config.hash_algorithm)
        }
        NormalizationMode::CompactAlnum => {
            let compact = compact_alnum(text);
            hash_bytes_128(compact.as_bytes(), config.hash_algorithm)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{hash_bytes_128, hash_document_128};
    use crate::config::{ExactConfig, HashAlgorithm, NormalizationMode};

    #[test]
    fn normalized_mode_collapses_case_punctuation_and_whitespace() {
        let cfg = ExactConfig::new();
        let a = hash_document_128("Hello,   WORLD!!", &cfg);
        let b = hash_document_128("  hello world  ", &cfg);
        let c = hash_document_128("hello rust", &cfg);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn raw_mode_is_byte_sensitive_while_compact_alnum_ignores_reflows() {
        let raw_cfg = ExactConfig::new().with_normalization(NormalizationMode::Raw);
        assert_ne!(
            hash_document_128("Hello World", &raw_cfg),
            hash_document_128("hello world", &raw_cfg)
        );

        let compact_cfg = ExactConfig::new().with_normalization(NormalizationMode::CompactAlnum);
        assert_eq!(
            hash_document_128("If x + 2 = 5,\nwhat is x?", &compact_cfg),
            hash_document_128("if  x+2=5, what is   x?", &compact_cfg)
        );
    }

    #[test]
    fn blake3_and_xxh3_128_are_deterministic_and_distinct() {
        let sample = b"corpus deduplication test payload";
        let xxh = hash_bytes_128(sample, HashAlgorithm::Xxh3_128);
        let b3 = hash_bytes_128(sample, HashAlgorithm::Blake3);
        assert_eq!(xxh, hash_bytes_128(sample, HashAlgorithm::Xxh3_128));
        assert_eq!(b3, hash_bytes_128(sample, HashAlgorithm::Blake3));
        assert_ne!(xxh, b3);
    }
}
