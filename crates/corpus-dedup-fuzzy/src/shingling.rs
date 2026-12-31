//! Zero-copy word-level and character-level shingle hashing built on `decontam-norm`.

use corpus_dedup_core::{DedupError, Result};
use decontam_norm::{normalize_text, tokenize};
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_64;

/// Strategy for extracting `u64` shingle hashes from document text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShingleMode {
    /// Sliding word `n`-grams over `decontam_norm::TokenizedText` (zero per-shingle allocations).
    WordNgram(usize),
    /// Sliding Unicode character `n`-grams over `decontam_norm::normalize_text`.
    CharNgram(usize),
}

impl Default for ShingleMode {
    #[inline]
    fn default() -> Self {
        Self::WordNgram(5)
    }
}

impl ShingleMode {
    /// Returns the configured `n`-gram width.
    #[inline]
    pub const fn size(self) -> usize {
        match self {
            Self::WordNgram(k) | Self::CharNgram(k) => k,
        }
    }

    /// Validates that the shingle width is strictly positive.
    pub fn validate(self) -> Result<()> {
        if self.size() == 0 {
            return Err(DedupError::invalid_config("shingle size must be > 0"));
        }
        Ok(())
    }

    /// Streams `u64` shingle hashes for `text` into `visitor` without per-shingle allocations.
    ///
    /// Returns the total number of shingles visited (`0` when the document is shorter than
    /// the configured shingle width).
    pub fn visit_shingles(self, text: &str, mut visitor: impl FnMut(u64)) -> usize {
        match self {
            Self::WordNgram(k) => {
                if k == 0 {
                    return 0;
                }
                let tokenized = tokenize(text);
                if tokenized.len() < k {
                    return 0;
                }
                let mut count = 0_usize;
                for h in tokenized.ngram_hashes(k) {
                    visitor(h);
                    count += 1;
                }
                count
            }
            Self::CharNgram(k) => {
                if k == 0 {
                    return 0;
                }
                let normalized = normalize_text(text);
                let mut offsets: Vec<usize> = normalized.char_indices().map(|(i, _)| i).collect();
                if offsets.len() < k {
                    return 0;
                }
                offsets.push(normalized.len());
                let window_count = offsets.len() - k;
                for i in 0..window_count {
                    let slice = &normalized.as_bytes()[offsets[i]..offsets[i + k]];
                    visitor(xxh3_64(slice));
                }
                window_count
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ShingleMode;

    #[test]
    fn word_ngram_skips_short_documents_and_yields_exact_count() {
        let mode = ShingleMode::WordNgram(5);

        let mut short = Vec::new();
        assert_eq!(
            mode.visit_shingles("only four words here", |h| short.push(h)),
            0
        );
        assert!(short.is_empty());

        let mut hashes = Vec::new();
        let count = mode.visit_shingles("The quick, brown fox jumps over!", |h| hashes.push(h));
        assert_eq!(count, 2);
        assert_eq!(hashes.len(), 2);
    }

    #[test]
    fn char_ngram_handles_multibyte_unicode_without_splitting_codepoints() {
        let mode = ShingleMode::CharNgram(3);
        let mut hashes = Vec::new();
        // Normalized: "café 测试" -> 7 chars -> 5 3-grams.
        let count = mode.visit_shingles("Café, 测试!", |h| hashes.push(h));
        assert_eq!(count, 5);
        assert_eq!(hashes.len(), 5);

        let mut short = Vec::new();
        assert_eq!(mode.visit_shingles("ab", |h| short.push(h)), 0);
    }

    #[test]
    fn zero_shingle_size_fails_validation() {
        assert!(ShingleMode::WordNgram(0).validate().is_err());
        assert!(ShingleMode::CharNgram(0).validate().is_err());
        assert!(ShingleMode::WordNgram(5).validate().is_ok());
    }
}
