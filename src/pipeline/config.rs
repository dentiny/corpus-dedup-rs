//! Configuration for the 3-tier [`DedupPipeline`](crate::DedupPipeline).

use corpus_dedup_core::Result;
use corpus_dedup_exact::ExactConfig;
use corpus_dedup_fuzzy::FuzzyConfig;
use corpus_dedup_semantic::SemanticConfig;
use serde::{Deserialize, Serialize};

/// Configuration selecting which tiers participate in [`DedupPipeline`](crate::DedupPipeline)
/// and their per-tier parameters.
///
/// Enabled tiers always execute in strict funnel order: `Exact -> Fuzzy -> Semantic`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineConfig {
    /// Tier 1 exact deduplication settings (`None` disables Tier 1).
    pub exact: Option<ExactConfig>,
    /// Tier 2 fuzzy MinHash + LSH deduplication settings (`None` disables Tier 2).
    pub fuzzy: Option<FuzzyConfig>,
    /// Tier 3 semantic embedding deduplication settings (`None` disables Tier 3).
    pub semantic: Option<SemanticConfig>,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            exact: Some(ExactConfig::default()),
            fuzzy: Some(FuzzyConfig::default()),
            semantic: Some(SemanticConfig::default()),
        }
    }
}

impl PipelineConfig {
    /// Creates a full 3-tier pipeline configuration (`Exact + Fuzzy + Semantic`).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a text-only 2-tier configuration (`Exact + Fuzzy`, disabling `Semantic`).
    #[inline]
    pub fn text_only() -> Self {
        Self {
            exact: Some(ExactConfig::default()),
            fuzzy: Some(FuzzyConfig::default()),
            semantic: None,
        }
    }

    /// Sets or disables Tier 1 (`Exact`) configuration.
    #[inline]
    pub fn with_exact(mut self, exact: Option<ExactConfig>) -> Self {
        self.exact = exact;
        self
    }

    /// Sets or disables Tier 2 (`Fuzzy`) configuration.
    #[inline]
    pub fn with_fuzzy(mut self, fuzzy: Option<FuzzyConfig>) -> Self {
        self.fuzzy = fuzzy;
        self
    }

    /// Sets or disables Tier 3 (`Semantic`) configuration.
    #[inline]
    pub fn with_semantic(mut self, semantic: Option<SemanticConfig>) -> Self {
        self.semantic = semantic;
        self
    }

    /// Validates all enabled tier configurations (fail-closed).
    pub fn validate(&self) -> Result<()> {
        if let Some(ref exact) = self.exact {
            exact.validate()?;
        }
        if let Some(ref fuzzy) = self.fuzzy {
            fuzzy.validate()?;
        }
        if let Some(ref semantic) = self.semantic {
            semantic.validate()?;
        }
        Ok(())
    }
}
