//! 3-tier funnel deduplication pipeline (`Exact -> Fuzzy -> Semantic`) with unified
//! non-destructive row-level tagging.

pub mod config;
pub mod runner;
pub mod stats;

pub use config::PipelineConfig;
pub use runner::DedupPipeline;
pub use stats::{PipelineOutput, PipelineStats};
