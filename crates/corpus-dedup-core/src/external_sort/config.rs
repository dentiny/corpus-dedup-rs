//! Configuration and telemetry for NVMe out-of-core external bucket sorting.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::{DedupError, Result};

/// Default memory budget (`256 MiB`) for out-of-core spill staging and partition sorting.
pub const DEFAULT_MEMORY_BUDGET_BYTES: usize = 256 * 1024 * 1024;

/// Default number of hash partitions (`64`), balancing NVMe sequential bursts with low overhead.
pub const DEFAULT_NUM_PARTITIONS: usize = 64;

/// Configuration controlling NVMe external bucket partitioning and bounded-RAM sorting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpillConfig {
    /// Optional parent directory for temporary spill shards (`None` uses the OS temp directory).
    ///
    /// A unique subdirectory is created inside `spill_dir` per run and automatically cleaned up
    /// when sorting finishes or drops.
    pub spill_dir: Option<PathBuf>,
    /// Approximate RAM budget in bytes for the in-memory staging buffer and per-partition sort.
    pub memory_budget_bytes: usize,
    /// Number of hash-routed temporary shard partitions (`P`).
    pub num_partitions: usize,
}

impl Default for SpillConfig {
    fn default() -> Self {
        Self {
            spill_dir: None,
            memory_budget_bytes: DEFAULT_MEMORY_BUDGET_BYTES,
            num_partitions: DEFAULT_NUM_PARTITIONS,
        }
    }
}

impl SpillConfig {
    /// Creates a [`SpillConfig`] with `memory_budget_mb` megabytes of RAM budget.
    pub fn with_memory_budget_mb(memory_budget_mb: usize) -> Self {
        Self {
            memory_budget_bytes: memory_budget_mb.saturating_mul(1024 * 1024),
            ..Self::default()
        }
    }

    /// Creates a [`SpillConfig`] with an exact byte budget (useful for tight limits and tests).
    #[inline]
    pub fn with_memory_budget_bytes(memory_budget_bytes: usize) -> Self {
        Self {
            memory_budget_bytes,
            ..Self::default()
        }
    }

    /// Sets the parent directory where temporary NVMe spill shards are created.
    #[inline]
    pub fn with_spill_dir(mut self, spill_dir: impl Into<PathBuf>) -> Self {
        self.spill_dir = Some(spill_dir.into());
        self
    }

    /// Sets the number of hash partitions (`P`).
    #[inline]
    pub const fn with_num_partitions(mut self, num_partitions: usize) -> Self {
        self.num_partitions = num_partitions;
        self
    }

    /// Validates configuration invariants (fail-closed).
    pub fn validate(&self) -> Result<()> {
        if self.memory_budget_bytes == 0 {
            return Err(DedupError::invalid_config(
                "spill memory_budget_bytes must be > 0",
            ));
        }
        if self.num_partitions == 0 {
            return Err(DedupError::invalid_config(
                "spill num_partitions must be > 0",
            ));
        }
        if self.num_partitions > 4096 {
            return Err(DedupError::invalid_config(format!(
                "spill num_partitions ({}) exceeds maximum supported (4096)",
                self.num_partitions
            )));
        }
        Ok(())
    }
}

/// Telemetry reported after completing an out-of-core bucket sort pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpillStats {
    /// Total records ingested by the sorter.
    pub records_ingested: usize,
    /// Number of staging-buffer flushes spilled to disk (`0` if everything fit in RAM).
    pub flush_count: usize,
    /// Number of non-empty disk partitions processed.
    pub partitions_used: usize,
    /// Number of sorted run files created for k-way merging oversized partitions.
    pub merge_runs_created: usize,
}
