//! Deterministic winner-election policies for duplicate clusters.

pub mod builtin;
pub mod winner;

pub use builtin::{BuiltInPolicy, HighestQuality, LongestDoc, LowestId};
pub use winner::WinnerPolicy;
