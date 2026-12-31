//! Deterministic winner-election policies for duplicate clusters.

pub mod builtin;
pub mod highest_quality;
pub mod longest_doc;
pub mod lowest_id;
pub mod winner;

pub use builtin::BuiltInPolicy;
pub use highest_quality::HighestQuality;
pub use longest_doc::LongestDoc;
pub use lowest_id::LowestId;
pub use winner::WinnerPolicy;
