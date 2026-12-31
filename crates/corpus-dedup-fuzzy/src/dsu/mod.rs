//! Disjoint-set union (Union-Find) implementations for connected-component clustering.

pub mod parallel;
pub mod serial;

pub use parallel::ParallelDsu;
pub use serial::SerialDsu;
