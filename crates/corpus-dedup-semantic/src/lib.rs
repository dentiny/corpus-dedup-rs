//! Tier 3 semantic deduplication using 8-wide SIMD-friendly spherical K-Means clustering,
//! intra-cluster pairwise cosine deduplication, and D4 cluster-density reweighting.

pub mod config;
pub mod d4;
pub mod deduplicator;
pub mod kmeans;
pub mod vector;

pub use config::{CentroidTieBreak, SemanticConfig};
pub use d4::d4_cluster_weight;
pub use deduplicator::SemanticDeduplicator;
pub use kmeans::{fit_spherical_kmeans, KMeansResult};
pub use vector::{cosine_similarity, dot_f32_8wide, l2_norm, normalize_l2};
