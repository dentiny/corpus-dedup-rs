# `corpus-dedup-rs`

High-performance CPU **Exact**, **Fuzzy (MinHash + LSH + Parallel DSU)**, and **Semantic (Spherical K-Means + Cosine + D4)** deduplication in Rust—built for LLM pretraining and post-training corpora with **bounded-RAM NVMe out-of-core sorting**, **non-destructive row-level tagging**, and **zero-copy Apache Arrow v59** integration.

## Design Philosophy: Non-Destructive 3-Tier Funnel

Rather than physically deleting rows, every deduplicator emits a **1:1 row-aligned** `DedupDecision` per input document:

- `dedup_is_duplicate: bool` — whether the document is flagged as a duplicate
- `dedup_tier: Option<DedupTier>` — earliest tier that caught the duplicate (`exact` > `fuzzy` > `semantic`; `None` for kept representatives)
- `dedup_cluster_id: u64` — canonical cluster ID (unified across tiers to the final surviving representative)
- `duplicate_of: Option<u64>` — surviving representative `DocId` elected via a deterministic `WinnerPolicy` (`LowestId`, `HighestQuality`, `LongestDoc`, or custom trait impl)
- `dedup_d4_weight: Option<f32>` — optional D4 cluster-density reweighting factor in `(0.0, 1.0]` for downstream diversity-aware sampling

Only surviving representatives advance down the funnel (`Exact -> Fuzzy -> Semantic`), and every tier is independently toggleable via `PipelineConfig` presets (`exact_and_fuzzy()`, `exact_and_semantic()`, `full()`, `exact_only()`, `semantic_only()`).

## Algorithm Overview

### Tier 1 — Exact Deduplication (`corpus-dedup-exact`)
- Computes **128-bit digests** (`XXH3-128` or `BLAKE3`) to eliminate 64-bit birthday-paradox collisions at billion-document scale.
- Supports Unicode text normalization (`decontam-norm::normalize_text`), line-break-resilient `compact_alnum`, and zero-allocation `Raw` byte hashing.
- Uses a two-pass winner map (`HashMap<u128, usize>`) with zero per-cluster `Vec` allocations and Rayon parallel hashing.

### Tier 2 — Fuzzy Near-Duplicate Detection (`corpus-dedup-fuzzy`)
1. **Zero-Copy Shingling**: Reuses `decontam-norm::TokenizedText::ngram_hashes(k)` (word n-grams) or UTF-8-safe character n-grams. Documents shorter than `k` return `None` and skip Fuzzy cleanly rather than colliding on sentinel signatures.
2. **Fast MinHash Sketching**:
   - **Mersenne \(2^{61}-1\) Universal MinHash**: Deterministic `SplitMix64` coefficients, bijective `mix64` avalanche + single pre-reduction modulo \(P = 2^{61}-1\) (guaranteeing overflow-free `u128` multiply-add with zero hardware division instructions), and 8-wide unrolled lanes.
   - **One-Permutation Hashing (OPH + Optimal Densification)**: Reduces per-document sketching complexity from \(O(L \cdot K)\) to \(O(L + K)\) with deterministic probe-based densification for sparse documents (Shrivastava, 2017).
3. **LSH Banding & Star-Graph Edge Emission**:
   - Slices \(K = b \times r\) signatures into \(b\) bands of \(r\) rows (`band_id`-seeded `XXH3-64`) with automatic S-curve `(b, r)` grid solver (`LshConfig::from_threshold`) minimizing false-positive + false-negative area under \(P(J) = 1 - (1 - J^r)^b\).
   - Emits only \(k - 1\) **star-graph edges** `(min_id, other_id)` per bucket instead of \(\binom{k}{2}\) clique edges, paired with configurable hotspot-bucket protection (`HotBucketPolicy::Truncate` / `Skip`).
4. **Lock-Free Parallel Union-Find & Non-Transitive Rescue**:
   - Packs `(parent: u32, rank: u32)` into flat `Vec<AtomicU64>` for mutex-free Anderson–Woll CAS `union` across Rayon threads (strict `(rank, id)` ordering prevents cycles).
   - Optional **Non-Transitive Rescue** re-verifies cluster members against elected representatives using MinHash-estimated Jaccard similarity, breaking false `A ≈ B, B ≈ C` transitive chains.

### Bounded-RAM Out-of-Core Scaling (`corpus-dedup-core::external_sort`)
- Both `ExactDeduplicator` and `FuzzyDeduplicator` support `SpillConfig` (`memory_budget_bytes`, `spill_dir`, `num_partitions`).
- Fixed-width binary records (`20 B` exact digests, `14 B` LSH band entries) are staged up to the RAM budget, sorted by `(partition_id, record)`, and flushed one shard file at a time (at most 1 open file descriptor during writes, avoiding `EMFILE`).
- Oversized skewed partitions automatically fall back to sorted runs + k-way min-heap streaming merge; temporary shards clean up automatically via `TempDir`. Out-of-core output matches full in-memory mode 100% identically.

### Tier 3 — Semantic Deduplication & D4 Weighting (`corpus-dedup-semantic`)
- L2-normalizes embeddings (fail-closed on dimension mismatch, zero norm, or `NaN`/`Inf`), then clusters into \(K\) macro-clusters using deterministic spherical **K-Means++** (Lloyd or Mini-Batch).
- Performs Rayon-parallel intra-cluster greedy cosine deduplication (`>= cosine_threshold`, default `0.92`) using 8-wide SIMD-friendly `f32` dot products—naturally non-transitive with zero \(c \times c\) matrix allocation.
- Emits inverse-density **D4** weights (`cluster_size^(-alpha)`) for downstream sampling diversification.
- References: [SemDeDup (Abbas et al., 2023)](https://arxiv.org/abs/2303.09540), [D4 (Tirumala et al., NeurIPS 2023)](https://arxiv.org/abs/2308.12284).

## Benchmarks

Measured with `cargo run --release --example bench` on `aarch64` macOS (18 logical CPUs):

| Benchmark | Workload | Latency | Throughput | Notes |
|---|---|---:|---:|---|
| Exact `XXH3-128` Raw (1T) | 10,000 docs (15.3 MiB) | 1.12 ms | **13,630 MiB/s** | 8.93M docs/s |
| Exact `XXH3-128` Raw (Rayon) | 10,000 docs (15.3 MiB) | 1.03 ms | **14,879 MiB/s** | 9.74M docs/s |
| Exact `XXH3-128` Normalized (Rayon) | 10,000 docs (15.3 MiB) | 4.63 ms | **3,297 MiB/s** | 2.16M docs/s |
| Exact `BLAKE3` Normalized (Rayon) | 10,000 docs (15.3 MiB) | 5.29 ms | **2,886 MiB/s** | 1.89M docs/s |
| MinHash Mersenne 8-wide (1T) | 10,000 medium docs (~1.6 KB), K=260 | 262.53 ms | 58.2 MiB/s | 38.1K docs/s |
| MinHash Mersenne 8-wide (Rayon) | 10,000 medium docs (~1.6 KB), K=260 | 20.54 ms | **743.2 MiB/s** | 12.8× vs 1T |
| MinHash OPH + Densification (1T) | 1,000 long docs (~16 KB), K=260 | 59.03 ms | 258.5 MiB/s | 4.4× vs Universal 1T |
| MinHash OPH + Densification (Rayon) | 1,000 long docs (~16 KB), K=260 | 4.70 ms | **3,246.3 MiB/s** | 4.2× vs Universal Rayon |
| Union-Find (`SerialDsu` / `ParallelDsu`) | 500,000 nodes, 1,000,000 edges | 6.06 / 6.14 ms | **164.9 / 162.8 M edges/s** | Identical 9,378 components |
| End-to-End Fuzzy OPH (In-Memory) | 10,000 docs (15.3 MiB) | 13.58 ms | **1,124.3 MiB/s** | Full sketch + LSH + DSU + election |
| End-to-End Fuzzy OPH (4 MiB Spill) | 10,000 docs (15.3 MiB) | 14.37 ms | **1,062.3 MiB/s** | 100% identical to in-memory |
| Tier 3 Semantic (K-Means + Cosine + D4) | 5,000 × 256-dim embeddings, K=64 | 13.74 ms | **364,000 docs/s** | Threshold 0.92 |

## Workspace Crates

| Crate | Purpose |
|---|---|
| `corpus-dedup-core` | Shared `DocId`, `DocMeta`, `DocRecord`, `DedupDecision`, `WinnerPolicy`, `Deduplicator`, `DedupError`, and NVMe `ExternalBucketSorter` |
| `corpus-dedup-exact` | Tier 1 128-bit exact deduplication (`XXH3-128` / `BLAKE3`, `decontam-norm` normalization, spill support) |
| `corpus-dedup-fuzzy` | Tier 2 Mersenne \(2^{61}-1\) MinHash, OPH, LSH banding + S-curve solver, star-graph emitter, lock-free DSU, non-transitive rescue |
| `corpus-dedup-semantic` | Tier 3 SIMD spherical K-Means++, intra-cluster cosine deduplication, and D4 weights |
| `corpus-dedup-arrow` | Standalone Apache Arrow v59 zero-copy `RecordBatchDeduplicator` (zero Parquet dependencies) |
| `corpus-dedup-rs` | Facade crate, 3-tier `DedupPipeline`, and `corpus-dedup` JSONL CLI |

## Quickstart

### Rust Library (`Exact -> Fuzzy` pretraining pipeline)

```rust
use corpus_dedup_rs::{DedupPipeline, DocId, DocRecord, HighestQuality, PipelineConfig};

let docs = [
    DocRecord::from_text(DocId(1), "Rust enables fearless concurrency...").with_quality_score(0.4),
    DocRecord::from_text(DocId(2), "rust enables fearless concurrency").with_quality_score(0.95),
];

let pipeline = DedupPipeline::new(PipelineConfig::exact_and_fuzzy(), HighestQuality)?;
let output = pipeline.run(&docs)?;
assert_eq!(output.stats.kept_docs, 1);
assert_eq!(output.decisions[0].duplicate_of, Some(DocId(2)));
```

### Apache Arrow v59 (`corpus-dedup-arrow`)

```rust
use corpus_dedup_arrow::{ArrowConfig, ArrowDeduplicator, RecordBatchDeduplicator};
use corpus_dedup_rs::{DedupPipeline, HighestQuality, PipelineConfig};

let pipeline = DedupPipeline::new(PipelineConfig::full(), HighestQuality)?;
let config = ArrowConfig::for_text_column("text")
    .with_doc_id_column("doc_id")
    .with_quality_column("quality")
    .with_embedding_column("embedding");

let op = ArrowDeduplicator::new(pipeline, config);
let tagged_batch = op.deduplicate_batch(&input_batch)?; // input columns retained via Arc::clone
```

### CLI (`corpus-dedup`)

```bash
# Exact + Fuzzy text corpus deduplication (non-destructive JSONL tagging)
corpus-dedup run --preset exact-fuzzy -i corpus.jsonl -o tagged.jsonl \
  --policy highest-quality --quality-field quality --oph \
  --spill-dir /tmp/dedup-spill --memory-budget-mb 512

# Exact + Semantic for SFT / synthetic datasets with embeddings
corpus-dedup run --preset exact-semantic -i sft.jsonl -o sft_tagged.jsonl \
  --embedding-field embedding --cosine-threshold 0.92 --clusters 64
```

## License

MIT
