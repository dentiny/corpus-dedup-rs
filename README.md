# `corpus-dedup-rs`

High-performance CPU **Exact**, **Fuzzy (MinHash + LSH + Parallel DSU)**, and **Semantic (Spherical K-Means + Cosine + D4)** deduplication in Rust—built for LLM pretraining and post-training corpora with **bounded-RAM NVMe out-of-core sorting**, **non-destructive row-level tagging**, and **zero-copy Apache Arrow v59** integration.

---

## Core Paradigm: Non-Destructive Row-Level Tagging

Instead of physically deleting rows, every deduplicator preserves **1:1 positional alignment** with the input and emits a standard `DedupDecision` for every document:

| Output Field | Type | Meaning |
|---|---|---|
| `dedup_is_duplicate` | `bool` | `true` if flagged as a duplicate of a surviving representative |
| `dedup_tier` | `Option<DedupTier>` | Earliest tier that caught the duplicate (`exact` > `fuzzy` > `semantic`); `None` for kept representatives |
| `dedup_cluster_id` | `u64` | Canonical duplicate cluster ID (unified across tiers to the final surviving representative's `DocId`) |
| `duplicate_of` | `Option<u64>` | Surviving representative `DocId` when `is_duplicate == true`; `None` otherwise |
| `dedup_d4_weight` | `Option<f32>` | Optional D4 cluster-density reweighting factor in `(0.0, 1.0]` for downstream diversity sampling (`0.0` for duplicates, `None` when semantic weighting is not run) |

This makes downstream integration frictionless—whether updating columns in Lance / Apache Arrow tables, inspecting cluster distributions, or applying D4 rejection/importance sampling in a training DataLoader.

---

## Supported Winner Policies (`WinnerPolicy`)

Whenever multiple documents are grouped into the same duplicate cluster, a **`WinnerPolicy`** decides which single document survives as the cluster representative (`is_duplicate = false`) while all other members are marked as duplicates pointing to it.

Every policy uses **deterministic lowest-`DocId` final tie-breaking**, guaranteeing byte-for-byte identical outputs across thread counts, input permutations, and in-memory vs. out-of-core spill runs.

| Policy | How It Chooses the Survivor | Typical Use Case |
|---|---|---|
| **`LowestId`** | Keeps the document with the smallest `DocId` | Fastest default; deterministic first-seen deduplication when no quality metadata exists |
| **`HighestQuality`** | Keeps the document with the highest `DocMeta.quality_score` (`Some(s)` beats `None`; finite `f32::total_cmp`; ties break by lowest `DocId`) | Pretraining curation where an upstream model/heuristic already scored documents (e.g., FineWeb-Edu classifier, DCLM FastText probability, negative KenLM perplexity, or source priority weights so Wikipedia beats a scraper mirror) |
| **`LongestDoc`** | Keeps the document with the largest `byte_len` (ties break by lowest `DocId`) | Retaining the most complete version of a web page instead of a truncated snippet or preview |
| **`BuiltInPolicy`** | Serializable enum (`lowest_id` / `highest_quality` / `longest_doc`) dispatching to the three built-in policies | CLI flags and JSON/TOML pipeline configuration |
| **Custom `impl WinnerPolicy`** | Implement `fn compare(&self, candidate: &DocMeta, incumbent: &DocMeta) -> Ordering` on your own type | Composite scoring rules (e.g., quality threshold + length or domain priority) |

> **Where does `quality_score` come from?** `corpus-dedup-rs` intentionally stays free of ML model inference dependencies. Upstream scoring pipelines (FastText classifiers, small encoder quality models, KenLM perplexity, or rule-based heuristics) write a scalar `quality_score: f32` column, which `HighestQuality` consumes directly.

---

## Supported Deduplicators & How Each One Works

### 1. Tier 1 — Exact Deduplication (`corpus-dedup-exact`)

**What it catches:** Exact copies and formatting-only variants (case changes, extra whitespace, punctuation differences, or soft line-break reflows).

**How it works:**
1. **Preprocessing (`NormalizationMode`)**:
   - `Normalized` *(default)*: Unicode lowercase, punctuation-to-space, collapsed whitespace via `decontam-norm::normalize_text`.
   - `CompactAlnum`: Alphanumeric-only lowercase stream (`decontam-norm::compact_alnum`) resilient to PDF/web line-wrap reflows.
   - `Raw`: Hashes raw UTF-8 bytes directly with zero heap allocation.
2. **128-bit Fingerprinting (`HashAlgorithm`)**:
   - `Xxh3_128` *(default)*: SIMD-accelerated 128-bit non-cryptographic digest.
   - `Blake3`: Cryptographic `BLAKE3` truncated to 128 bits.
   - Using 128 bits eliminates 64-bit birthday-paradox collisions (~2.7% false collision risk at 1B documents).
3. **Two-Pass Zero-Allocation Winner Election**:
   - Digests are computed in parallel via Rayon above `parallel_threshold`.
   - Pass 1 stores only the single best surviving index per 128-bit digest in `HashMap<u128, usize>` (zero per-cluster `Vec` allocations).
   - Pass 2 emits 1:1 aligned `DedupDecision`s.

---

### 2. Tier 2 — Fuzzy Near-Duplicate Detection (`corpus-dedup-fuzzy`)

**What it catches:** Near-duplicate web pages with changed dates, headers/footers, ads, boilerplate wrappers, or minor edits—without \(O(N^2)\) pairwise comparisons.

**How it works (4-stage pipeline):**

1. **Zero-Copy Shingling (`ShingleMode`)**:
   - `WordNgram(k)` *(default `k = 5`)*: Streams `XXH3-64` hashes of sliding word `k`-grams via `decontam-norm::TokenizedText::ngram_hashes` with **zero per-shingle heap allocations**.
   - `CharNgram(k)`: UTF-8-safe character `k`-gram sliding windows over normalized text (ideal for CJK or non-space-delimited text).
   - **Short-document guard**: Documents yielding 0 shingles return `None` and skip Fuzzy cleanly, preventing short texts from colliding on identical sentinel signatures.

2. **MinHash Sketching (`MinHashSketcher` trait)**:
   Compresses each document's arbitrary-size shingle set into a fixed-length signature of \(K\) integers (default `K = 260`) such that the fraction of matching lanes between two signatures is an unbiased estimator of their exact Jaccard similarity \(J(A, B) = |A \cap B| / |A \cup B|\):
   - **`MersenneMinHasher` (`MinHashAlgorithm::Universal`, \(O(L \cdot K)\))**: Evaluates \(h_i(x) = (a_i \cdot (\text{mix64}(x) \bmod P) + b_i) \bmod P\) with Mersenne prime \(P = 2^{61} - 1\). Pre-reducing each shingle once modulo \(P\) keeps every product strictly below \(P^2\), replacing 20–40 cycle hardware division with bit-shifts + addition, while 8-wide unrolled lanes exploit CPU instruction-level parallelism.
   - **`OphMinHasher` (`MinHashAlgorithm::OnePermutation`, \(O(L + K)\))**: Assigns each shingle to a single bin in `0..K` in one pass, retaining the per-bin minimum and filling empty bins via deterministic **Optimal Densification** (Shrivastava, 2017). Delivers 3–5×+ speedups on medium and long documents.

3. **LSH Banding & Star-Graph Edge Emission (`lsh/`)**:
   - Splits each \(K\)-length signature into \(b\) bands of \(r\) rows (default `20 × 13 = 260`, target Jaccard `~0.80`) and hashes each band with `band_id`-seeded `XXH3-64` into compact 16-byte sortable `BandEntry(band_id, bucket_hash, doc_index)` records.
   - `LshConfig::from_threshold(target_jaccard, num_hashes)` automatically grid-searches the steepest `(b, r)` pair minimizing false-positive + false-negative area under the S-curve \(P(\text{candidate}) = 1 - (1 - J^r)^b\).
   - Sorting `BandEntry` groups colliding documents without per-bucket `Vec` allocations. For a bucket of size \(k\), the emitter outputs only \(k - 1\) **star-graph edges** `(min_id, other_id)` instead of \(\binom{k}{2}\) clique edges—mathematically identical for connected components while preventing quadratic blow-up.
   - **Hot-bucket protection**: Buckets exceeding `max_bucket_size` (e.g., boilerplate 404 pages) are deterministically bounded via `HotBucketPolicy::Truncate` or `HotBucketPolicy::Skip`.

4. **Union-Find Connected Components & Non-Transitive Rescue (`dsu/`, `rescue.rs`)**:
   - **`SerialDsu`** (5 bytes/doc flat arrays) for small batches and out-of-core streaming; **`ParallelDsu`** (`Vec<AtomicU64>` packing `(parent: u32, rank: u32)`) for mutex-free concurrent Anderson–Woll CAS `union` across Rayon threads (strict `(rank, id)` ordering makes cycles impossible).
   - **Optional Non-Transitive Rescue**: Because Union-Find is transitive, an `A ≈ B, B ≈ C` chain can occasionally merge dissimilar endpoints `A` and `C`. When `non_transitive_rescue_threshold` is set, cluster members are ordered canonically by `WinnerPolicy` and verified against elected representatives via `MinHashSignature::estimate_jaccard`; non-matching members are promoted back into surviving representatives.

---

### 3. Bounded-RAM NVMe Out-of-Core Sorting (`corpus-dedup-core::external_sort`)

**Why it exists:** At tens or hundreds of millions of documents, holding all `b * N` LSH band entries or exact digests in RAM causes OOM.

**How it works:**
- Enable via `ExactConfig::with_spill(SpillConfig)` or `FuzzyConfig::with_spill(SpillConfig)`.
- Fixed-width binary records (`ExactRecord`: 20 bytes; `BandEntry`: 14 bytes) are buffered up to `memory_budget_bytes`, sorted by `(partition_id, record)`, and flushed via `SpillWriter` one shard file at a time—holding at most **one open file descriptor** during writes (immune to macOS/Linux `EMFILE`).
- Each shard partition is read back via `SpillReader` and sorted independently in bounded RAM. If extreme key skew causes a single partition to exceed `memory_budget_bytes`, it automatically splits into sorted runs and streams through a k-way min-heap merge.
- Temporary shards live inside `tempfile::TempDir` and clean up automatically on drop. Decisions match full in-memory execution **100% identically**.

---

### 4. Tier 3 — Semantic Deduplication & D4 Weighting (`corpus-dedup-semantic`)

**What it catches:** Paraphrases, translations, and LLM-generated synthetic near-duplicates whose wording differs completely (escaping Exact and MinHash) while carrying nearly identical meaning in embedding space.

**How it works:**
1. **L2 Normalization (`vector.rs`)**: Validates uniform dimensionality, finite coordinates, and non-zero norms, scaling every embedding to unit length so cosine similarity reduces to an 8-wide SIMD-friendly `f32` dot product (`dot_f32_8wide`). Documents with `embedding: None` pass through safely as unique singletons.
2. **Spherical K-Means++ Partitioning (`kmeans.rs`)**: Deterministically clusters normalized embeddings into \(K\) macro-clusters (rule of thumb \(K \approx \sqrt{N}\); supports exact Lloyd and Mini-Batch modes) to prune cross-topic comparisons and avoid \(O(N^2)\) full-corpus dot products.
3. **Intra-Cluster Pairwise Cosine Deduplication (`deduplicator.rs`)**: Processes each K-Means macro-cluster in parallel via Rayon. Members are ordered by `WinnerPolicy` (breaking policy ties via `CentroidTieBreak::CloserToCentroid` or `FartherFromCentroid`, then lowest `DocId`) and greedily deduplicated against surviving representatives with cosine similarity `>= cosine_threshold` (default `0.92`)—naturally non-transitive with zero \(c \times c\) matrix allocation.
4. **D4 Cluster-Density Reweighting (`d4.rs`)**: Assigns each surviving representative `d4_weight = cluster_size^(-alpha)` in `(0.0, 1.0]` (`0.0` for duplicates), down-weighting crowded regions of embedding space while preserving rare/diverse topics at weight `1.0` for downstream training DataLoaders.
- References: [SemDeDup (Abbas et al., 2023)](https://arxiv.org/abs/2303.09540), [D4 (Tirumala et al., NeurIPS 2023)](https://arxiv.org/abs/2308.12284).

---

## Multi-Tier Pipeline Presets (`DedupPipeline`)

Because the three tiers differ dramatically in compute cost and prerequisites (Exact & Fuzzy are pure CPU text-only; Semantic requires upstream GPU embeddings), `PipelineConfig` provides named presets for real-world workloads:

| Preset | Active Funnel | Best For |
|---|---|---|
| `PipelineConfig::exact_and_fuzzy()` | `Exact -> Fuzzy` | Large-scale pure-CPU web/pretraining corpora without embeddings (Common Crawl, FineWeb, DCLM) |
| `PipelineConfig::exact_and_semantic()` | `Exact -> Semantic` | SFT, QA, instruction, and synthetic datasets with embeddings where texts are short or heavily paraphrased |
| `PipelineConfig::full()` *(default)* | `Exact -> Fuzzy -> Semantic` | High-value long-document curation or mid-training / annealing corpora that carry embeddings |
| `PipelineConfig::exact_only()` | `Exact` | Ultra-low-latency ingestion or code/math sets requiring zero fuzzy false positives |
| `PipelineConfig::semantic_only()` | `Semantic` | Corpora already lexically deduplicated upstream needing SemDeDup + D4 diversity weights |

When multiple tiers run in sequence, `DedupPipeline` canonically resolves cross-tier `duplicate_of` chains so every duplicate points directly to its **final surviving representative** and shares one unified `cluster_id`, while preserving the earliest `DedupTier` (`Exact > Fuzzy > Semantic`) that flagged it.

---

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

---

## Workspace Crates

| Crate | Purpose |
|---|---|
| `corpus-dedup-core` | Core domain models (`DocId`, `DocMeta`, `DocRecord`, `DedupDecision`), `WinnerPolicy` + built-in policies, `Deduplicator` trait, shared `SplitMix64` / cluster utilities, and NVMe `ExternalBucketSorter` (`SpillReader` / `SpillWriter`) |
| `corpus-dedup-exact` | Tier 1 128-bit exact deduplication (`XXH3-128` / `BLAKE3`, `decontam-norm` normalization, out-of-core spill) |
| `corpus-dedup-fuzzy` | Tier 2 shingling, `MinHashSketcher` (`MersenneMinHasher` & `OphMinHasher`), LSH banding + S-curve solver, star-graph emitter, `SerialDsu` / lock-free `ParallelDsu`, and non-transitive rescue |
| `corpus-dedup-semantic` | Tier 3 SIMD spherical K-Means++, intra-cluster cosine deduplication, and D4 weights |
| `corpus-dedup-arrow` | Standalone Apache Arrow v59 zero-copy `RecordBatchDeduplicator` (zero Parquet deps; supports `Utf8`/`LargeUtf8`/`Utf8View`, `FixedSizeList(Float32)`, and `Arc::clone` pass-through) |
| `corpus-dedup-rs` | Facade crate, multi-tier `DedupPipeline` + presets, and `corpus-dedup` JSONL CLI |

---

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

Column names are fully configurable (only the text or embedding column is required; ID and quality columns are optional):

```rust
use corpus_dedup_arrow::{ArrowConfig, ArrowDeduplicator, RecordBatchDeduplicator};
use corpus_dedup_rs::{DedupPipeline, HighestQuality, PipelineConfig};

let pipeline = DedupPipeline::new(PipelineConfig::full(), HighestQuality)?;
let config = ArrowConfig::for_text_column("content")
    .with_doc_id_column("id")          // optional; defaults to row index 0..N
    .with_quality_column("edu_score")  // optional
    .with_embedding_column("vec");     // optional FixedSizeList(Float32)

let op = ArrowDeduplicator::new(pipeline, config);
let tagged_batch = op.deduplicate_batch(&input_batch)?; // input columns retained via Arc::clone
```

### CLI (`corpus-dedup`)

```bash
# Exact + Fuzzy text corpus deduplication with OPH and bounded-RAM NVMe spill
corpus-dedup run --preset exact-fuzzy -i corpus.jsonl -o tagged.jsonl \
  --policy highest-quality --quality-field quality --oph \
  --spill-dir /tmp/dedup-spill --memory-budget-mb 512

# Exact + Semantic for SFT / synthetic datasets with embeddings (stdin -> stdout)
cat sft.jsonl | corpus-dedup run --preset exact-semantic \
  --embedding-field embedding --cosine-threshold 0.92 --clusters 64 --stats-json
```

## License

MIT
