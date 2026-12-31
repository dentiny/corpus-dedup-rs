//! Release benchmark suite for `corpus-dedup-rs`.
//!
//! Run with:
//! ```bash
//! cargo run --release --example bench
//! ```

use std::hint::black_box;
use std::time::Instant;

use corpus_dedup_rs::{
    CandidateEdge, Deduplicator, DocId, DocMeta, DocRecord, ExactConfig, ExactDeduplicator,
    FuzzyConfig, FuzzyDeduplicator, HashAlgorithm, HighestQuality, LowestId, MinHashAlgorithm,
    MinHashConfig, MinHasher, NormalizationMode, ParallelDsu, SemanticConfig, SemanticDeduplicator,
    SerialDsu, ShingleMode, SpillConfig,
};
use rayon::prelude::*;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn generate_corpus(num_docs: usize, words_per_doc: usize, dup_clusters: usize) -> Vec<String> {
    let vocab: Vec<String> = (0..4_096).map(|i| format!("tok{i:04}")).collect();
    let mut rng = 0xCAFE_BABE_1234_5678_u64;

    let mut templates = Vec::with_capacity(dup_clusters);
    for _ in 0..dup_clusters {
        let mut words = Vec::with_capacity(words_per_doc);
        for _ in 0..words_per_doc {
            let idx = (splitmix64(&mut rng) as usize) % vocab.len();
            words.push(vocab[idx].as_str());
        }
        templates.push(words.join(" "));
    }

    let mut docs = Vec::with_capacity(num_docs);
    for i in 0..num_docs {
        if i % 5 == 0 && !templates.is_empty() {
            // Near-duplicate with a small perturbed suffix.
            let base = &templates[i % dup_clusters];
            docs.push(format!("{base} variant_{}", i % 17));
        } else {
            let mut words = Vec::with_capacity(words_per_doc);
            for _ in 0..words_per_doc {
                let idx = (splitmix64(&mut rng) as usize) % vocab.len();
                words.push(vocab[idx].as_str());
            }
            docs.push(words.join(" "));
        }
    }
    docs
}

fn total_mib(texts: &[String]) -> f64 {
    let bytes: usize = texts.iter().map(String::len).sum();
    bytes as f64 / (1024.0 * 1024.0)
}

fn bench_exact(texts: &[String]) {
    let docs: Vec<DocRecord<'_>> = texts
        .iter()
        .enumerate()
        .map(|(i, t)| DocRecord::from_text(DocId(i as u64), t))
        .collect();
    let mib = total_mib(texts);

    println!(
        "=== 1. Tier 1 Exact Dedup ({} docs, {:.2} MiB) ===",
        docs.len(),
        mib
    );
    for (label, cfg) in [
        (
            "XXH3-128 Raw (1T)",
            ExactConfig::new()
                .with_hash_algorithm(HashAlgorithm::Xxh3_128)
                .with_normalization(NormalizationMode::Raw)
                .with_parallel_threshold(usize::MAX),
        ),
        (
            "XXH3-128 Raw (Rayon)",
            ExactConfig::new()
                .with_hash_algorithm(HashAlgorithm::Xxh3_128)
                .with_normalization(NormalizationMode::Raw)
                .with_parallel_threshold(1),
        ),
        (
            "XXH3-128 Normalized (Rayon)",
            ExactConfig::new()
                .with_hash_algorithm(HashAlgorithm::Xxh3_128)
                .with_normalization(NormalizationMode::Normalized)
                .with_parallel_threshold(1),
        ),
        (
            "BLAKE3 Normalized (Rayon)",
            ExactConfig::new()
                .with_hash_algorithm(HashAlgorithm::Blake3)
                .with_normalization(NormalizationMode::Normalized)
                .with_parallel_threshold(1),
        ),
    ] {
        let dedup = ExactDeduplicator::new(cfg, LowestId);
        let t0 = Instant::now();
        let out = dedup.deduplicate(&docs).expect("exact bench");
        let secs = t0.elapsed().as_secs_f64();
        let dups = out.iter().filter(|d| d.is_duplicate).count();
        println!(
            "  {label:<30} {:>7.2} ms | {:>8.1} MiB/s | {:>9.0} docs/s | dups={dups}",
            secs * 1_000.0,
            mib / secs,
            docs.len() as f64 / secs,
        );
    }
    println!();
}

fn bench_minhash(label: &str, texts: &[String]) {
    let mib = total_mib(texts);
    println!(
        "=== 2. MinHash Sketching [{label}] ({} docs, {:.2} MiB, K=260, 5-gram) ===",
        texts.len(),
        mib
    );

    let univ_hasher = MinHasher::new(
        MinHashConfig::new()
            .with_num_hashes(260)
            .with_shingle_mode(ShingleMode::WordNgram(5))
            .with_algorithm(MinHashAlgorithm::Universal),
    )
    .expect("universal");
    let oph_hasher = MinHasher::new(
        MinHashConfig::new()
            .with_num_hashes(260)
            .with_shingle_mode(ShingleMode::WordNgram(5))
            .with_algorithm(MinHashAlgorithm::OnePermutation),
    )
    .expect("oph");

    let t0 = Instant::now();
    let mut checksum = 0_u64;
    for t in texts {
        if let Some(sig) = univ_hasher.sketch_text(t) {
            checksum ^= sig.as_slice()[0];
        }
    }
    let univ_1t = t0.elapsed().as_secs_f64();
    black_box(checksum);

    let t0 = Instant::now();
    let par_xor: u64 = texts
        .par_iter()
        .filter_map(|t| univ_hasher.sketch_text(t).map(|s| s.as_slice()[0]))
        .reduce(|| 0, |a, b| a ^ b);
    let univ_par = t0.elapsed().as_secs_f64();
    black_box(par_xor);

    let t0 = Instant::now();
    let mut oph_xor = 0_u64;
    for t in texts {
        if let Some(sig) = oph_hasher.sketch_text(t) {
            oph_xor ^= sig.as_slice()[0];
        }
    }
    let oph_1t = t0.elapsed().as_secs_f64();
    black_box(oph_xor);

    let t0 = Instant::now();
    let oph_par_xor: u64 = texts
        .par_iter()
        .filter_map(|t| oph_hasher.sketch_text(t).map(|s| s.as_slice()[0]))
        .reduce(|| 0, |a, b| a ^ b);
    let oph_par = t0.elapsed().as_secs_f64();
    black_box(oph_par_xor);

    println!(
        "  {:<30} {:>7.2} ms | {:>8.1} MiB/s | {:>9.0} docs/s",
        "Mersenne 8-wide (1T)",
        univ_1t * 1_000.0,
        mib / univ_1t,
        texts.len() as f64 / univ_1t
    );
    println!(
        "  {:<30} {:>7.2} ms | {:>8.1} MiB/s | {:>9.0} docs/s ({:.2}x vs 1T)",
        "Mersenne 8-wide (Rayon)",
        univ_par * 1_000.0,
        mib / univ_par,
        texts.len() as f64 / univ_par,
        univ_1t / univ_par
    );
    println!(
        "  {:<30} {:>7.2} ms | {:>8.1} MiB/s | {:>9.0} docs/s ({:.2}x vs Universal 1T)",
        "OPH + Densification (1T)",
        oph_1t * 1_000.0,
        mib / oph_1t,
        texts.len() as f64 / oph_1t,
        univ_1t / oph_1t
    );
    println!(
        "  {:<30} {:>7.2} ms | {:>8.1} MiB/s | {:>9.0} docs/s ({:.2}x vs Universal Rayon)",
        "OPH + Densification (Rayon)",
        oph_par * 1_000.0,
        mib / oph_par,
        texts.len() as f64 / oph_par,
        univ_par / oph_par
    );
    println!();
}

fn bench_dsu() {
    const N: usize = 500_000;
    const E: usize = 1_000_000;
    let mut rng = 0x1234_5678_9ABC_DEF0_u64;
    let mut edges = Vec::with_capacity(E);
    for _ in 0..E {
        let a = (splitmix64(&mut rng) as usize % N) as u32;
        let b = (splitmix64(&mut rng) as usize % N) as u32;
        edges.push(CandidateEdge::new(a, b));
    }

    println!("=== 3. Union-Find Connected Components ({N} nodes, {E} edges) ===");

    let t0 = Instant::now();
    let mut serial = SerialDsu::new(N).expect("serial dsu");
    for edge in &edges {
        serial.union(edge.u, edge.v);
    }
    let serial_roots = serial.into_components();
    let serial_secs = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let parallel = ParallelDsu::new(N).expect("parallel dsu");
    parallel.union_edges_par(&edges);
    let par_roots = parallel.into_components();
    let par_secs = t0.elapsed().as_secs_f64();

    let count_comps = |roots: &[u32]| {
        let mut seen = vec![false; N];
        let mut total = 0_usize;
        for &r in roots {
            let slot = &mut seen[r as usize];
            if !*slot {
                *slot = true;
                total += 1;
            }
        }
        total
    };
    let c_ser = count_comps(&serial_roots);
    let c_par = count_comps(&par_roots);
    assert_eq!(
        c_ser, c_par,
        "serial and parallel DSU component count mismatch"
    );

    println!(
        "  {:<30} {:>7.2} ms | {:>8.2} M edges/s | components={c_ser}",
        "SerialDsu (1T)",
        serial_secs * 1_000.0,
        (E as f64 / 1e6) / serial_secs
    );
    println!(
        "  {:<30} {:>7.2} ms | {:>8.2} M edges/s | components={c_par} ({:.2}x vs 1T)",
        "ParallelDsu Lock-Free (Rayon)",
        par_secs * 1_000.0,
        (E as f64 / 1e6) / par_secs,
        serial_secs / par_secs
    );
    println!();
}

fn bench_fuzzy_in_memory_vs_spill(texts: &[String]) {
    let docs: Vec<DocRecord<'_>> = texts
        .iter()
        .enumerate()
        .map(|(i, t)| {
            DocRecord::from_text(DocId(i as u64), t).with_quality_score((i % 10) as f32 * 0.1)
        })
        .collect();
    let mib = total_mib(texts);
    let spill_dir = tempfile::tempdir().expect("temp spill dir");

    println!(
        "=== 4. End-to-End Fuzzy Dedup: In-Memory vs Out-of-Core Spill ({} docs, {:.2} MiB) ===",
        docs.len(),
        mib
    );

    let mem_cfg = FuzzyConfig::new().with_minhash(
        MinHashConfig::new()
            .with_algorithm(MinHashAlgorithm::OnePermutation)
            .with_shingle_mode(ShingleMode::WordNgram(5)),
    );
    let spill_cfg = mem_cfg.clone().with_spill(
        SpillConfig::with_memory_budget_mb(4)
            .with_num_partitions(32)
            .with_spill_dir(spill_dir.path()),
    );

    let mem_dedup = FuzzyDeduplicator::new(mem_cfg, HighestQuality).expect("mem fuzzy");
    let spill_dedup = FuzzyDeduplicator::new(spill_cfg, HighestQuality).expect("spill fuzzy");

    let t0 = Instant::now();
    let mem_out = mem_dedup.deduplicate(&docs).expect("mem run");
    let mem_secs = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let spill_out = spill_dedup.deduplicate(&docs).expect("spill run");
    let spill_secs = t0.elapsed().as_secs_f64();

    assert_eq!(
        mem_out, spill_out,
        "out-of-core spill decisions must match in-memory decisions identically"
    );
    let dups = mem_out.iter().filter(|d| d.is_duplicate).count();
    println!(
        "  {:<30} {:>7.2} ms | {:>8.1} MiB/s | dups={dups}",
        "Fuzzy OPH In-Memory (Rayon)",
        mem_secs * 1_000.0,
        mib / mem_secs
    );
    println!(
        "  {:<30} {:>7.2} ms | {:>8.1} MiB/s | dups={dups} (4 MiB spill budget, 100% match)",
        "Fuzzy OPH Out-of-Core (4 MiB)",
        spill_secs * 1_000.0,
        mib / spill_secs
    );
    println!();
}

fn bench_semantic() {
    const N: usize = 5_000;
    const DIM: usize = 256;
    const K: usize = 64;

    let mut rng = 0x5EED_F00D_u64;
    let mut centers = vec![vec![0.0_f32; DIM]; K];
    for center in &mut centers {
        for x in center.iter_mut() {
            *x = ((splitmix64(&mut rng) >> 40) as f32 / (1_u64 << 24) as f32) - 0.5;
        }
    }

    let mut embs = Vec::with_capacity(N);
    for i in 0..N {
        let base = &centers[i % K];
        let noise = if i % 4 == 0 { 0.01_f32 } else { 0.25_f32 };
        let v: Vec<f32> = base
            .iter()
            .map(|&c| {
                let jitter = ((splitmix64(&mut rng) >> 40) as f32 / (1_u64 << 24) as f32) - 0.5;
                c + noise * jitter
            })
            .collect();
        embs.push(v);
    }

    let docs: Vec<DocRecord<'_>> = embs
        .iter()
        .enumerate()
        .map(|(i, e)| {
            DocRecord::from_embedding(
                DocMeta::new(DocId(i as u64), 512).with_quality_score((i % 10) as f32 * 0.1),
                e,
            )
        })
        .collect();

    println!("=== 5. Tier 3 Semantic Dedup ({N} docs, dim={DIM}, K={K}, threshold=0.92) ===");
    let cfg = SemanticConfig::new()
        .with_num_clusters(K)
        .with_cosine_threshold(0.92)
        .with_max_kmeans_iters(15);
    let dedup = SemanticDeduplicator::new(cfg, HighestQuality).expect("semantic");

    let t0 = Instant::now();
    let out = dedup.deduplicate(&docs).expect("semantic bench");
    let secs = t0.elapsed().as_secs_f64();
    let dups = out.iter().filter(|d| d.is_duplicate).count();
    println!(
        "  {:<30} {:>7.2} ms | {:>9.0} docs/s | dups={dups}",
        "Spherical K-Means + Cosine",
        secs * 1_000.0,
        N as f64 / secs
    );
    println!();
}

fn main() {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    println!(
        "corpus-dedup-rs benchmark | arch={} os={} logical_cpus={}\n",
        std::env::consts::ARCH,
        std::env::consts::OS,
        threads
    );

    let medium_corpus = generate_corpus(10_000, 200, 200);
    let long_corpus = generate_corpus(1_000, 2_000, 50);

    bench_exact(&medium_corpus);
    bench_minhash("medium ~1.6 KB/doc", &medium_corpus);
    bench_minhash("long ~16 KB/doc", &long_corpus);
    bench_dsu();
    bench_fuzzy_in_memory_vs_spill(&medium_corpus);
    bench_semantic();
}
