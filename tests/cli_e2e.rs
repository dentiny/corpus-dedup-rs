//! End-to-end binary CLI integration tests for `corpus-dedup`.

use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

use serde_json::Value;

const BIN: &str = env!("CARGO_BIN_EXE_corpus-dedup");

fn parse_jsonl(raw: &str) -> Vec<Value> {
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid output JSONL line"))
        .collect()
}

#[test]
fn cli_exact_preserves_original_fields_elects_highest_quality_and_emits_stats() {
    let dir = tempfile::tempdir().expect("tempdir");
    let input_path = dir.path().join("in.jsonl");
    let output_path = dir.path().join("out.jsonl");

    let input = concat!(
        r#"{"doc_id": 10, "text": "Hello, WORLD!!", "quality": 0.3, "source": "cc"}"#,
        "\n",
        r#"{"doc_id": 20, "text": "  hello   world ", "quality": 0.95, "source": "wiki"}"#,
        "\n",
        r#"{"doc_id": 30, "text": "Completely distinct document.", "quality": 0.5, "source": "book"}"#,
        "\n",
    );
    fs::write(&input_path, input).expect("write input");

    let out = Command::new(BIN)
        .args([
            "exact",
            "--input",
            input_path.to_str().unwrap(),
            "--output",
            output_path.to_str().unwrap(),
            "--id-field",
            "doc_id",
            "--quality-field",
            "quality",
            "--policy",
            "highest-quality",
            "--stats-json",
        ])
        .output()
        .expect("run corpus-dedup exact");

    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let rows = parse_jsonl(&fs::read_to_string(&output_path).expect("read output"));
    assert_eq!(rows.len(), 3);
    // Original columns preserved verbatim.
    assert_eq!(rows[0]["source"], "cc");
    assert_eq!(rows[0]["dedup_is_duplicate"], true);
    assert_eq!(rows[0]["dedup_tier"], "exact");
    assert_eq!(rows[0]["duplicate_of"], 20);
    assert_eq!(rows[0]["dedup_cluster_id"], 20);

    assert_eq!(rows[1]["source"], "wiki");
    assert_eq!(rows[1]["dedup_is_duplicate"], false);
    assert!(rows[1]["dedup_tier"].is_null());

    assert_eq!(rows[2]["dedup_is_duplicate"], false);

    // Stderr carries structured JSON summary stats.
    let stats: Value = serde_json::from_slice(&out.stderr).expect("valid stats json");
    assert_eq!(stats["total_docs"], 3);
    assert_eq!(stats["kept_docs"], 2);
    assert_eq!(stats["exact_duplicates"], 1);
}

#[test]
fn cli_fuzzy_supports_oph_and_out_of_core_spill() {
    let dir = tempfile::tempdir().expect("tempdir");
    let input_path = dir.path().join("fuzzy.jsonl");
    let spill_dir = dir.path().join("spill");

    let doc1 = "Apache Arrow provides a language independent columnar memory format for flat \
                and hierarchical data organized for efficient analytic operations on modern \
                CPUs and GPUs across distributed engines and storage layers.";
    let doc2 = "Apache Arrow provides a language independent columnar memory format for flat \
                and hierarchical data organized for efficient analytic operations on modern \
                CPUs and GPUs across distributed engines and query layers.";
    let doc3 = "Sourdough bread requires flour water salt wild yeast starter and hot oven.";

    let input = format!(
        "{}\n{}\n{}\n",
        serde_json::json!({"text": doc1}),
        serde_json::json!({"text": doc2}),
        serde_json::json!({"text": doc3}),
    );
    fs::write(&input_path, input).expect("write fuzzy input");

    let out = Command::new(BIN)
        .args([
            "fuzzy",
            "-i",
            input_path.to_str().unwrap(),
            "--shingle-size",
            "3",
            "--bands",
            "26",
            "--rows",
            "10",
            "--oph",
            "--spill-dir",
            spill_dir.to_str().unwrap(),
            "--memory-budget-mb",
            "1",
        ])
        .output()
        .expect("run corpus-dedup fuzzy");

    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rows = parse_jsonl(&String::from_utf8_lossy(&out.stdout));
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0]["dedup_is_duplicate"], false);
    assert_eq!(rows[1]["dedup_is_duplicate"], true);
    assert_eq!(rows[1]["dedup_tier"], "fuzzy");
    assert_eq!(rows[2]["dedup_is_duplicate"], false);
}

#[test]
fn cli_semantic_and_run_full_pipeline_work_over_stdin_stdout() {
    let payload = concat!(
        r#"{"text": "Apache Arrow columnar format enables fast analytics across modern CPUs and GPUs.", "embedding": [1.0, 0.01, 0.0, 0.0]}"#,
        "\n",
        r#"{"text": "apache arrow columnar format enables fast analytics across modern cpus and gpus", "embedding": [1.0, 0.01, 0.0, 0.0]}"#,
        "\n",
        r#"{"text": "In memory columnar interchange buffers speed up distributed analytic queries.", "embedding": [1.0, 0.02, 0.0, 0.0]}"#,
        "\n",
        r#"{"text": "Baking sourdough bread requires flour water salt starter and fermentation.", "embedding": [0.0, 0.0, 1.0, 0.0]}"#,
        "\n",
    );

    // Test `corpus-dedup run --preset exact-semantic` over stdin -> stdout.
    let mut child = Command::new(BIN)
        .args([
            "run",
            "--preset",
            "exact-semantic",
            "--clusters",
            "2",
            "--cosine-threshold",
            "0.92",
            "--stats-json",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn corpus-dedup run");

    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(payload.as_bytes())
        .expect("write stdin");
    let out = child.wait_with_output().expect("wait output");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let rows = parse_jsonl(&String::from_utf8_lossy(&out.stdout));
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0]["dedup_is_duplicate"], false);
    assert_eq!(rows[1]["dedup_is_duplicate"], true);
    assert_eq!(rows[1]["dedup_tier"], "exact");
    assert_eq!(rows[2]["dedup_is_duplicate"], true);
    assert_eq!(rows[2]["dedup_tier"], "semantic");
    assert_eq!(rows[2]["dedup_d4_weight"], 0.0);
    assert_eq!(rows[3]["dedup_is_duplicate"], false);
    assert_eq!(rows[3]["dedup_d4_weight"], 1.0);

    let stats: Value = serde_json::from_slice(&out.stderr).expect("stats json");
    assert_eq!(stats["exact_duplicates"], 1);
    assert_eq!(stats["fuzzy_duplicates"], 0);
    assert_eq!(stats["semantic_duplicates"], 1);
    assert_eq!(stats["kept_docs"], 2);

    // Test standalone `semantic` subcommand.
    let mut sem_child = Command::new(BIN)
        .args(["semantic", "--clusters", "2", "--cosine-threshold", "0.92"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn corpus-dedup semantic");
    sem_child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(payload.as_bytes())
        .expect("write stdin");
    let sem_out = sem_child.wait_with_output().expect("wait semantic");
    assert!(sem_out.status.success());
    let sem_rows = parse_jsonl(&String::from_utf8_lossy(&sem_out.stdout));
    assert_eq!(sem_rows.len(), 4);
    assert_eq!(sem_rows[1]["dedup_tier"], "semantic");
    assert_eq!(sem_rows[2]["dedup_tier"], "semantic");
}

#[test]
fn cli_fails_closed_with_nonzero_exit_on_malformed_jsonl() {
    let mut child = Command::new(BIN)
        .args(["exact"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn corpus-dedup exact");

    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(b"{not valid json}\n")
        .expect("write bad json");
    let out = child.wait_with_output().expect("wait output");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("error:"));
}
