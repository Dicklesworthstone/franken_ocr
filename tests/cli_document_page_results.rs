//! Recovery records from the normal document CLI. No model is needed to
//! exercise source selection, skip reporting, reruns and artifact ownership.

use std::fs;
use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Output};

use serde_json::Value;

fn run(book: &Path, records: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_focr"))
        .arg("ocr")
        .arg(book)
        .arg("--page-results")
        .arg(records)
        .args(extra)
        .env("FOCR_NO_RESIDENT", "1")
        .env_remove("FOCR_TEST_FORCE_ERROR")
        .output()
        .expect("run focr")
}

#[test]
fn skipped_document_pages_survive_failure_and_a_torn_tail() {
    let root = std::env::temp_dir().join(format!("focr-doc-results-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let book = root.join("book");
    fs::create_dir_all(&book).unwrap();
    for name in ["a.png", "b.png", "c.png"] {
        fs::write(book.join(name), b"broken PNG").unwrap();
    }
    let file = root.join("pages.ndjson");

    let result = run(&book, &file, &["--pages", "1,3"]);
    assert!(!result.status.success());
    let original = fs::read_to_string(&file).unwrap();
    let rows: Vec<Value> = original
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(rows.len(), 4, "{original}");
    assert_eq!(rows[0]["event"], "start");
    assert_eq!(rows[0]["selected"], 2);
    assert_eq!(rows[0]["source_pages"], 3);
    assert_eq!(rows[1]["source_page"], 1);
    assert_eq!(rows[2]["source_page"], 3);
    assert!(rows[1..3].iter().all(|row| row["status"] == "skipped"));

    assert_eq!(rows[3]["outcome"], "failed");
    fs::OpenOptions::new()
        .append(true)
        .open(&file)
        .unwrap()
        .write_all(b"{\"torn\":")
        .unwrap();
    assert!(!run(&book, &file, &["--pages", "3"]).status.success());
    let resumed = fs::read_to_string(&file).unwrap();
    assert!(resumed.starts_with(&original));
    let rows: Vec<Value> = resumed
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(rows.len(), 7);
    assert_eq!(rows[4]["event"], "start");
    assert_eq!(rows[5]["source_page"], 3);

    let artifact = root.join("existing-file");
    fs::write(&artifact, b"existing content").unwrap();
    assert_eq!(run(&book, &artifact, &[]).status.code(), Some(2));
    assert_eq!(fs::read(&artifact).unwrap(), b"existing content");
    assert_eq!(
        run(&book, &file, &["-o", file.to_str().unwrap()])
            .status
            .code(),
        Some(2)
    );
    assert_eq!(fs::read_to_string(&file).unwrap(), resumed);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn recover_pages_isolates_runs_and_enriches_provisional_bodies() {
    let root = std::env::temp_dir().join(format!("focr-recover-pages-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let path = root.join("pages.ndjson");
    let head = serde_json::json!({"format":"focr.page-results.v1","event":"start","source":"book.pdf","source_pages":5, "selected":2,"mode":"multi_page"});
    let line = |value: Value| format!("{value}\n");
    let mut stream = line(head.clone());
    stream += &line(
        serde_json::json!({"event":"page","status":"decoded","run_index":1,"source_page":null,"raw":"raw first"}),
    );
    stream += &line(
        serde_json::json!({"event":"page","status":"decoded","run_index":2,"source_page":null,"raw":"raw second"}),
    );
    stream += &line(
        serde_json::json!({"event":"page","status":"mapped","run_index":1,"source_page":2,"markdown":"# First","raw":"raw first","layout":[]}),
    );
    stream += &line(
        serde_json::json!({"event":"page","status":"mapped","run_index":2,"source_page":5,"markdown":"Second","raw":"raw second","layout":[]}),
    );
    stream += &line(serde_json::json!({"event":"end","outcome":"completed","exit_code":0}));
    stream += &line(head.clone());
    stream += &line(
        serde_json::json!({"event":"page","status":"decoded","source_page":3,"half":"left","input_index":1,"markdown":"survived","raw":"survived","layout":[{"label":"text"}]}),
    );
    stream += &line(
        serde_json::json!({"event":"page","status":"skipped","source_page":4,"error_kind":"input_decode","message":"unreadable"}),
    );
    stream += &line(head);
    stream.push_str("{\"event\":");
    fs::write(&path, &stream).unwrap();
    let recover = |extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_focr"))
            .arg("recover-pages")
            .arg(&path)
            .args(extra)
            .output()
            .unwrap()
    };
    let out = recover(&["--json"]);
    assert!(out.status.success(), "{:?}", out.stderr);
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(doc["run"], 2);
    assert_eq!(doc["outcome"], "unfinished");
    assert_eq!(doc["markdown"], "survived");
    assert_eq!(doc["pages"][0]["half"], "left");
    assert_eq!(doc["skipped"][0]["source_page"], 4);
    let out = recover(&["--run", "1"]);
    assert!(out.status.success());
    assert_eq!(out.stdout, b"# First\n\nSecond\n");
    assert!(!recover(&["--run", "0"]).status.success());
    assert!(!recover(&["-o", path.to_str().unwrap()]).status.success());
    assert_eq!(fs::read_to_string(&path).unwrap(), stream);
    fs::write(&path, format!("{stream}\n")).unwrap();
    assert!(
        !recover(&[]).status.success(),
        "an interior malformed record must not be silently skipped"
    );
    fs::remove_dir_all(root).unwrap();
}
