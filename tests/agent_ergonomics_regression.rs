//! `agent_ergonomics_regression` — the pinning tests for the bd-wp8.7 audit
//! (G5: the agent is the primary user; every applied change ships a
//! regression test that fails if reverted).
//!
//! The audited surfaces, scores, and citations live in
//! `docs/ergonomics/AUDIT.md`. Each test here pins ONE applied change from
//! the audit's required set:
//!
//!  - the `robot triage` MEGA-COMMAND (quick_ref + health + recommendations
//!    + commands + exit codes in one round-trip, Axiom 0);
//!  - the self-describing contract surface (`robot schema` — an agent reads
//!    the contract from the tool, never an out-of-band doc);
//!  - `--json`/structured output on read-side commands with a PURE stdout
//!    (Axiom 4/8: `focr X --json | jq` works without `grep -v`);
//!  - the actionable ERROR REWRITE (what failed + where it looked + the
//!    exact copy-pasteable command to type next — never bare "see --help");
//!  - the TYPO / intent-inference handler (`--jsno` → "did you mean
//!    '--json'", Levenshtein-1 on the most common wrong invocation);
//!  - no-results-is-success (`runs` on empty history = exit 0, Axiom 5).

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn hermetic_home() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("focr_ergo_home_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// A store path no other invocation uses. The in-file tests run in parallel,
/// and the clock alone does not keep them apart: macOS reports whole
/// microseconds. The serial does, and the clock keeps a reused pid from
/// finding an old file.
fn fresh_store(home: &Path) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let serial = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    home.join(format!(
        "runs_{}_{serial}.db",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default()
    ))
}

fn focr_command(args: &[&str], home: &Path, store: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_focr"));
    command
        .args(args)
        .env_remove("FOCR_MODEL_PATH")
        .env_remove("FOCR_MODEL_DIR")
        .env("FOCR_RUN_STORE", store)
        .env("HOME", home)
        .env("LOCALAPPDATA", home)
        .env("USERPROFILE", home);
    command
}

fn run_focr(args: &[&str]) -> Output {
    let home = hermetic_home();
    focr_command(args, &home, &fresh_store(&home))
        .output()
        .expect("spawn focr")
}

fn emit(case: &str, ok: bool, fields: &str) {
    eprintln!(
        r#"{{"schema_version":1,"test":"agent_ergonomics_regression","case":"{case}","event":"result","result":"{}"{}{fields}}}"#,
        if ok { "pass" } else { "fail" },
        if fields.is_empty() { "" } else { "," },
    );
}

/// The mega-command: ONE round-trip carries quick_ref + health +
/// state-aware recommendations + command templates + the exit-code
/// dictionary, on a pure-JSON stdout.
#[test]
fn robot_triage_is_a_one_round_trip_mega_command() {
    let out = run_focr(&["robot", "triage"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let v: serde_json::Value =
        serde_json::from_str(stdout.trim()).expect("triage stdout is ONE pure JSON object");
    let has_all = !v["quick_ref"].is_null()
        && !v["health"].is_null()
        && v["recommendations"]
            .as_array()
            .is_some_and(|r| !r.is_empty())
        && !v["commands"].is_null()
        && v["exit_codes"].as_array().is_some_and(|c| c.len() == 9);
    // State-aware: the hermetic environment has no model. Triage must lead with
    // the compatible default pull while retaining the explicit local/raw path.
    let recommendations = v["recommendations"]
        .as_array()
        .expect("recommendations was checked above");
    let recommends_default_pull = recommendations[0]
        .as_str()
        .is_some_and(|r| r.starts_with("focr pull"));
    let recommends_compatible_source = recommendations
        .iter()
        .filter_map(serde_json::Value::as_str)
        .any(|r| r.starts_with("FOCR_MODEL_PATH="));
    let actionable = recommends_default_pull && recommends_compatible_source;
    let ok = out.status.code() == Some(0) && has_all && actionable;
    emit(
        "mega_command",
        ok,
        &format!(
            r#""has_all_sections":{has_all},"recommends_default_pull":{recommends_default_pull},"recommends_compatible_source":{recommends_compatible_source}"#
        ),
    );
    assert!(
        ok,
        "triage payload incomplete or not state-aware:\n{stdout}"
    );
    assert!(
        v.get("input").is_none(),
        "no-input contract remains unchanged"
    );
}

#[test]
fn robot_triage_inspects_small_long_and_over_context_pdfs_without_a_model() {
    use lopdf::{Document, Object, dictionary};
    let home = hermetic_home();
    let root = fresh_store(&home).with_extension("triage");
    std::fs::create_dir_all(&root).expect("triage inputs");
    let before = run_focr(&["robot", "triage"]);
    for count in [3usize, 35, 300] {
        let mut pdf = Document::with_version("1.5");
        let pages = pdf.new_object_id();
        let kids: Vec<Object> = (0..count)
            .map(|_| {
                Object::Reference(pdf.add_object(dictionary! {
                    "Type" => "Page", "Parent" => pages,
                    "MediaBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
                }))
            })
            .collect();
        pdf.objects.insert(
            pages,
            Object::Dictionary(dictionary! {
                "Type" => "Pages", "Count" => count as i64, "Kids" => kids,
            }),
        );
        let catalog = pdf.add_object(dictionary! {"Type" => "Catalog", "Pages" => pages});
        pdf.trailer.set("Root", catalog);
        let path = root.join(format!("book {count}'s.pdf"));
        pdf.save(&path).expect("write metadata-only PDF");
        let bytes_before = std::fs::read(&path).unwrap();
        let out = run_focr(&["robot", "triage", path.to_str().unwrap()]);
        let value: serde_json::Value = serde_json::from_slice(&out.stdout)
            .unwrap_or_else(|_| panic!("triage must emit one JSON object: {out:?}"));
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        assert_eq!(value["input"]["kind"], "pdf");
        assert_eq!(value["input"]["pages"], count);
        assert_eq!(value["input"]["pixels_decoded"], false);
        assert_eq!(
            value["input"]["v1_context"]["exceeds_context_estimate"],
            count > 29
        );
        assert_eq!(
            value["input"]["v1_context"]["visual_tokens_exceed_context"],
            count == 300
        );
        if count > 10 {
            assert_eq!(value["recommendations"][0], "focr pull unlimited-ocr-2");
            assert_eq!(value["input"]["recommended_model_ready"], false);
            assert_eq!(value["input"]["ocr_argv"][3], "unlimited-ocr-2");
            assert_eq!(value["input"]["ocr_argv"][4], "--multi-page");
        } else {
            assert!(value["input"].get("recommended_model").is_none());
        }
        assert_eq!(
            std::fs::read(&path).unwrap(),
            bytes_before,
            "input is read-only"
        );
        emit("input_triage_pdf", true, &format!(r#""pages":{count}"#));
    }
    let after = run_focr(&["robot", "triage"]);
    assert_eq!(
        before.stdout, after.stdout,
        "input triage changes no health state"
    );
}

#[test]
fn robot_triage_invalid_input_is_a_structured_decode_error() {
    let home = hermetic_home();
    let path = fresh_store(&home).with_extension("png");
    std::fs::write(&path, b"not an image").expect("invalid image fixture");
    let out = run_focr(&["robot", "triage", path.to_str().unwrap()]);
    let value: serde_json::Value = serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|_| panic!("expected one robot error: {out:?}"));
    assert_eq!(out.status.code(), Some(4));
    assert_eq!(value["event"], "run_error");
    assert_eq!(value["code"], 4);
    assert!(
        !path.with_extension("db").exists(),
        "triage creates no run store"
    );
    emit("input_triage_invalid", true, "");
}

/// The self-describing contract: `robot schema` emits the versioned event +
/// exit-code contract from the TOOL itself.
#[test]
fn robot_schema_is_self_describing() {
    let out = run_focr(&["robot", "schema"]);
    let v: serde_json::Value = serde_json::from_str(String::from_utf8_lossy(&out.stdout).trim())
        .expect("schema stdout is pure JSON");
    let ok = out.status.code() == Some(0)
        && v["schema_version"].as_i64() == Some(1)
        && v["events"].as_array().is_some_and(|e| !e.is_empty())
        && v["exit_codes"].as_array().is_some_and(|c| c.len() == 9);
    emit("self_describing_contract", ok, "");
    assert!(ok, "robot schema not self-describing");
}

/// Axiom 4/8: read-side `--json` stdout is PURE data — parseable as-is, no
/// diagnostic lines to strip. (`runs --format json` on a fresh store.)
#[test]
fn read_side_json_stdout_is_pure_data() {
    for args in [&["runs", "--format", "json"][..], &["robot", "health"][..]] {
        let out = run_focr(args);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let parsed = serde_json::from_str::<serde_json::Value>(stdout.trim()).is_ok();
        let ok = out.status.code() == Some(0) && parsed;
        emit(
            "stdout_purity",
            ok,
            &format!(r#""argv":{args:?},"parsed_without_stripping":{parsed}"#),
        );
        assert!(
            ok,
            "{args:?}: stdout not pure JSON (exit {:?}):\n{stdout}\nstderr:\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// Several first runs on a machine with no store yet. Each is its own process
/// with its own connection, because threads in one process do not reach this
/// race. Every one finds a whole store: none fails on `_meta` with no row, or
/// on tables another has just created. The last open reads the finished store,
/// and it refuses anything but one `_meta` row.
#[test]
fn concurrent_first_opens_of_one_store_all_succeed() {
    const ROUNDS: usize = 5;
    const PROCESSES: usize = 8;
    let home = hermetic_home();
    for round in 0..ROUNDS {
        let store = fresh_store(&home);
        let spawn = || {
            focr_command(&["runs", "--format", "json"], &home, &store)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn focr")
        };
        let runs: Vec<_> = (0..PROCESSES).map(|_| spawn()).collect();
        let finished = runs.into_iter().map(|run| run.wait_with_output());
        let outs: Vec<_> = finished.collect::<Result<_, _>>().expect("wait for focr");
        let after = spawn().wait_with_output().expect("wait for focr");
        for out in outs.into_iter().chain([after]) {
            let ok = out.status.success()
                && serde_json::from_slice::<serde_json::Value>(&out.stdout).is_ok();
            emit(
                "concurrent_first_open",
                ok,
                &format!(r#""round":{round},"exit_code":{:?}"#, out.status.code()),
            );
            assert!(
                ok,
                "round {round}: exit {:?}\nstderr:\n{}",
                out.status.code(),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}

/// The error rewrite: a missing model tells the agent WHAT failed, WHERE it
/// looked (the searched directories), and the EXACT command to type next
/// (`focr pull`) — never a bare "see --help".
#[test]
fn model_not_found_error_is_actionable() {
    let img = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/got/sample_text.png");
    let out = run_focr(&["ocr", img.to_str().unwrap()]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let ok = out.status.code() == Some(3)
        && stderr.contains("focr pull")
        && (stderr.contains("searched") || stderr.contains("FOCR_MODEL_PATH"));
    emit(
        "actionable_error",
        ok,
        &format!(
            r#""exit_code":{:?},"has_pull_hint":{},"names_search_context":{}"#,
            out.status.code(),
            stderr.contains("focr pull"),
            stderr.contains("searched") || stderr.contains("FOCR_MODEL_PATH"),
        ),
    );
    assert!(ok, "model-not-found error not actionable:\n{stderr}");
}

/// The typo handler: the most common wrong flag (`--jsno`) gets a
/// did-you-mean pointing at `--json` (Levenshtein-1 intent inference).
#[test]
fn common_flag_typo_gets_did_you_mean() {
    let out = run_focr(&["runs", "--jsno"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let ok = out.status.code() == Some(2) && stderr.contains("--json");
    emit(
        "typo_intent_inference",
        ok,
        &format!(
            r#""exit_code":{:?},"suggests_json":{}"#,
            out.status.code(),
            stderr.contains("--json")
        ),
    );
    assert!(
        ok,
        "--jsno did not suggest --json (usage exit 2 expected):\n{stderr}"
    );
}

/// Axiom 5: no results is SUCCESS — `runs` on an empty store exits 0 with an
/// empty array, never an error an agent has to special-case.
#[test]
fn empty_history_is_success_not_error() {
    let out = run_focr(&["runs", "--format", "json"]);
    let v: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&out.stdout).trim()).expect("runs JSON");
    let ok = out.status.code() == Some(0)
        && v["count"].as_u64() == Some(0)
        && v["runs"].as_array().is_some_and(Vec::is_empty);
    emit("no_results_is_success", ok, "");
    assert!(ok, "empty history must be exit 0 + empty array");
}
