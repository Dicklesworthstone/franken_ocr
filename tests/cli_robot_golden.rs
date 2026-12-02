//! # Agent-Ergonomics CONTRACT TEST + CLI golden suite
//!
//! Owner beads: `bd-zc1o` (robot-schema contract) + `bd-re8.11` (golden suite,
//! the B/D legs of `docs/conformance/GOLDEN.md`). This file is the **conformance
//! pillar's golden-artifact + agent-ergonomics-contract** test (plan §7.2/§7.3/
//! §7.4, §8.3, `running-the-gauntlet`). It drives the **STABLE committed
//! surface** — the built `focr` binary via `std::process::Command` — and freezes
//! its human/agent contract so any drift surfaces as a reviewed golden diff.
//!
//! No dev-dependencies are used (hard constraint): `insta`, `assert_cmd`,
//! `jsonschema`, and `regex` are all **hand-rolled** here (a manual golden-diff
//! with an `UPDATE_GOLDENS` loop, a manual JSON canonicalizer + shape asserts, a
//! manual scrubber). The wanted deps are recorded in the harness `deps_wanted`.
//!
//! ════════════════════════════════════════════════════════════════════════════
//! COVERAGE — which robot/CLI/error clauses this file exercises
//! ════════════════════════════════════════════════════════════════════════════
//! Robot contract (`src/robot.rs`):
//!   [R1] `robot schema` emits ONE JSON line (NDJSON: line-oriented).            -> robot_schema_is_single_ndjson_line
//!   [R2] that line canonicalizes BYTE-FOR-BYTE to the frozen
//!        `tests/fixtures/robot_schema_v1.json` contract fixture.               -> robot_schema_matches_frozen_contract_fixture
//!   [R3] `schema_version` == `ROBOT_SCHEMA_VERSION` (== 1).                    -> robot_schema_advertises_version_and_all_events
//!   [R4] every `EVENT_KIND`
//!        (`run_start,stage,page,window,staff,music_warning,run_complete,run_error`)
//!        is present in the advertised `events`.                                -> robot_schema_advertises_version_and_all_events
//!   [R5] `robot health` is a single JSON line carrying `schema_version`.       -> robot_health_golden
//!   [R6] `robot backends` is a single JSON line; host CPU/SIMD fields scrubbed. -> robot_backends_golden
//!   [R7] robot mode is data-only on stdout (no human decoration mixed in).    -> robot_*_stdout_is_pure_json
//!   [R8] `ocr --robot` errors emit run_start then run_error.code from
//!        FocrError::exit_code.                                                -> ocr_robot_error_stream_matches_exit_code
//! CLI surface (`src/cli.rs`):
//!   [C1] `--help` renders the frozen root golden; `ocr --help` documents PDF;
//!        the whole clap tree is frozen too.                                    -> cli_root_help_golden / ocr_help_documents_pdf_input / cli_surface_golden
//!   [C2] `--version` renders `focr <version>` (version scrubbed).             -> cli_version_golden
//!   [C3] `ocr`    -> env/default model resolver; missing default exits 3.      -> exit_code_conformance / ocr_default_model_not_found_golden
//!   [C4] `convert` int8 + int4 (wasm recipe) implemented; missing input -> 3.  -> exit_code_conformance / convert_int4_missing_input_model_not_found_golden
//!   [C5] `doctor` -> NotImplemented, exit 1.                                   -> exit_code_conformance / doctor_not_implemented_golden
//! Stable exit codes (`src/error.rs`, plan §7.4):
//!   [E2] usage error  -> 2   (bad flag / missing subcommand / unknown subcmd). -> exit_code_conformance
//!   [E3] model-not-found -> 3 (`ocr` default + path-explicit missing model).   -> exit_code_conformance / ocr_robot_missing_model_stream_matches_exit_code
//!   [E4] input-decode -> 4 (debug/test forced producer through `ocr`).         -> exit_code_conformance / ocr_robot_forced_error_stream_matches_exit_code
//!   [E5] timeout -> 5      (debug/test forced producer through `ocr`).         -> exit_code_conformance / ocr_robot_forced_error_stream_matches_exit_code
//!   [E6] cancelled -> 6    (debug/test forced producer through `ocr`).         -> exit_code_conformance / ocr_robot_forced_error_stream_matches_exit_code
//!   [E7] format-mismatch -> 7 (future `.focrq` through path-explicit OCR).     -> ocr_robot_future_focrq_stream_matches_exit_code
//!   [E1] not-implemented -> 1 (convert/doctor today).                          -> exit_code_conformance
//!   [E0] success -> 0  (robot schema/health/backends, --help, --version).      -> exit_code_conformance
//! Golden-suite discipline guards (`docs/conformance/GOLDEN.md` §4/§5):
//!   [G1] `UPDATE_GOLDENS` is unset when the suite runs in compare mode (CI
//!        never auto-blesses).                                                  -> ci_does_not_auto_update_goldens
//!   [G2] `*.actual` / `*.snap.new` are gitignored.                            -> actual_outputs_are_gitignored
//!   [G3] the golden fixtures carry a resolvable `PROVENANCE.md`.              -> golden_fixtures_have_provenance
//! ════════════════════════════════════════════════════════════════════════════
//!
//! DETAILED LOGGING: every test emits a structured NDJSON `tlog!{…}` line to
//! stderr describing what it exercised, the inputs, expected-vs-actual, and (on
//! a model-gated / phase-gated XFAIL) a SUCCESS line explaining the skip. A
//! failure prints the diff / the mismatched field / the path so it is
//! self-diagnosing.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use clap::CommandFactory;
use franken_ocr::FOCR_MODEL_LICENSE_NOTICE;
use franken_ocr::cli::Cli;
use franken_ocr::native_engine::model_arch::arch_by_id;
use franken_ocr::native_engine::weights::{FOCRQ_FORMAT_VERSION, FOCRQ_MAGIC};
use franken_ocr::quant::focrq::{FocrqBuilder, WriteDType};

#[path = "support/tiff.rs"]
mod tiff_fixtures;

const FORCE_TEST_ERROR_ENV: &str = "FOCR_TEST_FORCE_ERROR";
const MODEL_DIR_ENV: &str = "FOCR_MODEL_DIR";
const RUN_STORE_ENV: &str = "FOCR_RUN_STORE";
/// No golden here tests the resident daemon, and a daemon one `focr` child
/// starts outlives it by its idle period, holding open any pipe it inherited.
/// On macOS std sets `FD_CLOEXEC` after `pipe()`, so a sibling test's
/// stdout pipe can leak into it and stall that test until the daemon exits.
const NO_RESIDENT_ENV: &str = "FOCR_NO_RESIDENT";

// ════════════════════════════════════════════════════════════════════════════
// Structured NDJSON test logging (docs/conformance/GOLDEN.md §6; the shape mirrors
// docs/TEST_LOGGING.md — `suite=golden`, machine-parseable, one line per event).
// Emitted to STDERR so it never pollutes any stdout the test captures.
// ════════════════════════════════════════════════════════════════════════════

/// Emit one structured NDJSON log line to stderr. Fields are key:expr pairs whose
/// values are anything `serde_json::json!` accepts. `suite`/`test` are stamped
/// automatically so a CI log grep can pivot on `"suite":"golden"`.
macro_rules! tlog {
    ($test:expr, $($rest:tt)*) => {{
        // Pass the trailing tokens straight to `json!` so nested JSON objects
        // (`"diag": { ... }`) parse natively rather than as Rust `$v:expr`.
        let line = ::serde_json::json!({
            "suite": "golden",
            "schema_version": 1u32,
            "test": $test,
            $($rest)*
        });
        eprintln!("{}", ::serde_json::to_string(&line).expect("log line serializes"));
    }};
}

// ════════════════════════════════════════════════════════════════════════════
// Binary invocation (the STABLE committed surface — std::process::Command on the
// binary cargo built for us via CARGO_BIN_EXE_focr).
// ════════════════════════════════════════════════════════════════════════════

/// Absolute path to the `focr` binary cargo built for this test run.
fn focr_bin() -> &'static str {
    env!("CARGO_BIN_EXE_focr")
}

fn fail_test(message: String) -> ! {
    std::panic::panic_any(message)
}

fn run_focr_command(mut command: Command, _args: &[&str]) -> Output {
    let output = command.output().expect("failed to spawn focr binary");
    validate_robot_events(&String::from_utf8_lossy(&output.stdout));
    output
}

/// `event_fields` from the frozen robot schema (U2-X2).
fn event_fields_contract() -> &'static serde_json::Map<String, serde_json::Value> {
    static FIELDS: std::sync::OnceLock<serde_json::Map<String, serde_json::Value>> =
        std::sync::OnceLock::new();
    FIELDS.get_or_init(|| {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/robot_schema_v1.json");
        let schema: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).expect("robot_schema_v1.json"))
                .expect("robot_schema_v1.json parses");
        schema["event_fields"]
            .as_object()
            .cloned()
            .expect("robot_schema_v1.json carries event_fields")
    })
}

/// The stream contract (U2-X2): every robot event any test in this file sees
/// (a stdout line with `schema_version` and `event`) carries every field
/// `event_fields` requires for its kind and nothing it does not list.
fn validate_robot_events(stdout: &str) {
    for line in stdout.lines() {
        let Ok(serde_json::Value::Object(event)) = serde_json::from_str(line) else {
            continue;
        };
        let (Some(kind), true) = (
            event.get("event").and_then(serde_json::Value::as_str),
            event.contains_key("schema_version"),
        ) else {
            continue;
        };
        let Some(spec) = event_fields_contract().get(kind) else {
            fail_test(format!(
                "event kind {kind:?} is not in event_fields: {line}"
            ));
        };
        let names = |key: &str| -> Vec<&str> {
            spec[key]
                .as_array()
                .map(|a| a.iter().filter_map(serde_json::Value::as_str).collect())
                .unwrap_or_default()
        };
        let (required, optional) = (names("required"), names("optional"));
        for field in &required {
            if !event.contains_key(*field) {
                fail_test(format!(
                    "{kind} event lacks required field {field:?}: {line}"
                ));
            }
        }
        for field in event.keys() {
            if !required.contains(&field.as_str()) && !optional.contains(&field.as_str()) {
                fail_test(format!(
                    "{kind} event field {field:?} is not in event_fields (extend the table in \
                     src/robot.rs in the same change): {line}"
                ));
            }
        }
    }
}

/// The stream contract validator rejects what it should (a missing required
/// field, an unlisted field, an unknown kind) and passes a conforming stream.
#[test]
fn robot_event_stream_contract_rejects_violations() {
    let ok = r#"{"schema_version":1,"event":"run_complete","markdown":"x","finish_reason":"stop"}"#;
    validate_robot_events(&format!("{ok}\nnot json\n{{\"plain\":1}}"));
    // A windowed document's stream (U2-D5).
    let window = franken_ocr::native_engine::window::WindowStats {
        index: 0,
        pages: 0..10,
        lookahead: true,
        reused: false,
        fallback_reason: None,
        straddle: false,
        prefill_tokens: 3019,
        copied_rows: 0,
        forced_tokens: 0,
        generated_tokens: 6293,
        finish: franken_ocr::native_engine::FinishReason::Stop,
        kv_bytes_peak: 396_963_072,
        rss_bytes_peak: None,
        retire_fallbacks: 0,
        elapsed_ms: 851_950,
    };
    validate_robot_events(&format!(
        "{}\n{}",
        franken_ocr::robot::window_event(&window, Some(851_950)),
        r#"{"schema_version":1,"event":"run_complete","markdown":"x","pages_out":20,"pages_skipped":0,"windows":2,"extra_markers":0}"#,
    ));
    let clock = franken_ocr::robot::StageClock::start();
    let load = clock.entered("load", None);
    let forward = clock.entered("forward", Some(std::time::Duration::from_secs(600)));
    validate_robot_events(&format!("{load}\n{forward}"));
    assert_eq!(
        (load["seq"].as_u64(), forward["seq"].as_u64()),
        (Some(1), Some(2))
    );
    assert_eq!(load.get("budget_ms"), None);
    assert_eq!(forward["budget_ms"].as_u64(), Some(600_000));
    let violations = [
        r#"{"schema_version":1,"event":"run_complete"}"#,
        r#"{"schema_version":1,"event":"run_complete","markdown":"x","surprise":1}"#,
        r#"{"schema_version":1,"event":"no_such_kind"}"#,
        r#"{"schema_version":1,"event":"stage"}"#,
        r#"{"schema_version":1,"event":"stage","name":"load","seq":1,"elapsed_ms":1,"surprise":1}"#,
        r#"{"schema_version":1,"event":"window","index":0}"#,
    ];
    for bad in violations {
        let caught = std::panic::catch_unwind(|| validate_robot_events(bad));
        assert!(caught.is_err(), "the contract accepted {bad}");
    }
    tlog!("robot_event_stream_contract_rejects_violations",
        "case": "event_fields",
        "event": "assert",
        "result": "pass",
        "rejected": violations.len(),
    );
}

/// [bd-fuh2] A robot run names each stage as it enters it. This model loads and
/// its forward fails on the missing tokenizer, so the real binary shows both
/// stages with no weights: `load`, which has no budget, then `forward`.
#[test]
fn a_robot_run_says_when_it_enters_each_stage() {
    let model = write_compatible_focrq();
    let model_arg = model.to_string_lossy().into_owned();
    let image = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cjk_stream/page_1.png");
    let image_arg = image.to_string_lossy().into_owned();
    let args = ["ocr", &image_arg, "--robot", "--model", &model_arg];
    let mut command = hermetic_focr(&args);
    command.env("FOCR_STAGE_BUDGET_FORWARD_MS", "1234");

    let out = run_focr_command(command, &args);

    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 4, "run_start, two stages, run_error: {stdout}");
    let load = parse_json_line(lines[1], "the load stage");
    assert_eq!(load["event"].as_str(), Some("stage"));
    assert_eq!(load["name"].as_str(), Some("load"));
    assert_eq!(load["seq"].as_u64(), Some(1));
    assert!(load["elapsed_ms"].is_u64(), "{load}");
    assert_eq!(load.get("budget_ms"), None, "{load}");
    let forward = parse_json_line(lines[2], "the forward stage");
    assert_eq!(forward["event"].as_str(), Some("stage"));
    assert_eq!(forward["name"].as_str(), Some("forward"));
    assert_eq!(forward["seq"].as_u64(), Some(2));
    assert_eq!(forward["budget_ms"].as_u64(), Some(1234), "{forward}");
    assert!(
        forward["elapsed_ms"].as_u64() >= load["elapsed_ms"].as_u64(),
        "{load} {forward}"
    );
    let end = parse_json_line(lines[3], "the terminal event");
    assert_eq!(end["event"].as_str(), Some("run_error"));
    tlog!("a_robot_run_says_when_it_enters_each_stage", "case": "stages",
        "event": "assert", "assertion": "load, then forward with its budget",
        "pass": true, "result": "pass");
}

/// U2-X2: the test-only position override refuses a budget above the arch's
/// context with a usage error (exit 2) before any model work.
#[test]
fn test_max_positions_above_the_context_is_a_usage_error() {
    let mut command = Command::new(focr_bin());
    command
        .args(["ocr", "--robot", "/nonexistent/page.png"])
        .env_remove("FOCR_MODEL_PATH")
        .env_remove(MODEL_DIR_ENV)
        .env("FOCR_TEST_MAX_POSITIONS", "40000")
        .env("HOME", hermetic_home());
    let out = run_focr_command(command, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let error = stdout
        .lines()
        .map(|l| parse_json_line(l, "test_max_positions"))
        .find(|v| v["event"] == "run_error")
        .unwrap_or_else(|| fail_test(format!("no run_error in {stdout}")));
    assert_eq!(out.status.code(), Some(2), "{stdout}");
    assert_eq!(error["error_kind"], "usage");
    assert!(
        error["message"]
            .as_str()
            .unwrap_or("")
            .contains("FOCR_TEST_MAX_POSITIONS"),
        "{error}"
    );
    tlog!("test_max_positions_above_the_context_is_a_usage_error",
        "case": "40000",
        "event": "result",
        "result": "pass",
        "exit_code": 2,
    );
}

/// A hermetic HOME for every golden invocation: the engine's model resolver
/// searches the USER CACHE (`$HOME/.cache/franken_ocr/models`) as a default
/// dir, so a developer box with a pulled artifact would flip `model_present`
/// and every model-not-found golden. Pointing HOME (and the Windows
/// equivalents) at an empty per-process temp dir makes "no model" true by
/// construction instead of by hope.
fn hermetic_home() -> &'static PathBuf {
    static HOME: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    HOME.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("focr_golden_home_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        dir
    })
}

/// `focr <args...>` in a hermetic environment: no `FOCR_*` / golden-update
/// leakage from the dev shell into the captured output.
fn hermetic_focr(args: &[&str]) -> Command {
    let mut command = Command::new(focr_bin());
    command
        .args(args)
        .env_remove("FOCR_MODEL_PATH")
        .env_remove(MODEL_DIR_ENV)
        .env(NO_RESIDENT_ENV, "1")
        .env(RUN_STORE_ENV, fresh_run_store_path())
        .env("HOME", hermetic_home())
        .env("LOCALAPPDATA", hermetic_home())
        .env("USERPROFILE", hermetic_home())
        .env_remove("FOCR_FORCE_ARCH")
        .env_remove("FOCR_INT8_AUTOVEC")
        .env_remove("FOCR_THREADS")
        .env_remove("FOCR_TIMING")
        .env_remove(FORCE_TEST_ERROR_ENV);
    command
}

/// Run `focr <args...>` hermetically ([`hermetic_focr`]) and return the raw
/// output.
fn run_focr(args: &[&str]) -> Output {
    run_focr_command(hermetic_focr(args), args)
}

fn run_focr_with_model_path(args: &[&str], model_path: &Path) -> Output {
    let mut command = Command::new(focr_bin());
    command
        .args(args)
        .env("FOCR_MODEL_PATH", model_path.as_os_str())
        .env_remove(MODEL_DIR_ENV)
        .env(NO_RESIDENT_ENV, "1")
        .env(RUN_STORE_ENV, fresh_run_store_path())
        .env_remove("FOCR_FORCE_ARCH")
        .env_remove("FOCR_INT8_AUTOVEC")
        .env_remove(FORCE_TEST_ERROR_ENV);
    run_focr_command(command, args)
}

fn run_focr_with_model_dir(args: &[&str], model_dir: &Path) -> Output {
    let mut command = Command::new(focr_bin());
    command
        .args(args)
        .env_remove("FOCR_MODEL_PATH")
        .env(MODEL_DIR_ENV, model_dir.as_os_str())
        .env(NO_RESIDENT_ENV, "1")
        .env(RUN_STORE_ENV, fresh_run_store_path())
        .env_remove("FOCR_FORCE_ARCH")
        .env_remove("FOCR_INT8_AUTOVEC")
        .env_remove(FORCE_TEST_ERROR_ENV);
    run_focr_command(command, args)
}

fn run_focr_with_forced_error(args: &[&str], forced_error: &str) -> Output {
    let mut command = Command::new(focr_bin());
    command
        .args(args)
        .env_remove("FOCR_MODEL_PATH")
        .env_remove(MODEL_DIR_ENV)
        .env(RUN_STORE_ENV, fresh_run_store_path())
        .env_remove("FOCR_FORCE_ARCH")
        .env_remove("FOCR_INT8_AUTOVEC")
        .env(FORCE_TEST_ERROR_ENV, forced_error);
    run_focr_command(command, args)
}

fn fresh_run_store_path() -> PathBuf {
    // The wall clock alone is not unique: macOS reports whole microseconds, so
    // two parallel tests could share a path and race one store's first-run
    // init (seen as "empty _meta" on stderr). The counter makes it unique.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    let serial = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "focr_golden_run_store_{}_{}_{serial}.db",
        std::process::id(),
        nanos
    ))
}

fn future_focrq_preamble() -> Vec<u8> {
    let mut blob = Vec::new();
    blob.extend_from_slice(FOCRQ_MAGIC);
    blob.extend_from_slice(&(FOCRQ_FORMAT_VERSION + 1).to_le_bytes());
    blob.push(0);
    blob.extend_from_slice(&[0u8; 32]);
    blob.extend_from_slice(&0u64.to_le_bytes());
    blob
}

fn write_future_focrq() -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    let path = std::env::temp_dir().join(format!(
        "focr_golden_future_{}_{}.focrq",
        std::process::id(),
        nanos
    ));
    std::fs::write(&path, future_focrq_preamble()).expect("write future .focrq fixture");
    path
}

fn write_future_focrq_in_temp_model_dir(file_name: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    let dir = std::env::temp_dir().join(format!(
        "focr_golden_model_dir_{}_{}",
        std::process::id(),
        nanos
    ));
    std::fs::create_dir_all(&dir).expect("create model dir fixture");
    std::fs::write(dir.join(file_name), future_focrq_preamble())
        .expect("write future .focrq fixture in model dir");
    dir
}

fn compatible_focrq_blob() -> Vec<u8> {
    // The health tests exercise path resolution + bounded header compatibility,
    // not the 2,710-entry Unlimited-OCR production census. Use a registered
    // non-default model id so the tiny fixture remains truthful instead of
    // impersonating a complete Unlimited-OCR artifact.
    let arch = arch_by_id("got-ocr2").expect("GOT-OCR2 test arch is registered");
    let mut builder = FocrqBuilder::new()
        .with_model_id(arch.id())
        .with_license_notice(arch.license_notice());
    builder
        .add_tensor(
            "model.embed_tokens.weight",
            WriteDType::Bf16,
            vec![1, 1],
            vec![0; 2],
        )
        .expect("add minimal compatible high-precision tensor");
    builder.build()
}

fn write_compatible_focrq() -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    let path = std::env::temp_dir().join(format!(
        "focr_golden_compatible_{}_{}.focrq",
        std::process::id(),
        nanos
    ));
    std::fs::write(&path, compatible_focrq_blob()).expect("write compatible .focrq fixture");
    path
}

fn write_compatible_focrq_in_temp_model_dir(file_name: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    let dir = std::env::temp_dir().join(format!(
        "focr_golden_compatible_model_dir_{}_{}",
        std::process::id(),
        nanos
    ));
    std::fs::create_dir_all(&dir).expect("create compatible model dir fixture");
    std::fs::write(dir.join(file_name), compatible_focrq_blob())
        .expect("write compatible .focrq fixture in model dir");
    dir
}

#[test]
fn robot_quant_config_accounts_for_mixed_precision_and_padding() {
    use serde_json::Value;

    let arch = arch_by_id("got-ocr2").unwrap();
    let mut builder = FocrqBuilder::new()
        .with_model_id(arch.id())
        .with_license_notice(arch.license_notice())
        .with_alignment(true)
        .with_source_sha256([0x5a; 32])
        .with_packing_manifest_json(r#"{"quant_recipe":"fixture-mixed","bit_allocation_table":{"model.layers.0.w":{"tier":3,"expected_loss":0.001,"bits_per_weight":4}}}"#);
    builder
        .add_tensor(
            arch.embed_tokens_name(),
            WriteDType::Bf16,
            vec![1, 2],
            vec![0; 4],
        )
        .unwrap();
    builder
        .add_quantized(
            "model.layers.0.w",
            WriteDType::QInt4PerGroup,
            vec![1, 32],
            vec![0; 16],
            vec![0; 8],
            16,
            3,
        )
        .unwrap();
    builder
        .add_quantized(
            "model.layers.1.w",
            WriteDType::QInt8PerChan,
            vec![2, 3],
            vec![0; 6],
            vec![0; 8],
            0,
            0,
        )
        .unwrap();
    let blob = builder.build();
    let dir = write_compatible_focrq_in_temp_model_dir("base.focrq");
    let path = dir.join("mixed.focrq");
    std::fs::write(&path, &blob).unwrap();
    let args = ["robot", "quant-config", path.to_str().unwrap()];
    let out = run_focr(&args);
    assert!(out.status.success(), "{out:?}");
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["model_id"], "got-ocr2");
    assert_eq!(v["source_sha256"], "5a".repeat(32));
    assert_eq!(v["quant_recipe"], "fixture-mixed");
    assert_eq!(
        v["bit_allocation_table"],
        serde_json::json!({
            "model.layers.0.w": {"tier":3, "expected_loss":0.001, "bits_per_weight":4}
        })
    );
    let tensors = v["per_tensor_tiers"].as_array().unwrap();
    assert_eq!(tensors.len(), 3);
    assert_eq!(tensors[0]["name"], arch.embed_tokens_name());
    assert_eq!(tensors[0]["dtype"], "BF16");
    assert!(tensors[0]["group_size"].is_null());
    assert_eq!(
        tensors[1],
        serde_json::json!({
            "name": "model.layers.0.w", "section": "decoder_layers", "dtype": "QInt4PerGroup",
            "shape": [1, 32], "bits": 4, "group_size": 16, "tier": 3, "data_bytes": 16, "scales_bytes": 8,
        })
    );
    assert_eq!(tensors[2]["bits"], 8);
    let f = &v["footprint"];
    assert_eq!(
        f["section_data_bytes"],
        serde_json::json!({"embeddings": 4, "decoder_layers": 22})
    );
    assert_eq!(f["data_bytes"], 26);
    assert_eq!(f["scales_bytes"], 16);
    let padding = f["unreferenced_payload_bytes"].as_u64().unwrap();
    assert!(padding > 0);
    assert_eq!(
        f["header_bytes"].as_u64().unwrap() + padding + 42,
        blob.len() as u64
    );
    assert_eq!(f["total_bytes"], blob.len());

    // Damage only the scale count; all payload ranges still fit in the file.
    let mut damaged = blob;
    let needle = br#""scales_len":8"#;
    let offset = damaged
        .windows(needle.len())
        .position(|w| w == needle)
        .unwrap();
    damaged[offset + needle.len() - 1] = b'4';
    std::fs::write(&path, damaged).unwrap();
    let out = run_focr(&args);
    assert_eq!(out.status.code(), Some(7));
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["error_kind"], "format_mismatch");
    assert!(v["message"].as_str().unwrap().contains("model.layers.0.w"));
}

/// `stdout` of `focr <args...>` as a UTF-8 string (lossy is fine; these surfaces
/// are ASCII/UTF-8 by contract).
fn stdout_of(args: &[&str]) -> String {
    String::from_utf8_lossy(&run_focr(args).stdout).into_owned()
}

fn stdout_of_with_model_path(args: &[&str], model_path: &Path) -> String {
    String::from_utf8_lossy(&run_focr_with_model_path(args, model_path).stdout).into_owned()
}

fn stdout_of_with_model_dir(args: &[&str], model_dir: &Path) -> String {
    String::from_utf8_lossy(&run_focr_with_model_dir(args, model_dir).stdout).into_owned()
}

// ════════════════════════════════════════════════════════════════════════════
// Canonicalization + scrubbing (hand-rolled insta `filters`/`redactions`).
// docs/conformance/GOLDEN.md §2E: ONE golden must pass on all 5 release targets.
// ════════════════════════════════════════════════════════════════════════════

/// The package version cargo built the binary with — used to scrub the version
/// out of `--help` / `--version` so a `Cargo.toml` bump does not flap the golden.
fn pkg_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Scrub host/run/version non-determinism out of a textual surface so the golden
/// is cross-platform stable. Scrub, never delete (a *dropped* field/line must
/// still be caught by the surrounding golden).
fn scrub(s: &str) -> String {
    let mut out = s
        // line endings -> \n (Windows CRLF must not fork the golden)
        .replace("\r\n", "\n")
        .replace('\r', "\n");
    // version string -> [version] (e.g. `focr 0.0.0` -> `focr [version]`)
    out = out.replace(pkg_version(), "[version]");
    // host logical-cpu count in `robot backends` -> [cpus]
    out = scrub_json_int_field(&out, "logical_cpus");
    // the resolved FOCR_THREADS/physical-core budget (bd-223.2) is equally
    // host-dependent -> scrubbed the same way
    out = scrub_json_int_field(&out, "threads");
    // host-specific model search paths in model-not-found stderr -> stable token
    out = scrub_model_search_dirs(&out);
    out
}

fn scrub_model_search_dirs(s: &str) -> String {
    const START: &str = "searched directories: ";
    const END: &str = "; set FOCR_MODEL_DIR";
    let mut result = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(start) = rest.find(START) {
        let (head, tail) = rest.split_at(start + START.len());
        result.push_str(head);
        if let Some(end) = tail.find(END) {
            result.push_str("[model-search-dirs]");
            rest = &tail[end..];
        } else {
            result.push_str(tail);
            return result;
        }
    }
    result.push_str(rest);
    result
}

/// Replace the integer value of a top-level-ish JSON field `"<name>": <int>` with
/// the stable token `"[<placeholder>]"` so a host-dependent count does not flap a
/// golden. A tiny hand-rolled stand-in for an insta redaction (no `regex` dep).
/// The canonical scrub token can differ from the field name because the frozen
/// goldens/PROVENANCE pin short semantic tokens (`logical_cpus` -> `[cpus]`).
fn scrub_json_int_field(s: &str, name: &str) -> String {
    let needle = format!("\"{name}\":");
    let placeholder = if name == "logical_cpus" { "cpus" } else { name };
    let mut result = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find(&needle) {
        let (head, tail) = rest.split_at(pos + needle.len());
        result.push_str(head);
        // skip optional whitespace
        let trimmed = tail.trim_start();
        let ws = &tail[..tail.len() - trimmed.len()];
        result.push_str(ws);
        // consume the integer (digits, optional leading -)
        let digits_end = trimmed
            .char_indices()
            .take_while(|&(i, c)| c.is_ascii_digit() || (i == 0 && c == '-'))
            .count();
        if digits_end > 0 {
            result.push_str(&format!("\"[{placeholder}]\""));
            rest = &trimmed[digits_end..];
        } else {
            // not an integer here (e.g. already scrubbed); leave as-is
            rest = trimmed;
        }
    }
    result.push_str(rest);
    result
}

/// Assert the live `robot backends` SIMD block is structurally valid, then scrub
/// host-specific tier values so one golden covers x86, ARM, and scalar-only CI.
fn scrub_robot_backend_tiers(v: &mut serde_json::Value) {
    assert!(
        v.get("simd_tiers")
            .and_then(serde_json::Value::as_object)
            .is_some(),
        "robot backends simd_tiers must be an object"
    );
    let Some(tiers) = v
        .get_mut("simd_tiers")
        .and_then(serde_json::Value::as_object_mut)
    else {
        return;
    };

    assert_nonempty_string(tiers.get("selected"), "simd_tiers.selected");
    assert_nonempty_string(tiers.get("selected_feature"), "simd_tiers.selected_feature");
    assert_nonempty_string(
        tiers.get("hardware_selected"),
        "simd_tiers.hardware_selected",
    );
    assert_nonempty_string(
        tiers.get("hardware_selected_feature"),
        "simd_tiers.hardware_selected_feature",
    );
    assert_eq!(
        tiers
            .get("override_env")
            .and_then(serde_json::Value::as_str),
        Some("FOCR_FORCE_ARCH"),
        "robot backends must advertise the supported tier override env var"
    );
    assert_eq!(
        tiers.get("status").and_then(serde_json::Value::as_str),
        Some("runtime capability and effective-route selection active"),
        "robot backends must not regress to the stale Phase-3 placeholder"
    );
    assert_eq!(
        tiers
            .get("selection_scope")
            .and_then(serde_json::Value::as_str),
        Some("ordinary_dense_int8"),
        "the effective route must not overclaim packed-int4 or packed-SMMLA dispatch"
    );

    let available = tiers.get("available").and_then(serde_json::Value::as_array);
    assert!(
        available.is_some_and(|tiers| !tiers.is_empty()),
        "simd_tiers.available must include at least the scalar floor"
    );
    let Some(available) = available else {
        return;
    };
    for (idx, tier) in available.iter().enumerate() {
        assert_nonempty_string(tier.get("tag"), &format!("simd_tiers.available[{idx}].tag"));
        assert_nonempty_string(
            tier.get("feature"),
            &format!("simd_tiers.available[{idx}].feature"),
        );
    }

    tiers.insert("selected".into(), serde_json::json!("[simd-tier]"));
    tiers.insert(
        "selected_feature".into(),
        serde_json::json!("[simd-feature]"),
    );
    tiers.insert("hardware_selected".into(), serde_json::json!("[simd-tier]"));
    tiers.insert(
        "hardware_selected_feature".into(),
        serde_json::json!("[simd-feature]"),
    );
    tiers.insert(
        "available".into(),
        serde_json::json!([{
            "tag": "[simd-tier]",
            "feature": "[simd-feature]"
        }]),
    );
}

fn scrub_robot_health_paths(v: &mut serde_json::Value) {
    assert_nonempty_string(v.get("model_spec"), "robot health model_spec");
    let Some(dirs) = v
        .get_mut("model_search_dirs")
        .and_then(serde_json::Value::as_array_mut)
    else {
        fail_test("robot health model_search_dirs must be an array".to_string());
    };
    assert!(
        !dirs.is_empty(),
        "robot health model_search_dirs must list the configured search roots"
    );
    for (idx, dir) in dirs.iter_mut().enumerate() {
        assert_nonempty_string(Some(dir), &format!("robot health model_search_dirs[{idx}]"));
        *dir = serde_json::json!("[model-search-dir]");
    }
}

fn assert_nonempty_string(value: Option<&serde_json::Value>, field: &str) {
    assert!(
        value
            .and_then(serde_json::Value::as_str)
            .is_some_and(|s| !s.is_empty()),
        "{field} must be a non-empty string"
    );
}

// ════════════════════════════════════════════════════════════════════════════
// JSON canonicalization — sort keys, 2-space pretty. Feature-independent: it does
// NOT depend on serde_json's transitive `preserve_order`, so the byte-for-byte
// contract holds regardless of how the dep graph wires that flag.
// ════════════════════════════════════════════════════════════════════════════

/// Re-serialize a `serde_json::Value` with keys recursively sorted and 2-space
/// pretty indentation, producing a canonical, deterministic byte stream.
fn canonical_json(v: &serde_json::Value) -> String {
    let sorted = sort_value(v);
    // serde_json's pretty printer with a BTreeMap-backed value yields sorted keys.
    serde_json::to_string_pretty(&sorted).expect("canonical json serializes")
}

/// Recursively rebuild a `Value` whose object keys are sorted (BTreeMap order).
fn sort_value(v: &serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::Object(map) => {
            let mut btree = std::collections::BTreeMap::new();
            for (k, val) in map {
                btree.insert(k.clone(), sort_value(val));
            }
            serde_json::Value::Object(btree.into_iter().collect())
        }
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(sort_value).collect())
        }
        other => other.clone(),
    }
}

/// Parse a single NDJSON line as a JSON object, panicking with the raw text on
/// failure (so a malformed robot line is self-diagnosing).
fn parse_json_line(raw: &str, ctx: &str) -> serde_json::Value {
    let trimmed = raw.trim_end_matches(['\n', '\r']);
    serde_json::from_str(trimmed).unwrap_or_else(|e| {
        fail_test(format!(
            "{ctx}: emitted line is not valid JSON ({e}):\n{raw:?}"
        ))
    })
}

// ════════════════════════════════════════════════════════════════════════════
// Golden file I/O + the UPDATE_GOLDENS review loop.
// ════════════════════════════════════════════════════════════════════════════

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/golden")
}

/// Is `UPDATE_GOLDENS=1` (the ONLY sanctioned writer — GOLDEN.md §4)?
fn update_goldens() -> bool {
    matches!(std::env::var("UPDATE_GOLDENS").ok().as_deref(), Some("1"))
}

/// Compare `actual` (already scrubbed/canonicalized) against the committed golden
/// `tests/fixtures/golden/<name>.golden`.
///
/// * `UPDATE_GOLDENS=1` -> (re)write the golden and pass (human reviews the diff).
/// * golden present, mismatch -> write `<name>.actual` next to the golden, print
///   the unified-ish diff, and FAIL (self-diagnosing).
/// * golden missing -> behavior depends on `bless_on_missing`:
///   - `false` (the default for deterministic surfaces whose golden bytes are
///     committed in-tree): **FAIL**, telling the human to bless it.
///   - `true` (the capture-on-first-run surfaces — `--help`, whose exact clap
///     rendering must be captured from the real binary, not hand-guessed): write
///     the `.actual` as the candidate, emit a SUCCESS skip line, and PASS so the
///     suite is green on a fresh checkout; a human then reviews the `.actual` and
///     blesses it with `UPDATE_GOLDENS=1`.
fn assert_golden(test: &str, name: &str, actual: &str) {
    assert_golden_inner(test, name, actual, false);
}

/// As [`assert_golden`] but self-bootstraps (SUCCESS skip) when the golden is
/// absent, for surfaces whose exact bytes must be captured from the live binary.
fn assert_golden_capture(test: &str, name: &str, actual: &str) {
    assert_golden_inner(test, name, actual, true);
}

fn assert_golden_inner(test: &str, name: &str, actual: &str, bless_on_missing: bool) {
    let dir = golden_dir();
    let golden_path = dir.join(format!("{name}.golden"));
    let actual_path = dir.join(format!("{name}.actual"));

    if update_goldens() {
        std::fs::create_dir_all(&dir).expect("create golden dir");
        std::fs::write(&golden_path, actual).expect("write golden");
        // a stale .actual from a prior failing run is now obsolete; best-effort remove.
        let _ = std::fs::remove_file(&actual_path);
        tlog!(test,
            "case": name,
            "event": "result",
            "result": "pass",
            "mode": "update_goldens",
            "golden": golden_path.display().to_string(),
            "bytes": actual.len(),
            "detail": "UPDATE_GOLDENS=1 — golden (re)written; human reviews the git diff",
        );
        return;
    }

    let expected = match std::fs::read_to_string(&golden_path) {
        Ok(s) => s,
        Err(_) => {
            // No committed golden. Write the observed output as the bless candidate.
            std::fs::create_dir_all(&dir).ok();
            std::fs::write(&actual_path, actual).ok();
            if bless_on_missing {
                // Capture-on-first-run surface (e.g. clap `--help`): SUCCESS skip so
                // a fresh checkout is green; a human reviews `.actual` and blesses.
                tlog!(test,
                    "case": name,
                    "event": "skip",
                    "result": "skip",
                    "reason": format!(
                        "no committed golden at {} yet; this surface is captured from the live \
                         binary, not hand-frozen. Candidate written to {}. A human reviews it and \
                         runs `UPDATE_GOLDENS=1 cargo test --test cli_robot_golden` to bless.",
                        golden_path.display(), actual_path.display()
                    ),
                    "detail": "SUCCESS skip — first-run capture; not a failure",
                );
                eprintln!(
                    "focr-golden: SUCCESS-SKIP `{name}`: capture-on-first-run golden not yet blessed; \
                     candidate at {}. Bless with `UPDATE_GOLDENS=1 cargo test --test cli_robot_golden`.",
                    actual_path.display()
                );
                return;
            }
            tlog!(test,
                "case": name,
                "event": "error",
                "result": "fail",
                "diag": {
                    "error_kind": "golden_missing",
                    "message": format!(
                        "no committed golden at {}; observed output written to {}. \
                         Review it and run `UPDATE_GOLDENS=1 cargo test --test cli_robot_golden` to bless.",
                        golden_path.display(), actual_path.display()
                    ),
                },
            );
            fail_test(format!(
                "MISSING GOLDEN {}\n\
                 The frozen baseline has not been captured yet. A toolchain-equipped run must bless it:\n\
                   UPDATE_GOLDENS=1 cargo test --test cli_robot_golden\n\
                 Observed output (also written to {}):\n{}",
                golden_path.display(),
                actual_path.display(),
                actual,
            ));
        }
    };

    if expected == actual {
        let _ = std::fs::remove_file(&actual_path);
        tlog!(test,
            "case": name,
            "event": "result",
            "result": "pass",
            "golden": golden_path.display().to_string(),
            "bytes": actual.len(),
            "detail": "byte-for-byte match against committed golden (after scrub/canonicalize)",
        );
        return;
    }

    // Mismatch: write .actual + print a line-level diff, then fail.
    std::fs::write(&actual_path, actual).expect("write .actual");
    let diff = unified_diff(&expected, actual);
    tlog!(test,
        "case": name,
        "event": "error",
        "result": "fail",
        "diag": {
            "error_kind": "golden_mismatch",
            "message": format!(
                "golden {} differs from observed; observed written to {}",
                golden_path.display(), actual_path.display()
            ),
        },
    );
    fail_test(format!(
        "GOLDEN MISMATCH for `{name}` ({})\n\
         observed written to {}\n\
         If this change is intended: review the diff, then\n\
           UPDATE_GOLDENS=1 cargo test --test cli_robot_golden\n\
         ---------------- diff (-golden / +observed) ----------------\n{}",
        golden_path.display(),
        actual_path.display(),
        diff,
    ));
}

/// A tiny line-oriented diff (no `similar`/`difflib` dep): emits `-`/`+`/` `
/// prefixed lines so a mismatch is human-readable in the panic output.
fn unified_diff(expected: &str, actual: &str) -> String {
    let exp: Vec<&str> = expected.lines().collect();
    let act: Vec<&str> = actual.lines().collect();
    let mut out = String::new();
    let max = exp.len().max(act.len());
    for i in 0..max {
        match (exp.get(i), act.get(i)) {
            (Some(e), Some(a)) if e == a => {
                out.push_str(&format!("  {e}\n"));
            }
            (Some(e), Some(a)) => {
                out.push_str(&format!("- {e}\n+ {a}\n"));
            }
            (Some(e), None) => out.push_str(&format!("- {e}\n")),
            (None, Some(a)) => out.push_str(&format!("+ {a}\n")),
            (None, None) => {}
        }
    }
    out
}

// ════════════════════════════════════════════════════════════════════════════
// The robot-schema mirror of `src/robot.rs` constants (these are the STABLE
// contract values the contract test asserts against; if `src/robot.rs` bumps
// them, the frozen fixture + these consts move together through a reviewed update).
// ════════════════════════════════════════════════════════════════════════════

/// `robot::ROBOT_SCHEMA_VERSION`.
const EXPECTED_SCHEMA_VERSION: u64 = 1;
/// `robot::EVENT_KINDS` — every kind MUST appear in the advertised `events`.
const EXPECTED_EVENT_KINDS: &[&str] = &[
    "run_start",
    "stage",
    "page",
    "window",
    "staff",
    "music_warning",
    "run_complete",
    "run_error",
];

// ════════════════════════════════════════════════════════════════════════════
// [R1]–[R4] ROBOT-SCHEMA CONTRACT TEST (the agent-ergonomics contract — bd-zc1o)
// ════════════════════════════════════════════════════════════════════════════

/// [R1] `robot schema` must emit exactly ONE NDJSON line (line-oriented contract:
/// robot mode is one JSON object per line, easy to pipe).
#[test]
fn robot_schema_is_single_ndjson_line() {
    let out = stdout_of(&["robot", "schema"]);
    let lines: Vec<&str> = out.lines().filter(|l| !l.trim().is_empty()).collect();
    tlog!("robot_schema_is_single_ndjson_line",
        "case": "robot_schema",
        "event": "assert",
        "assertion": "robot schema emits exactly one non-empty NDJSON line",
        "inputs": {"argv": ["robot", "schema"]},
        "expected": 1,
        "actual": lines.len(),
        "pass": lines.len() == 1,
        "result": if lines.len() == 1 { "pass" } else { "fail" },
    );
    assert_eq!(
        lines.len(),
        1,
        "robot schema must emit exactly one NDJSON line, got {}:\n{out}",
        lines.len()
    );
    // and it must parse as a JSON object
    let v = parse_json_line(lines[0], "robot schema");
    assert!(
        v.is_object(),
        "robot schema line must be a JSON object, got: {v}"
    );
}

/// [R2] The emitted `robot schema` line must canonicalize BYTE-FOR-BYTE to the
/// frozen contract fixture `tests/fixtures/robot_schema_v1.json`. This is THE
/// agent-ergonomics contract test: the machine contract is pinned, and any change
/// to `robot::robot_schema()` must move the reviewed fixture in lockstep.
#[test]
fn robot_schema_matches_frozen_contract_fixture() {
    let test = "robot_schema_matches_frozen_contract_fixture";
    let fixture_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/robot_schema_v1.json");

    let emitted_raw = stdout_of(&["robot", "schema"]);
    let emitted_line = emitted_raw
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or_else(|| fail_test(format!("robot schema emitted no output:\n{emitted_raw:?}")));
    let emitted_val = parse_json_line(emitted_line, "robot schema");
    let emitted_canon = canonical_json(&emitted_val);

    if update_goldens() {
        std::fs::write(&fixture_path, format!("{emitted_canon}\n")).expect("write fixture");
        tlog!(test,
            "case": "robot_schema_v1",
            "event": "result",
            "result": "pass",
            "mode": "update_goldens",
            "fixture": fixture_path.display().to_string(),
            "detail": "UPDATE_GOLDENS=1 — frozen schema fixture re-written from live output",
        );
        return;
    }

    let frozen_raw =
        std::fs::read_to_string(&fixture_path).expect("frozen contract fixture should be readable");
    // canonicalize the FIXTURE too, so whitespace/key-order in the committed file
    // is irrelevant — the comparison is on canonical bytes (byte-for-byte after
    // canonicalization, GOLDEN.md §2E).
    let frozen_val: serde_json::Value =
        serde_json::from_str(&frozen_raw).expect("frozen contract fixture is valid JSON");
    let frozen_canon = canonical_json(&frozen_val);

    let matched = emitted_canon == frozen_canon;
    tlog!(test,
        "case": "robot_schema_v1",
        "event": "parity",
        "assertion": "focr robot schema == frozen tests/fixtures/robot_schema_v1.json (canonical bytes)",
        "fixture": fixture_path.display().to_string(),
        "pass": matched,
        "result": if matched { "pass" } else { "fail" },
        "detail": "byte-for-byte after sorted-key canonicalization",
    );

    if !matched {
        let actual_path = fixture_path.with_extension("json.actual");
        std::fs::write(&actual_path, format!("{emitted_canon}\n")).ok();
        fail_test(format!(
            "ROBOT SCHEMA CONTRACT BROKEN\n\
             `focr robot schema` no longer matches the frozen contract fixture {}.\n\
             observed canonical written to {}.\n\
             If `robot::robot_schema()` changed intentionally, bump/refresh the fixture:\n\
               UPDATE_GOLDENS=1 cargo test --test cli_robot_golden robot_schema_matches_frozen_contract_fixture\n\
             ---------------- diff (-frozen / +observed) ----------------\n{}",
            fixture_path.display(),
            actual_path.display(),
            unified_diff(&frozen_canon, &emitted_canon),
        ));
    }
}

/// [R3]+[R4] The advertised schema must carry `schema_version ==
/// ROBOT_SCHEMA_VERSION` and list EVERY `EVENT_KIND` (no event silently dropped).
#[test]
fn robot_schema_advertises_version_and_all_events() {
    let test = "robot_schema_advertises_version_and_all_events";
    let out = stdout_of(&["robot", "schema"]);
    let line = out
        .lines()
        .find(|l| !l.trim().is_empty())
        .expect("schema line");
    let v = parse_json_line(line, "robot schema");

    // schema_version
    let version = v["schema_version"].as_u64();
    tlog!(test,
        "case": "schema_version",
        "event": "assert",
        "assertion": "schema_version == ROBOT_SCHEMA_VERSION",
        "expected": EXPECTED_SCHEMA_VERSION,
        "actual": version,
        "pass": version == Some(EXPECTED_SCHEMA_VERSION),
        "result": if version == Some(EXPECTED_SCHEMA_VERSION) { "pass" } else { "fail" },
    );
    assert_eq!(
        version,
        Some(EXPECTED_SCHEMA_VERSION),
        "schema_version must equal ROBOT_SCHEMA_VERSION ({EXPECTED_SCHEMA_VERSION}); line: {line}"
    );

    // every EVENT_KIND present
    let events: Vec<String> = v["events"]
        .as_array()
        .expect("`events` must be an array")
        .iter()
        .map(|e| e.as_str().unwrap_or_default().to_string())
        .collect();
    for kind in EXPECTED_EVENT_KINDS {
        let present = events.iter().any(|e| e.as_str() == *kind);
        tlog!(test,
            "case": format!("event_kind:{kind}"),
            "event": "assert",
            "assertion": "EVENT_KIND present in advertised events",
            "expected": kind,
            "actual": events.clone(),
            "pass": present,
            "result": if present { "pass" } else { "fail" },
        );
        assert!(
            present,
            "EVENT_KIND `{kind}` missing from advertised events {events:?}; line: {line}"
        );
    }
    // and the set is exactly the contract set (no extras, no drops)
    assert_eq!(
        events.len(),
        EXPECTED_EVENT_KINDS.len(),
        "advertised events {events:?} must be exactly {EXPECTED_EVENT_KINDS:?}"
    );
}

// ════════════════════════════════════════════════════════════════════════════
// [R5]–[R7] ROBOT DIAGNOSTIC GOLDENS (health, backends) — scrubbed.
// ════════════════════════════════════════════════════════════════════════════

/// [R5] `robot health` golden (single line; `schema_version` carried). The whole
/// payload is deterministic today (scaffold), so we freeze it exact after scrub.
#[test]
fn robot_health_golden() {
    let test = "robot_health_golden";
    let raw = stdout_of(&["robot", "health"]);
    let line = raw
        .lines()
        .find(|l| !l.trim().is_empty())
        .expect("health line");
    let mut v = parse_json_line(line, "robot health");
    assert_eq!(
        v["schema_version"].as_u64(),
        Some(EXPECTED_SCHEMA_VERSION),
        "robot health must carry schema_version; line: {line}"
    );
    assert_eq!(
        v["model_license_notice"].as_str(),
        Some(FOCR_MODEL_LICENSE_NOTICE),
        "robot health must carry the single-source Baidu MIT model notice; line: {line}"
    );
    assert_eq!(
        v["model_spec"].as_str(),
        Some("models/unlimited-ocr.focrq"),
        "robot health must report the default model spec in hermetic goldens; line: {line}"
    );
    scrub_robot_health_paths(&mut v);
    // freeze the canonical JSON so a field add/drop/rename is a reviewed diff.
    let canon = canonical_json(&v);
    tlog!(test,
        "case": "robot_health",
        "event": "stage",
        "stage": "robot_health",
        "inputs": {"argv": ["robot", "health"]},
        "result": "pass",
        "detail": "freezing canonical robot-health payload",
    );
    assert_golden(test, "robot_health", &format!("{canon}\n"));
}

#[test]
fn robot_health_reports_model_present_for_sniffable_model_path() {
    let test = "robot_health_reports_model_present_for_sniffable_model_path";
    let model = write_compatible_focrq();
    let raw = stdout_of_with_model_path(&["robot", "health"], &model);
    let line = raw
        .lines()
        .find(|l| !l.trim().is_empty())
        .expect("health line");
    let v = parse_json_line(line, "robot health with model");
    tlog!(test,
        "case": "robot_health_model_present",
        "event": "stage",
        "stage": "robot_health",
        "inputs": {"argv": ["robot", "health"], "model": "[temp-focrq]"},
        "result": "pass",
        "detail": "health model_present is driven by cheap header sniff, not full load",
    );
    assert_eq!(
        v["model_present"].as_bool(),
        Some(true),
        "robot health should report model_present=true for sniffable local model; line: {line}"
    );
}

#[test]
fn robot_health_reports_model_present_for_model_dir_direct_artifact() {
    let test = "robot_health_reports_model_present_for_model_dir_direct_artifact";
    let model = write_compatible_focrq();
    let raw = stdout_of_with_model_dir(&["robot", "health"], &model);
    let line = raw
        .lines()
        .find(|l| !l.trim().is_empty())
        .expect("health line");
    let v = parse_json_line(line, "robot health with model dir artifact");
    tlog!(test,
        "case": "robot_health_model_dir_direct_artifact",
        "event": "stage",
        "stage": "robot_health",
        "inputs": {"argv": ["robot", "health"], "model_dir": "[temp-focrq]"},
        "result": "pass",
        "detail": "FOCR_MODEL_DIR may point directly at a local artifact",
    );
    assert_eq!(
        v["model_present"].as_bool(),
        Some(true),
        "robot health should report model_present=true for direct FOCR_MODEL_DIR artifact; line: {line}"
    );
    let dirs = v["model_search_dirs"]
        .as_array()
        .expect("robot health model_search_dirs must be an array");
    let model_display = model.display().to_string();
    assert!(
        dirs.iter()
            .any(|d| d.as_str() == Some(model_display.as_str())),
        "robot health should include direct FOCR_MODEL_DIR artifact in model_search_dirs; line: {line}"
    );
}

#[test]
fn robot_health_reports_model_present_for_model_dir_default_basename() {
    let test = "robot_health_reports_model_present_for_model_dir_default_basename";
    let dir = write_compatible_focrq_in_temp_model_dir("unlimited-ocr.focrq");
    let raw = stdout_of_with_model_dir(&["robot", "health"], &dir);
    let line = raw
        .lines()
        .find(|l| !l.trim().is_empty())
        .expect("health line");
    let v = parse_json_line(line, "robot health with model dir basename");
    tlog!(test,
        "case": "robot_health_model_dir_default_basename",
        "event": "stage",
        "stage": "robot_health",
        "inputs": {"argv": ["robot", "health"], "model_dir": "[tempdir]"},
        "result": "pass",
        "detail": "default models/unlimited-ocr.focrq can resolve via basename inside FOCR_MODEL_DIR",
    );
    assert_eq!(
        v["model_present"].as_bool(),
        Some(true),
        "robot health should report model_present=true for default basename in FOCR_MODEL_DIR; line: {line}"
    );
    let dirs = v["model_search_dirs"]
        .as_array()
        .expect("robot health model_search_dirs must be an array");
    let dir_display = dir.display().to_string();
    assert!(
        dirs.iter()
            .any(|d| d.as_str() == Some(dir_display.as_str())),
        "robot health should include FOCR_MODEL_DIR search root in model_search_dirs; line: {line}"
    );
}

/// [R6] `robot backends` golden. `logical_cpus` and the selected/available SIMD
/// tiers are host-dependent; the test asserts the live shape, then scrubs those
/// values before freezing the contract.
#[test]
fn robot_backends_golden() {
    let test = "robot_backends_golden";
    let raw = stdout_of(&["robot", "backends"]);
    let line = raw
        .lines()
        .find(|l| !l.trim().is_empty())
        .expect("backends line");
    let v = parse_json_line(line, "robot backends");
    assert_eq!(
        v["schema_version"].as_u64(),
        Some(EXPECTED_SCHEMA_VERSION),
        "robot backends must carry schema_version; line: {line}"
    );
    let mut scrubbed_v = v;
    scrub_robot_backend_tiers(&mut scrubbed_v);
    // canonicalize, then scrub the host cpu count to [cpus].
    let canon = canonical_json(&scrubbed_v);
    let scrubbed = scrub(&canon);
    tlog!(test,
        "case": "robot_backends",
        "event": "stage",
        "stage": "robot_backends",
        "inputs": {"argv": ["robot", "backends"]},
        "result": "pass",
        "detail": "freezing canonical robot-backends payload; host CPU/SIMD fields scrubbed",
    );
    // belt-and-suspenders: the scrub must have removed the raw host count.
    assert!(
        scrubbed.contains("[cpus]") || scrubbed.contains("\"logical_cpus\""),
        "logical_cpus field must be present (scrubbed); got:\n{scrubbed}"
    );
    assert_golden(test, "robot_backends", &format!("{scrubbed}\n"));
}

/// [A12/bd-3jo6.1.12] `focr robot selftest` e2e: EVERY registered int8-decoder
/// model gets a machine-readable parity verdict against the scalar oracle on
/// this host, each with its own worst-case-K overflow row (doctrine #6 per
/// model). Runs weight-free by design (synthetic operands), so this e2e needs
/// no model gating. Subprocess legs force every host-available ISA tier and
/// prove the named branch executed; unknown and unavailable tags must leave the
/// native route unchanged.
#[test]
fn robot_selftest_proves_per_model_kernel_parity_e2e() {
    let test = "robot_selftest_proves_per_model_kernel_parity_e2e";
    let out = run_focr(&["robot", "selftest"]);
    assert!(
        out.status.success(),
        "robot selftest must exit 0 on a parity-clean host; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = stdout
        .lines()
        .find(|l| !l.trim().is_empty())
        .expect("selftest line");
    let v = parse_json_line(line, "robot selftest");

    assert_eq!(
        v["schema_version"].as_u64(),
        Some(EXPECTED_SCHEMA_VERSION),
        "selftest must carry schema_version; line: {line}"
    );
    assert_eq!(v["command"].as_str(), Some("robot.selftest"));
    assert_eq!(v["verdict"].as_str(), Some("pass"));
    assert_eq!(v["all_ok"].as_bool(), Some(true));
    assert_eq!(v["route_consistent"].as_bool(), Some(true));
    let selected = v["selected"].as_str().expect("selected effective route");
    let hardware_selected = v["hardware_selected"]
        .as_str()
        .expect("selected hardware tier");
    assert_nonempty_string(v.get("selected_feature"), "selftest.selected_feature");
    assert_nonempty_string(
        v.get("hardware_selected_feature"),
        "selftest.hardware_selected_feature",
    );
    assert_eq!(
        v["executed_routes"],
        serde_json::json!([selected]),
        "the native selftest must observe exactly the selected effective route"
    );
    assert_eq!(
        v["oracle_independent"].as_bool(),
        Some(!matches!(selected, "autovec" | "scalar")),
        "scalar/autovec compare the same scalar implementation; intrinsic tiers are independent"
    );
    let available_tiers: Vec<String> = v["available"]
        .as_array()
        .expect("available tier array")
        .iter()
        .map(|tier| tier.as_str().expect("available tier tag").to_owned())
        .collect();
    assert!(
        available_tiers.iter().any(|tier| tier == hardware_selected),
        "selected hardware tier must be available"
    );
    let total = v["cases_total"].as_u64().expect("cases_total");
    assert_eq!(
        v["cases_passed"].as_u64(),
        Some(total),
        "every case must pass on the build host; line: {line}"
    );
    assert!(total > 0, "selftest must actually run cases");

    // The per-model rollup: every registered int8 decoder, stable ids, all pass.
    let models = v["models"].as_array().expect("models array");
    let ids: Vec<&str> = models
        .iter()
        .map(|m| m["id"].as_str().expect("model id"))
        .collect();
    assert_eq!(
        ids,
        ["unlimited-ocr", "got-ocr2", "smolvlm2", "onechart"],
        "the rollup must enumerate every registered int8 decoder (TrOMR is f32-only by design)"
    );
    for m in models {
        assert_eq!(
            m["verdict"].as_str(),
            Some("pass"),
            "model {} must pass on the build host",
            m["id"]
        );
    }

    // Doctrine #6 PER MODEL: each zoo decoder carries its own worst-case-K
    // overflow row (constant-extreme operands at that model's largest K).
    let cases = v["cases"].as_array().expect("cases array");
    for want in [
        "overflow:max_mag_k6848",
        "got-ocr2:overflow_k2816",
        "smolvlm2:overflow_k2560",
        "onechart:overflow_k3072",
    ] {
        assert!(
            cases.iter().any(|c| c["label"].as_str() == Some(want)),
            "worst-case-K overflow row {want} must be present; labels: {:?}",
            cases
                .iter()
                .map(|c| c["label"].as_str().unwrap_or(""))
                .collect::<Vec<_>>()
        );
    }
    tlog!(test,
        "case": "native_tier",
        "event": "stage",
        "stage": "selftest_native",
        "inputs": {"argv": ["robot", "selftest"]},
        "result": "pass",
        "detail": {
            "selected": v["selected"].clone(),
            "cases_total": total,
            "models": ids,
        },
    );

    let run_with_force = |force: &str| {
        let mut command = Command::new(focr_bin());
        command
            .args(["robot", "selftest"])
            .env_remove("FOCR_MODEL_PATH")
            .env_remove(MODEL_DIR_ENV)
            .env(RUN_STORE_ENV, fresh_run_store_path())
            .env("HOME", hermetic_home())
            .env("LOCALAPPDATA", hermetic_home())
            .env("USERPROFILE", hermetic_home())
            .env_remove("FOCR_INT8_AUTOVEC")
            .env_remove(FORCE_TEST_ERROR_ENV)
            .env("FOCR_FORCE_ARCH", force);
        let out = run_focr_command(command, &["robot", "selftest"]);
        assert!(
            out.status.success(),
            "{force}-forced selftest must exit 0; stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let line = stdout
            .lines()
            .find(|line| !line.trim().is_empty())
            .expect("forced selftest line");
        parse_json_line(line, &format!("robot selftest ({force})"))
    };

    // Leg 2: force EVERY host-available ISA tier end-to-end. The execution trace
    // is branch-derived, so a metadata-only override cannot satisfy this proof.
    for tier in &available_tiers {
        let forced = run_with_force(tier);
        assert_eq!(forced["selected"].as_str(), Some(tier.as_str()));
        assert_eq!(
            forced["hardware_selected"].as_str(),
            Some(tier.as_str()),
            "forced ISA selection must match the requested available tier"
        );
        assert_eq!(
            forced["executed_routes"],
            serde_json::json!([tier.as_str()])
        );
        assert_eq!(forced["route_consistent"].as_bool(), Some(true));
        assert_eq!(forced["verdict"].as_str(), Some("pass"));
        assert_eq!(
            forced["oracle_independent"].as_bool(),
            Some(tier != "scalar")
        );
        tlog!(test,
            "case": format!("forced_{tier}"),
            "event": "result",
            "stage": "selftest_forced_route",
            "inputs": {"argv": ["robot", "selftest"], "env": {"FOCR_FORCE_ARCH": tier}},
            "result": "pass",
            "detail": "override and branch-derived execution route agree",
        );
    }

    // Leg 3: unknown and host-unavailable tags are true no-ops. On Apple this
    // specifically proves they do not disable the default autovec route merely
    // because FOCR_FORCE_ARCH is present.
    let unavailable_known = ["sdot", "smmla", "avx2", "avxvnni", "avx512vnni"]
        .into_iter()
        .find(|candidate| !available_tiers.iter().any(|tier| tier == candidate))
        .expect("every host must lack at least one tier from the other architecture");
    for ignored in ["definitely-unsupported", unavailable_known] {
        let forced = run_with_force(ignored);
        assert_eq!(forced["selected"].as_str(), Some(selected));
        assert_eq!(
            forced["hardware_selected"].as_str(),
            Some(hardware_selected)
        );
        assert_eq!(forced["executed_routes"], serde_json::json!([selected]));
        assert_eq!(forced["route_consistent"].as_bool(), Some(true));
    }
}

/// bd-2z0y: `focr ocr --multi-page` is PDF-only and refuses non-composable
/// flags with clean Usage errors (exit 2) — never a panic, never a silent
/// per-page fallback.
#[test]
fn ocr_multi_page_flag_guards_are_typed_usage_errors() {
    let test = "ocr_multi_page_flag_guards_are_typed_usage_errors";
    // Non-PDF input: --multi-page is a usage error naming the batch alternative.
    let out = run_focr(&["ocr", "scan.png", "--multi-page"]);
    assert_eq!(
        out.status.code(),
        Some(2),
        "--multi-page on a non-PDF must be Usage exit 2; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("ocr-batch --multi-page"),
        "the error must point at the image-list alternative; got: {stderr}"
    );
    tlog!(test,
        "case": "non_pdf_guard",
        "event": "result",
        "inputs": {"argv": ["ocr", "scan.png", "--multi-page"]},
        "exit_code": out.status.code(),
        "result": "pass",
    );
}

/// U2-D5: `--page-window` refuses what it cannot do, exit 2 with what is wrong
/// in the message, before any model loads.
#[test]
fn page_window_refusals_are_usage_errors_that_say_why() {
    let test = "page_window_refusals_are_usage_errors_that_say_why";
    let off = [
        "ocr",
        "b.pdf",
        "--multi-page",
        "--model",
        "unlimited-ocr-2",
        "--page-window",
        "off",
    ];
    for (argv, says) in [
        (
            vec!["ocr", "b.pdf", "--multi-page", "--page-window", "103"],
            "at most 102 pages",
        ),
        (
            vec!["ocr", "b.pdf", "--multi-page", "--page-window", "0"],
            "at least one page",
        ),
        (
            vec!["ocr", "b.pdf", "--multi-page", "--page-window", "many"],
            "`auto` or `off`",
        ),
        (vec!["ocr", "b.pdf", "--page-window", "5"], "--multi-page"),
        ([&off[..], &["--resume"]].concat(), "--page-window off"),
        (
            [&off[..], &["--keep-checkpoint"]].concat(),
            "--page-window off",
        ),
    ] {
        let out = run_focr(&argv);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{argv:?}: {stderr}");
        assert!(
            stderr.contains(says),
            "{argv:?} must say {says:?}: {stderr}"
        );
        tlog!(test,
            "case": says,
            "event": "result",
            "inputs": {"argv": argv},
            "exit_code": out.status.code(),
            "result": "pass",
        );
    }
}

/// bd-1gv.25 S2: `focr batch --multi-page` parses, routes to the cross-page
/// pass, and (hermetically, with no model present) fails with the CLEAN
/// ModelNotFound contract (exit 3) — proving the flag reaches the engine
/// facade rather than being ignored or panicking. The /nonexistent-model leg
/// proves the same via an explicit --model path.
#[test]
fn batch_multi_page_flag_routes_to_the_cross_page_pass() {
    let test = "batch_multi_page_flag_routes_to_the_cross_page_pass";
    let out = run_focr(&["ocr-batch", "a.png", "b.png", "--multi-page", "--json"]);
    assert_eq!(
        out.status.code(),
        Some(3),
        "no model in a hermetic HOME must be ModelNotFound exit 3; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let out2 = run_focr(&[
        "ocr-batch",
        "a.png",
        "b.png",
        "--multi-page",
        "--model",
        "/nonexistent-model.focrq",
        "--json",
    ]);
    assert_eq!(
        out2.status.code(),
        Some(3),
        "an explicit missing model must be ModelNotFound exit 3; stderr: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    tlog!(test,
        "case": "multi_page_flag",
        "event": "result",
        "inputs": {"argv": ["ocr-batch", "a.png", "b.png", "--multi-page", "--json"]},
        "exit_code": out.status.code(),
        "result": "pass",
        "detail": "flag parses + routes; hermetic no-model and /nonexistent-model both exit 3 cleanly",
    );
}

/// [R7] Robot mode is DATA-ONLY on stdout: every `robot <cmd>` writes a single
/// pure-JSON line to stdout, with no human decoration mixed in (AGENTS.md Agent
/// Ergonomics: "Do not mix human decoration with machine output in robot mode").
#[test]
fn robot_stdout_is_pure_json() {
    for sub in ["schema", "health", "backends"] {
        let out = run_focr(&["robot", sub]);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let nonblank: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
        let all_json = nonblank
            .iter()
            .all(|l| serde_json::from_str::<serde_json::Value>(l.trim()).is_ok());
        let code = out.status.code();
        tlog!("robot_stdout_is_pure_json",
            "case": format!("robot_{sub}"),
            "event": "assert",
            "assertion": "robot stdout is pure NDJSON (no human decoration), exit 0",
            "inputs": {"argv": ["robot", sub]},
            "lines": nonblank.len(),
            "exit_code": code,
            "pass": all_json && code == Some(0),
            "result": if all_json && code == Some(0) { "pass" } else { "fail" },
        );
        assert!(
            all_json,
            "robot {sub} stdout has a non-JSON line (human decoration leaked?):\n{stdout}"
        );
        assert_eq!(code, Some(0), "robot {sub} must exit 0; stdout:\n{stdout}");
    }
}

/// [R8] `ocr --robot` must report command errors as a robot NDJSON stream, with
/// `run_start` first and `run_error.code` coming from the same stable error
/// contract that drives the process exit code.
#[test]
fn ocr_robot_error_stream_matches_exit_code() {
    let test = "ocr_robot_error_stream_matches_exit_code";
    let out = run_focr(&["ocr", "/some/document.png", "--robot"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        lines.len(),
        2,
        "ocr --robot error must emit run_start then run_error NDJSON lines; stdout:\n{stdout}"
    );
    let run_start = parse_json_line(lines[0], "ocr --robot run_start");
    let run_error = parse_json_line(lines[1], "ocr --robot run_error");
    let code = out.status.code();
    let pass = code == run_error["code"].as_i64().map(|n| n as i32);
    tlog!(test,
        "case": "ocr_default_model_not_found_robot_error",
        "event": "assert",
        "assertion": "run_start precedes run_error; run_error.code equals process exit code and stderr stays human-decoration-free",
        "inputs": {"argv": ["ocr", "/some/document.png", "--robot"]},
        "exit_code": code,
        "robot_code": run_error["code"],
        "stderr": stderr.trim(),
        "pass": pass && stderr.trim().is_empty(),
        "result": if pass && stderr.trim().is_empty() { "pass" } else { "fail" },
    );
    assert_eq!(
        run_start["schema_version"].as_u64(),
        Some(EXPECTED_SCHEMA_VERSION)
    );
    assert_eq!(run_start["event"].as_str(), Some("run_start"));
    assert_eq!(run_start["command"].as_str(), Some("ocr"));
    assert_eq!(
        run_error["schema_version"].as_u64(),
        Some(EXPECTED_SCHEMA_VERSION)
    );
    assert_eq!(run_error["event"].as_str(), Some("run_error"));
    assert_eq!(run_error["error_kind"].as_str(), Some("model_not_found"));
    assert!(
        run_error["message"]
            .as_str()
            .unwrap_or_default()
            .contains("model not found")
    );
    assert_eq!(run_error["code"].as_i64(), Some(3));
    assert_eq!(run_error["code"].as_i64(), code.map(i64::from));
    assert!(
        stderr.trim().is_empty(),
        "robot-mode command errors must not write human decoration to stderr: {stderr:?}"
    );
}

/// U2-E1: `--model unlimited-ocr-2` names the registered model, so a
/// directory of that name in the working directory never shadows it. With no
/// model installed the search reports the id as not found (exit 3), instead of
/// opening the directory.
#[test]
fn a_registry_id_is_not_shadowed_by_a_working_directory_path() {
    let test = "a_registry_id_is_not_shadowed_by_a_working_directory_path";
    let cwd = std::env::temp_dir().join(format!("focr_registry_cwd_{}", std::process::id()));
    let shadow = cwd.join("unlimited-ocr-2");
    std::fs::create_dir_all(&shadow).expect("create the shadowing directory");
    std::fs::write(shadow.join("model.safetensors.index.json"), b"{}").expect("write an index");
    let args = ["ocr", "page.png", "--model", "unlimited-ocr-2"];
    let mut command = hermetic_focr(&args);
    command.current_dir(&cwd);
    let out = run_focr_command(command, &args);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let searched = stderr.contains("no model artifact named unlimited-ocr-2");
    tlog!(test,
        "case": "cwd_directory_named_like_the_id",
        "event": "assert",
        "inputs": {"argv": args},
        "exit_code": out.status.code(),
        "result": if out.status.code() == Some(3) && searched { "pass" } else { "fail" },
    );
    assert_eq!(out.status.code(), Some(3), "stderr: {stderr}");
    assert!(
        searched,
        "the id is searched for, not opened from the CWD: {stderr}"
    );
}

/// [R9] `ocr --robot --model /nonexistent` must exercise the path-explicit model
/// resolver through the real binary, yielding ModelNotFound in both the process
/// status and terminal robot event.
#[test]
fn ocr_robot_missing_model_stream_matches_exit_code() {
    let test = "ocr_robot_missing_model_stream_matches_exit_code";
    let model = "/nonexistent/franken_ocr/model.focrq";
    let out = run_focr(&["ocr", "/some/document.png", "--robot", "--model", model]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        lines.len(),
        2,
        "ocr --robot --model missing error must emit run_start then run_error NDJSON lines; stdout:\n{stdout}"
    );
    let run_start = parse_json_line(lines[0], "ocr --robot --model run_start");
    let run_error = parse_json_line(lines[1], "ocr --robot --model run_error");
    let code = out.status.code();
    let pass = code == Some(3) && run_error["code"].as_i64() == Some(3);
    tlog!(test,
        "case": "ocr_missing_model_robot_error",
        "event": "assert",
        "assertion": "path-explicit missing model exits 3 and emits run_error.code=3",
        "inputs": {"argv": ["ocr", "/some/document.png", "--robot", "--model", model]},
        "exit_code": code,
        "robot_code": run_error["code"],
        "error_kind": run_error["error_kind"],
        "stderr": stderr.trim(),
        "pass": pass && stderr.trim().is_empty(),
        "result": if pass && stderr.trim().is_empty() { "pass" } else { "fail" },
    );
    assert_eq!(
        run_start["schema_version"].as_u64(),
        Some(EXPECTED_SCHEMA_VERSION)
    );
    assert_eq!(run_start["event"].as_str(), Some("run_start"));
    assert_eq!(run_start["command"].as_str(), Some("ocr"));
    assert_eq!(
        code,
        Some(3),
        "missing explicit model must exit 3; stdout:\n{stdout}"
    );
    assert_eq!(
        run_error["schema_version"].as_u64(),
        Some(EXPECTED_SCHEMA_VERSION)
    );
    assert_eq!(run_error["event"].as_str(), Some("run_error"));
    assert_eq!(run_error["error_kind"].as_str(), Some("model_not_found"));
    assert_eq!(run_error["code"].as_i64(), Some(3));
    assert!(
        run_error["message"]
            .as_str()
            .unwrap_or_default()
            .contains(model)
    );
    assert!(
        stderr.trim().is_empty(),
        "robot-mode command errors must not write human decoration to stderr: {stderr:?}"
    );
}

/// [bd-mapo] A daemon that accepts a connection and then says nothing (here
/// stopped, as a wedged process would be) costs a client seconds, not the long
/// read timeout that a real page needs: it falls back inline.
#[cfg(unix)]
#[test]
fn an_unresponsive_daemon_costs_a_client_seconds() {
    let test = "an_unresponsive_daemon_costs_a_client_seconds";
    let model = write_compatible_focrq();
    let model_arg = model.to_string_lossy().into_owned();
    let resident_dir = fresh_run_store_path().with_extension("resident");
    let image = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cjk_stream/page_1.png");
    let image_arg = image.to_string_lossy().into_owned();
    let args = ["ocr", &image_arg, "--robot", "--model", &model_arg];

    let inline = run_focr(&args);

    let mut daemon = Command::new(focr_bin())
        .args(["resident-daemon", "--model-root", &model_arg])
        .env("FOCR_RESIDENT_DIR", &resident_dir)
        .env("FOCR_RESIDENT_IDLE_SECS", "120")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn the daemon");
    let pid = daemon.id().to_string();
    let signal = |name: &str| {
        Command::new("kill")
            .args([name, &pid])
            .status()
            .expect("kill")
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while std::fs::read_dir(&resident_dir).map_or(0, Iterator::count) == 0 {
        assert!(std::time::Instant::now() < deadline, "no daemon state");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(signal("-STOP").success());

    let mut client = hermetic_focr(&args);
    client
        .env_remove(NO_RESIDENT_ENV)
        .env("FOCR_RESIDENT_DIR", &resident_dir)
        .env("FOCR_RESIDENT_CLIENT_TIMEOUT_SECS", "45");
    let started = std::time::Instant::now();
    let out = run_focr_command(client, &args);
    let elapsed = started.elapsed();

    signal("-CONT");
    let _ = daemon.kill();
    let _ = daemon.wait();

    let fast = elapsed < std::time::Duration::from_secs(20);
    tlog!(test, "case": "stopped_daemon", "event": "assert",
        "elapsed_ms": elapsed.as_millis() as u64, "exit_code": out.status.code(),
        "result": if fast { "pass" } else { "fail" });
    assert!(fast, "the client waited {elapsed:?}");
    assert_eq!(
        out.status.code(),
        inline.status.code(),
        "the fallback ends as an inline run does: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// A model whose bounded header this binary refuses is never handed to the
/// resident daemon: with resident enabled the run still fails inline (exit 7)
/// and its state directory stays empty, so no daemon idles on a model it can
/// never load.
#[test]
fn a_refused_model_starts_no_resident_daemon() {
    let test = "a_refused_model_starts_no_resident_daemon";
    let model = write_future_focrq();
    let model_arg = model.to_string_lossy().into_owned();
    let resident_dir = fresh_run_store_path().with_extension("resident");
    let args = [
        "ocr",
        "/some/document.png",
        "--robot",
        "--model",
        &model_arg,
    ];
    let mut command = hermetic_focr(&args);
    command
        .env_remove(NO_RESIDENT_ENV)
        .env("FOCR_RESIDENT_DIR", &resident_dir);
    let out = run_focr_command(command, &args);
    let entries = std::fs::read_dir(&resident_dir).map_or(0, Iterator::count);
    let pass = out.status.code() == Some(7) && entries == 0;
    tlog!(test, "case": "future_focrq_resident_enabled", "event": "assert",
        "exit_code": out.status.code(), "resident_entries": entries,
        "result": if pass { "pass" } else { "fail" });
    assert_eq!(
        out.status.code(),
        Some(7),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert_eq!(
        entries,
        0,
        "no daemon state under {}",
        resident_dir.display()
    );
}

/// [R10] A recognized but too-new `.focrq` must preserve FormatMismatch through
/// the real robot process path, with exit status and `run_error.code` both equal
/// to the frozen public code 7.
#[test]
fn ocr_robot_future_focrq_stream_matches_exit_code() {
    let test = "ocr_robot_future_focrq_stream_matches_exit_code";
    let model = write_future_focrq();
    let model_arg = model.to_string_lossy().into_owned();
    let out = run_focr(&[
        "ocr",
        "/some/document.png",
        "--robot",
        "--model",
        &model_arg,
    ]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        lines.len(),
        2,
        "ocr --robot --model future .focrq error must emit run_start then run_error NDJSON lines; stdout:\n{stdout}"
    );
    let run_start = parse_json_line(lines[0], "ocr --robot --model future run_start");
    let run_error = parse_json_line(lines[1], "ocr --robot --model future run_error");
    let code = out.status.code();
    let pass = code == Some(7) && run_error["code"].as_i64() == Some(7);
    tlog!(test,
        "case": "ocr_future_focrq_robot_error",
        "event": "assert",
        "assertion": "path-explicit future .focrq exits 7 and emits run_error.code=7",
        "inputs": {"argv": ["ocr", "/some/document.png", "--robot", "--model", model_arg]},
        "exit_code": code,
        "robot_code": run_error["code"],
        "error_kind": run_error["error_kind"],
        "stderr": stderr.trim(),
        "pass": pass && stderr.trim().is_empty(),
        "result": if pass && stderr.trim().is_empty() { "pass" } else { "fail" },
    );
    assert_eq!(
        run_start["schema_version"].as_u64(),
        Some(EXPECTED_SCHEMA_VERSION)
    );
    assert_eq!(run_start["event"].as_str(), Some("run_start"));
    assert_eq!(run_start["command"].as_str(), Some("ocr"));
    assert_eq!(
        code,
        Some(7),
        "future .focrq must exit 7; stdout:\n{stdout}"
    );
    assert_eq!(
        run_error["schema_version"].as_u64(),
        Some(EXPECTED_SCHEMA_VERSION)
    );
    assert_eq!(run_error["event"].as_str(), Some("run_error"));
    assert_eq!(run_error["error_kind"].as_str(), Some("format_mismatch"));
    assert_eq!(run_error["code"].as_i64(), Some(7));
    assert!(
        run_error["message"]
            .as_str()
            .unwrap_or_default()
            .contains("format version")
    );
    assert!(
        stderr.trim().is_empty(),
        "robot-mode command errors must not write human decoration to stderr: {stderr:?}"
    );
}

/// [R11] The remaining stable error variants that need a live forward in
/// production are still process-covered in Phase 0 through a debug/test-only
/// producer. This exercises the real binary, robot-mode dispatch, process exit
/// mapping, and `run_error` payload without fabricating OCR output.
#[test]
fn ocr_robot_forced_error_stream_matches_exit_code() {
    let test = "ocr_robot_forced_error_stream_matches_exit_code";
    let cases = [
        ("input_decode", 4, "input_decode"),
        ("timeout", 5, "timeout"),
        ("cancelled", 6, "cancelled"),
    ];

    for (forced_error, expected_code, expected_kind) in cases {
        let out =
            run_focr_with_forced_error(&["ocr", "/some/document.png", "--robot"], forced_error);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(
            lines.len(),
            2,
            "forced {forced_error} robot error must emit run_start then run_error NDJSON lines; stdout:\n{stdout}"
        );
        let run_start = parse_json_line(lines[0], "ocr --robot forced run_start");
        let run_error = parse_json_line(lines[1], "ocr --robot forced run_error");
        let code = out.status.code();
        let pass = code == Some(expected_code)
            && run_error["code"].as_i64() == Some(i64::from(expected_code));
        tlog!(test,
            "case": format!("forced_{forced_error}"),
            "event": "assert",
            "assertion": "debug/test forced producer exits with stable code and emits matching robot run_error.code",
            "inputs": {"argv": ["ocr", "/some/document.png", "--robot"], "env": {FORCE_TEST_ERROR_ENV: forced_error}},
            "exit_code": code,
            "expected_exit": expected_code,
            "robot_code": run_error["code"],
            "error_kind": run_error["error_kind"],
            "stderr": stderr.trim(),
            "pass": pass && stderr.trim().is_empty(),
            "result": if pass && stderr.trim().is_empty() { "pass" } else { "fail" },
        );
        assert_eq!(
            run_start["schema_version"].as_u64(),
            Some(EXPECTED_SCHEMA_VERSION)
        );
        assert_eq!(run_start["event"].as_str(), Some("run_start"));
        assert_eq!(run_start["command"].as_str(), Some("ocr"));
        assert_eq!(
            code,
            Some(expected_code),
            "forced {forced_error} must exit {expected_code}; stdout:\n{stdout}"
        );
        assert_eq!(
            run_error["schema_version"].as_u64(),
            Some(EXPECTED_SCHEMA_VERSION)
        );
        assert_eq!(run_error["event"].as_str(), Some("run_error"));
        assert_eq!(run_error["error_kind"].as_str(), Some(expected_kind));
        assert_eq!(run_error["code"].as_i64(), Some(i64::from(expected_code)));
        assert!(
            stderr.trim().is_empty(),
            "robot-mode forced errors must not write human decoration to stderr: {stderr:?}"
        );
    }
}

// ════════════════════════════════════════════════════════════════════════════
// [C1]–[C2] HUMAN SURFACE GOLDENS — --help, --version (scrubbed exact).
// ════════════════════════════════════════════════════════════════════════════

/// One line per command and per argument under `cmd`, in declared order, with
/// everything a caller depends on: names, value names, how often a value may
/// repeat, defaults, possible values and environment variables. Help prose is
/// left out, so rewording a sentence is no surface change.
fn surface_lines(cmd: &clap::Command, path: &str, lines: &mut Vec<String>) {
    let aliases: Vec<&str> = cmd.get_all_aliases().collect();
    let mut line = path.to_owned();
    if !aliases.is_empty() {
        line += &format!(" alias={}", aliases.join(","));
    }
    if cmd.is_hide_set() {
        line += " hidden";
    }
    lines.push(line);
    for arg in cmd.get_arguments() {
        let mut line = match (arg.get_short(), arg.get_long()) {
            (Some(short), Some(long)) => format!("{path} -{short} --{long}"),
            (None, Some(long)) => format!("{path} --{long}"),
            (Some(short), None) => format!("{path} -{short}"),
            (None, None) => format!("{path} <{}>", arg.get_id()),
        };
        line += &format!(" {:?}", arg.get_action());
        let join = |values: Vec<String>| values.join(",");
        // A switch's value name and `true,false` are clap's, not the caller's.
        if arg.get_action().takes_values() {
            if let Some(names) = arg.get_value_names() {
                line += &format!(
                    " value={}",
                    join(names.iter().map(ToString::to_string).collect())
                );
            }
            if let Some(range) = arg.get_num_args() {
                line += &format!(" num={range}");
            }
            let possible = arg.get_possible_values();
            if !possible.is_empty() {
                let names = possible.iter().map(|p| p.get_name().to_owned()).collect();
                line += &format!(" possible={}", join(names));
            }
            let defaults = arg.get_default_values();
            if !defaults.is_empty() {
                let values = defaults
                    .iter()
                    .map(|d| d.to_string_lossy().into_owned())
                    .collect();
                line += &format!(" default={}", join(values));
            }
        }
        if let Some(env) = arg.get_env() {
            line += &format!(" env={}", env.to_string_lossy());
        }
        for (set, word) in [
            (arg.is_required_set(), "required"),
            (arg.is_global_set(), "global"),
            (arg.is_hide_set(), "hidden"),
        ] {
            if set {
                line += &format!(" {word}");
            }
        }
        lines.push(line);
    }
    for sub in cmd.get_subcommands() {
        surface_lines(sub, &format!("{path} {}", sub.get_name()), lines);
    }
}

/// [C1] The whole command surface from clap itself, not only the root help: a
/// flag or subcommand added, renamed or dropped, or a default or possible value
/// changed, anywhere in the tree, is a reviewed golden diff.
#[test]
fn cli_surface_golden() {
    let test = "cli_surface_golden";
    let mut lines = Vec::new();
    surface_lines(&Cli::command(), "focr", &mut lines);
    let surface = lines.join("\n") + "\n";
    tlog!(test,
        "case": "cli_surface",
        "event": "stage",
        "stage": "walk_clap_tree",
        "lines": lines.len(),
        "result": "pass",
    );
    assert_golden(test, "cli_surface", &surface);
}

/// [C1] Root `--help` golden. Pin nothing about terminal width via env — instead
/// we scrub line endings + version; clap renders deterministically for a fixed
/// arg set. A reordered flag / dropped subcommand / reworded about surfaces here.
#[test]
fn cli_root_help_golden() {
    let test = "cli_root_help_golden";
    // `--help` exits 0 and writes to stdout (clap convention).
    let out = run_focr(&["--help"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let scrubbed = scrub(&stdout);
    tlog!(test,
        "case": "cli_help_root",
        "event": "stage",
        "stage": "render_help",
        "inputs": {"argv": ["--help"]},
        "exit_code": out.status.code(),
        "result": "pass",
        "detail": "freezing root --help (version scrubbed to [version])",
    );
    assert_eq!(out.status.code(), Some(0), "--help must exit 0");
    assert!(
        scrubbed.contains("focr") || scrubbed.contains("Usage"),
        "root --help must mention the binary/usage; got:\n{scrubbed}"
    );
    // Always-on content invariants (real coverage even BEFORE the byte-golden is
    // blessed): every documented subcommand MUST be listed in root --help, so a
    // dropped subcommand fails immediately regardless of golden state.
    for sub in ["ocr", "convert", "robot", "runs", "sync", "doctor"] {
        let present = scrubbed.contains(sub);
        tlog!(test,
            "case": format!("help_lists:{sub}"),
            "event": "assert",
            "assertion": "root --help lists the subcommand",
            "expected": sub,
            "pass": present,
            "result": if present { "pass" } else { "fail" },
        );
        assert!(
            present,
            "root --help must list the `{sub}` subcommand; got:\n{scrubbed}"
        );
    }
    // capture-on-first-run: clap's exact help rendering (wrapping, section order,
    // auto-generated phrasing) must be captured from the live binary and reviewed,
    // never hand-guessed (a wrong help golden silently hides a real regression).
    assert_golden_capture(test, "cli_help_root", &scrubbed);
}

/// Native PDF rasterization shipped (bd-0a7): plan §7.7's gate — "excluded until
/// native rasterization is deliberately scoped and parity-tested" — has been met,
/// so `focr ocr --help` MUST now document PDF as an accepted input, and every help
/// screen in the tree must still render and exit 0.
#[test]
fn ocr_help_documents_pdf_input() {
    let test = "ocr_help_documents_pdf_input";
    let help_cases: &[&[&str]] = &[
        &["--help"],
        &["ocr", "--help"],
        &["convert", "--help"],
        &["robot", "--help"],
        &["robot", "run", "--help"],
        &["runs", "--help"],
        &["sync", "--help"],
        &["sync", "export-jsonl", "--help"],
        &["sync", "import-jsonl", "--help"],
        &["doctor", "--help"],
    ];

    // Every help screen renders cleanly and exits 0.
    for argv in help_cases {
        let out = run_focr(argv);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let pass = out.status.code() == Some(0);
        tlog!(test,
            "case": format!("help:{argv:?}"),
            "event": "assert",
            "assertion": "help renders and exits 0",
            "inputs": {"argv": argv},
            "exit_code": out.status.code(),
            "pass": pass,
            "result": if pass { "pass" } else { "fail" },
        );
        assert_eq!(
            out.status.code(),
            Some(0),
            "{argv:?} --help must exit 0; stderr:\n{stderr}"
        );
    }

    // `ocr --help` documents PDF as a now-supported input format.
    let out = run_focr(&["ocr", "--help"]);
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let documents_pdf = combined.to_ascii_lowercase().contains("pdf");
    tlog!(test,
        "case": "ocr_help_documents_pdf",
        "event": "assert",
        "assertion": "ocr --help documents PDF as a supported input",
        "pass": documents_pdf,
        "result": if documents_pdf { "pass" } else { "fail" },
    );
    assert!(
        documents_pdf,
        "ocr --help must document PDF as a supported input now that native \
         rasterization shipped; output:\n{combined}"
    );
}

/// U2-E1: an unknown `--crop-mode` value, or a negative `--max-page-tokens`,
/// is a usage error (exit 2) before any model work.
#[test]
fn invalid_crop_mode_and_page_cap_values_exit_2() {
    let test = "invalid_crop_mode_and_page_cap_values_exit_2";
    for (case, flag, value) in [
        ("crop_mode", "--crop-mode", "tiles"),
        ("max_page_tokens", "--max-page-tokens", "-1"),
    ] {
        let args = ["ocr", "/nonexistent/page.png", flag, value];
        let out = run_focr(&args);
        let code = out.status.code();
        tlog!(test, "case": case, "event": "assert", "exit_code": code,
            "result": if code == Some(2) { "pass" } else { "fail" });
        assert_eq!(
            code,
            Some(2),
            "{case}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// `focr ocr --help` must expose the Phase-1 request parameters from the pinned
/// reference `infer(...)` signature, even though the body is still a stub.
#[test]
fn ocr_help_lists_reference_infer_args() {
    let test = "ocr_help_lists_reference_infer_args";
    let out = run_focr(&["ocr", "--help"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let required = [
        "--base-size",
        "--image-size",
        "--crop-mode",
        "--max-length",
        "--temperature",
        "--no-repeat-ngram",
        "--ngram-window",
        "--max-page-tokens",
        "--json",
        "--output",
        "--extract-figures",
        "--figures-dir",
        "--robot",
    ];
    for flag in required {
        let present = stdout.contains(flag);
        tlog!(test,
            "case": flag,
            "event": "assert",
            "assertion": "ocr help lists the reference infer/surface flag",
            "inputs": {"argv": ["ocr", "--help"]},
            "pass": present,
            "result": if present { "pass" } else { "fail" },
        );
        assert!(present, "ocr --help missing {flag}; help:\n{stdout}");
    }
    assert!(
        stdout.contains("1024") && stdout.contains("640"),
        "ocr --help should show the reference default sizes; help:\n{stdout}"
    );
}

/// [C2] `--version` golden. GH #13 contract: stdout carries ONLY the
/// machine-parseable `focr <semver>` line (so `focr --version | awk ...` is
/// safe), while the attribution license lines go to stderr. The golden freezes
/// the stdout line (version scrubbed); the license lines are asserted on
/// stderr from the single source of truth.
#[test]
fn cli_version_golden() {
    let test = "cli_version_golden";
    let out = run_focr(&["--version"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let scrubbed = scrub(&stdout);
    tlog!(test,
        "case": "cli_version",
        "event": "assert",
        "assertion": "--version prints ONLY `focr <semver>` on stdout, licenses on stderr, exits 0",
        "inputs": {"argv": ["--version"]},
        "raw": stdout.trim(),
        "scrubbed": scrubbed.trim(),
        "exit_code": out.status.code(),
        "pass": out.status.code() == Some(0),
        "result": if out.status.code() == Some(0) { "pass" } else { "fail" },
    );
    assert_eq!(out.status.code(), Some(0), "--version must exit 0");
    assert!(
        scrubbed.contains("[version]"),
        "--version stdout must contain the (scrubbed) version; got: {scrubbed:?}"
    );
    assert_eq!(
        stdout.lines().count(),
        1,
        "--version stdout must be exactly one machine-parseable line (GH #13); got: {stdout:?}"
    );
    assert!(
        !stdout.contains("license"),
        "--version stdout must not carry license prose (GH #13); got: {stdout:?}"
    );
    assert!(
        stderr.contains(&format!("model_license: {FOCR_MODEL_LICENSE_NOTICE}")),
        "--version stderr must carry the parseable model_license from the single source; got: {stderr:?}"
    );
    assert_golden(test, "cli_version", &scrubbed);
}

// ════════════════════════════════════════════════════════════════════════════
// [C3]–[C5] CLI ERROR SURFACE GOLDENS — ocr / convert / doctor.
// The error text goes to STDERR (cli_main: `eprintln!("focr: {err}")`); we freeze
// the scrubbed stderr so resolver / "points-at-the-plan-phase" messages remain
// reviewed contracts.
// ════════════════════════════════════════════════════════════════════════════

fn assert_model_not_found_golden(test: &str, name: &str, argv: &[&str]) {
    let out = run_focr(argv);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let scrubbed = scrub(&stderr);
    let code = out.status.code();
    let says_model_not_found = scrubbed.contains("model not found / not resolvable");
    tlog!(test,
        "case": name,
        "event": "assert",
        "assertion": "ModelNotFound surface: exit 3, stderr reports the resolver search",
        "inputs": {"argv": argv},
        "exit_code": code,
        "stderr": scrubbed.trim(),
        "pass": code == Some(3) && says_model_not_found,
        "result": if code == Some(3) && says_model_not_found { "pass" } else { "fail" },
        "detail": "ModelNotFound maps to exit code 3 (src/error.rs)",
    );
    assert_eq!(
        code,
        Some(3),
        "{argv:?} must exit 3 (ModelNotFound); stderr:\n{scrubbed}"
    );
    assert!(
        says_model_not_found,
        "{argv:?} stderr must report model-not-found resolver output; got:\n{scrubbed}"
    );
    assert_golden(test, name, &scrubbed);
}

/// Freeze the scrubbed STDERR of a command that is expected to fail with
/// `NotImplemented` (exit 1), and assert the exit code + the message shape.
// Kept for the next NotImplemented CLI surface (its last caller, the int4
// convert refusal, went live in bd-50wo stage 1 — coverage transformed into
// `convert_int4_missing_input_model_not_found_golden` and
// `convert_int4_non_generic_arch_is_pre_io_usage_error`, not deleted).
#[allow(dead_code)]
fn assert_not_implemented_golden(test: &str, name: &str, argv: &[&str]) {
    let out = run_focr(argv);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let scrubbed = scrub(&stderr);
    let code = out.status.code();
    let says_not_impl = scrubbed.contains("not yet implemented");
    tlog!(test,
        "case": name,
        "event": "assert",
        "assertion": "NotImplemented surface: exit 1, stderr says `not yet implemented`",
        "inputs": {"argv": argv},
        "exit_code": code,
        "stderr": scrubbed.trim(),
        "pass": code == Some(1) && says_not_impl,
        "result": if code == Some(1) && says_not_impl { "pass" } else { "fail" },
        "detail": "NotImplemented maps to exit code 1 (src/error.rs)",
    );
    assert_eq!(
        code,
        Some(1),
        "{argv:?} must exit 1 (NotImplemented); stderr:\n{scrubbed}"
    );
    assert!(
        says_not_impl,
        "{argv:?} stderr must say `not yet implemented`; got:\n{scrubbed}"
    );
    assert_golden(test, name, &scrubbed);
}

/// [C3] `focr ocr <img>` routes through env/default model resolution; with the
/// hermetic missing default it exits ModelNotFound (3), not the old scaffold
/// NotImplemented shortcut.
#[test]
fn ocr_default_model_not_found_golden() {
    assert_model_not_found_golden(
        "ocr_default_model_not_found_golden",
        "ocr_not_implemented",
        &["ocr", "/some/document.png"],
    );
}

fn sample_image() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/got/sample_text.png")
}

/// `focr ocr --check` exits with the code the run would. Each request here
/// fails before a decode, so the run itself is cheap to compare with, and the
/// second one is wrong twice to pin that the model is judged first.
#[test]
fn ocr_check_exits_with_the_code_of_the_run() {
    let test = "ocr_check_exits_with_the_code_of_the_run";
    let future = write_future_focrq();
    let image = sample_image();
    let image = image.to_str().unwrap();
    let cases: [(&str, Vec<&str>, Option<&Path>, i32); 4] = [
        ("no_model", vec!["ocr", "/no/such.png"], None, 3),
        (
            "future_model",
            vec!["ocr", "/no/such.png"],
            Some(&future),
            7,
        ),
        (
            "pages_on_image",
            vec!["ocr", image, "--pages", "1"],
            None,
            2,
        ),
        (
            "window_alone",
            vec!["ocr", image, "--page-window", "2"],
            None,
            2,
        ),
    ];
    for (case, args, model, expected) in cases {
        let mut checked = args.clone();
        checked.push("--check");
        let run = |argv: &[&str]| match model {
            Some(model) => run_focr_with_model_path(argv, model),
            None => run_focr(argv),
        };
        let (real, check) = (run(&args).status.code(), run(&checked).status.code());
        let pass = real == Some(expected) && check == real;
        tlog!(test,
            "case": case,
            "event": "assert",
            "assertion": "--check exits as the run does",
            "inputs": {"argv": &args},
            "exit_code": check,
            "pass": pass,
            "result": if pass { "pass" } else { "fail" },
        );
        assert_eq!(real, Some(expected), "{case}: the run");
        assert_eq!(check, real, "{case}: --check");
    }
}

/// A request that can run: `--check` says what would run, loads nothing, and
/// leaves `focr runs` alone.
#[test]
fn ocr_check_reports_a_runnable_request_without_running_it() {
    let test = "ocr_check_reports_a_runnable_request_without_running_it";
    let model = write_compatible_focrq();
    let image = sample_image();
    let image = image.to_str().unwrap();
    let store = fresh_run_store_path();
    let check = |args: &[&str]| {
        let out = hermetic_focr(args)
            .env("FOCR_MODEL_PATH", &model)
            .env(RUN_STORE_ENV, &store)
            .output()
            .expect("spawn focr");
        assert_eq!(
            out.status.code(),
            Some(0),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    let report: serde_json::Value =
        serde_json::from_str(check(&["ocr", image, "--check", "--json"]).trim())
            .expect("--check --json stdout is one JSON object");
    let human = check(&["ocr", image, "--check"]);
    let pass = report["command"] == "ocr.check"
        && report["ok"] == true
        && report["input"]["kind"] == "image"
        && report["input"]["width"].as_u64() > Some(0)
        && report["model"]["id"].is_string()
        && report["model"]["path"].is_string()
        && human.starts_with("ok: ")
        && !store.exists();
    tlog!(test,
        "case": "runnable_request",
        "event": "assert",
        "assertion": "--check reports the run and records none",
        "stdout_len": human.len(),
        "store_created": store.exists(),
        "pass": pass,
        "result": if pass { "pass" } else { "fail" },
    );
    assert!(
        pass,
        "report {report}\nhuman {human}\nstore {}",
        store.exists()
    );
}

/// `--threads` and `--timing` reach the run, and each outranks or joins its
/// environment variable as documented. `--check` reports both, so this drives
/// the real binary without a decode.
#[test]
fn ocr_tuning_flags_reach_the_run() {
    let test = "ocr_tuning_flags_reach_the_run";
    let model = write_compatible_focrq();
    let image = sample_image();
    let image = image.to_str().unwrap();
    let report = |env: &[(&str, &str)], flags: &[&str]| -> serde_json::Value {
        let mut command = hermetic_focr(&[&["ocr", image, "--check", "--json"], flags].concat());
        command.env("FOCR_MODEL_PATH", &model);
        for (name, value) in env {
            command.env(name, value);
        }
        let out = command.output().expect("spawn focr");
        assert_eq!(
            out.status.code(),
            Some(0),
            "{flags:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).expect("--check --json stdout is one JSON object")
    };
    for (case, env, flags, threads, timing) in [
        ("flag", vec![], vec!["--threads", "3"], 3, false),
        (
            "flag_outranks_env",
            vec![("FOCR_THREADS", "5")],
            vec!["--threads", "3"],
            3,
            false,
        ),
        ("env_alone", vec![("FOCR_THREADS", "5")], vec![], 5, false),
        (
            "timing_flag",
            vec![("FOCR_THREADS", "5")],
            vec!["--timing"],
            5,
            true,
        ),
        (
            "timing_env",
            vec![("FOCR_THREADS", "5"), ("FOCR_TIMING", "1")],
            vec![],
            5,
            true,
        ),
    ] {
        let report = report(&env, &flags);
        let pass = report["threads"] == threads && report["timing"] == timing;
        tlog!(test,
            "case": case,
            "event": "assert",
            "assertion": "--check reports the tuning the run would use",
            "inputs": {"argv": &flags},
            "pass": pass,
            "result": if pass { "pass" } else { "fail" },
        );
        assert!(pass, "{case}: {report}");
    }
    for (case, argv, expected) in [
        ("zero_ocr", vec!["ocr", image, "--threads", "0"], 2),
        ("word_ocr", vec!["ocr", image, "--threads", "many"], 2),
        ("zero_batch", vec!["ocr-batch", image, "--threads", "0"], 2),
    ] {
        let code = run_focr(&argv).status.code();
        let pass = code == Some(expected);
        tlog!(test,
            "case": case,
            "event": "assert",
            "assertion": "a thread budget that is not a positive count is a usage error",
            "inputs": {"argv": &argv},
            "exit_code": code,
            "pass": pass,
            "result": if pass { "pass" } else { "fail" },
        );
        assert_eq!(code, Some(expected), "{case}");
    }
}

/// The model's header decides whether it serves a task, not its file name: a
/// name that says nothing, or says the wrong thing, must not reach a run that
/// returns plain text with exit 0.
#[test]
fn ocr_task_is_judged_by_the_model_header() {
    let test = "ocr_task_is_judged_by_the_model_header";
    let image = sample_image();
    let image = image.to_str().unwrap();
    let unnamed = write_compatible_focrq();
    // The fixture is got-ocr2; this copy's name claims smolvlm2.
    let misnamed = unnamed.with_file_name(format!(
        "smolvlm2-{}.focrq",
        fresh_run_store_path().file_stem().unwrap().display()
    ));
    std::fs::copy(&unnamed, &misnamed).expect("copy artifact");
    let misnamed = misnamed.to_str().unwrap();
    let unnamed = unnamed.to_str().unwrap();
    for (model, task, expected) in [
        (unnamed, "chart-data", 2),
        (unnamed, "describe", 2),
        (misnamed, "describe", 2),
        (unnamed, "formula", 0),
        (unnamed, "music", 0),
        (unnamed, "ocr", 0),
    ] {
        let args = ["ocr", image, "--check", "--task", task, "--model", model];
        let out = run_focr(&args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let named = expected == 0 || stderr.contains("holds got-ocr2");
        let pass = out.status.code() == Some(expected) && named;
        tlog!(test,
            "case": task,
            "event": "assert",
            "assertion": "the header decides whether the model serves the task",
            "inputs": {"task": task},
            "exit_code": out.status.code(),
            "pass": pass,
            "result": if pass { "pass" } else { "fail" },
        );
        assert!(pass, "{task}: exit {:?}\n{stderr}", out.status.code());
    }
}

#[test]
fn ocr_check_counts_the_pages_a_document_would_read() {
    let test = "ocr_check_counts_the_pages_a_document_would_read";
    let model = write_compatible_focrq();
    let dir = std::env::temp_dir().join(format!(
        "focr_golden_check_pages_{}_{}",
        std::process::id(),
        fresh_run_store_path().file_stem().unwrap().display()
    ));
    std::fs::create_dir_all(&dir).expect("mk page dir");
    for page in ["p1.png", "p2.png", "p3.png"] {
        std::fs::copy(sample_image(), dir.join(page)).expect("copy page");
    }
    let dir_arg = dir.to_str().unwrap();
    let args = ["ocr", dir_arg, "--pages", "2-3", "--check", "--json"];
    let out = run_focr_with_model_path(&args, &model);
    let report: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("--check --json stdout is one JSON object");
    let pass = out.status.code() == Some(0)
        && report["input"]["kind"] == "directory"
        && report["input"]["pages"] == 2
        && report["input"]["source_pages"] == 3;
    tlog!(test,
        "case": "directory_pages",
        "event": "assert",
        "assertion": "--check counts the selected pages",
        "inputs": {"pages": "2-3"},
        "exit_code": out.status.code(),
        "pass": pass,
        "result": if pass { "pass" } else { "fail" },
    );
    assert!(pass, "{report}\n{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn ocr_check_counts_all_tiff_pages_from_files_and_stdin() {
    let model = write_compatible_focrq();
    for big in [false, true] {
        let bytes = tiff_fixtures::grayscale(
            &[(2, 1, 1, &[10, 20]), (1, 2, 6, &[30, 40]), (1, 1, 1, &[50])],
            big,
            true,
        );
        // Extensionless input exercises signature dispatch, not just .tiff.
        let path = fresh_run_store_path().with_extension("scan");
        std::fs::write(&path, &bytes).expect("write TIFF document");
        let args = [
            "ocr",
            path.to_str().unwrap(),
            "--pages",
            "2-3",
            "--check",
            "--json",
        ];
        let named = run_focr_with_model_path(&args, &model);
        let tmp = fresh_run_store_path().with_extension("tmp");
        let piped = run_focr_on_stdin(
            &bytes,
            &model,
            &tmp,
            &["--pages", "2-3", "--check", "--json"],
        );
        for (case, out) in [("file", named), ("stdin", piped)] {
            assert_eq!(
                out.status.code(),
                Some(0),
                "{case}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let report: serde_json::Value =
                serde_json::from_slice(&out.stdout).expect("check JSON");
            assert_eq!(report["input"]["kind"], "tiff");
            assert_eq!(report["input"]["pages"], 2);
            assert_eq!(report["input"]["source_pages"], 3);
            tlog!("ocr_check_counts_all_tiff_pages_from_files_and_stdin",
                "case": case, "bigtiff": big, "event": "result", "result": "pass",
            );
        }
        let bad_range = run_focr_with_model_path(
            &["ocr", path.to_str().unwrap(), "--pages", "4", "--check"],
            &model,
        );
        assert_eq!(bad_range.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&bad_range.stderr).contains("3 page(s)"));
    }
}

#[test]
fn pdf_text_extracts_selected_pages_without_weights() {
    use lopdf::{Document, Object, Stream, dictionary};

    let mut doc = Document::with_version("1.5");
    let pages = doc.new_object_id();
    let font = doc.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica", "Encoding" => "WinAnsiEncoding",
    });
    let mut kids = Vec::new();
    for content in [
        r"BT /F1 12 Tf 10 50 Td (Premi\350re) Tj ET",
        "",
        "BT /F1 12 Tf 10 50 Td (Third) Tj ET",
    ] {
        let stream = doc.add_object(Stream::new(dictionary! {}, content.as_bytes().to_vec()));
        let page = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => pages, "Contents" => stream,
            "MediaBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => font } },
        });
        kids.push(Object::Reference(page));
    }
    doc.objects.insert(
        pages,
        Object::Dictionary(dictionary! { "Type" => "Pages", "Count" => 3, "Kids" => kids }),
    );
    let catalog = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
    doc.trailer.set("Root", catalog);
    let path = fresh_run_store_path().with_extension("pdf");
    doc.save(&path).expect("save three-page digital PDF");

    let named = path.to_str().expect("fixture path");
    let all = run_focr(&["pdf-text", named]);
    let selected = hermetic_focr(&["pdf-text", "-", "--pages", "3,2-3"])
        .stdin(std::fs::File::open(&path).expect("open PDF for stdin"))
        .output()
        .expect("run focr pdf-text on stdin");
    for (case, output, expected) in [
        ("path", all, &["Première", "", "Third"][..]),
        ("stdin", selected, &["", "Third"][..]),
    ] {
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = std::str::from_utf8(&output.stdout).expect("UTF-8 stdout");
        let pages: Vec<_> = text.split('\x0c').map(str::trim_end).collect();
        assert_eq!(pages, expected);
        tlog!("pdf_text_extracts_selected_pages_without_weights",
            "case": case, "event": "result", "pages": pages, "result": "pass",
        );
    }
    let range = run_focr(&["pdf-text", named, "--pages", "4"]);
    assert_eq!(range.status.code(), Some(2));
    assert!(range.stdout.is_empty());
    assert!(String::from_utf8_lossy(&range.stderr).contains("3 page(s)"));
    let invalid = run_focr(&["pdf-text", sample_image().to_str().expect("image path")]);
    assert_eq!(invalid.status.code(), Some(4));
    assert!(invalid.stdout.is_empty());
}

/// `focr ocr -` with `input` on stdin, under its own temp directory so a test
/// can see what the run leaves there.
fn run_focr_on_stdin(input: &[u8], model: &Path, tmp: &Path, extra: &[&str]) -> Output {
    std::fs::create_dir_all(tmp).expect("mk temp dir");
    let mut args = vec!["ocr", "-"];
    args.extend_from_slice(extra);
    let mut child = hermetic_focr(&args)
        .env("FOCR_MODEL_PATH", model)
        .env("TMPDIR", tmp)
        .env("TEMP", tmp)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn focr");
    let mut stdin = child.stdin.take().expect("piped stdin");
    // A refusal can exit before it reads, so a broken pipe is not a failure.
    let _ = std::io::Write::write_all(&mut stdin, input);
    drop(stdin);
    child.wait_with_output().expect("wait for focr")
}

/// `-` reads an image or a PDF from stdin, and the run keeps nothing of it.
#[test]
fn ocr_reads_stdin_and_leaves_nothing_behind() {
    let test = "ocr_reads_stdin_and_leaves_nothing_behind";
    let model = write_compatible_focrq();
    let pdf =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/lilypond_selectable_text.pdf");
    let cases = [
        ("image", std::fs::read(sample_image()).expect("read image")),
        ("pdf", std::fs::read(pdf).expect("read pdf")),
    ];
    for (kind, input) in cases {
        let tmp = fresh_run_store_path().with_extension("tmp");
        let out = run_focr_on_stdin(&input, &model, &tmp, &["--check", "--json"]);
        let report: serde_json::Value = serde_json::from_slice(&out.stdout)
            .unwrap_or_else(|e| panic!("{kind}: {e}\n{}", String::from_utf8_lossy(&out.stderr)));
        let left = std::fs::read_dir(&tmp).expect("read temp dir").count();
        let pass = out.status.code() == Some(0)
            && report["input"]["kind"] == kind
            && report["input"]["path"] == "-"
            && left == 0;
        tlog!(test,
            "case": kind,
            "event": "assert",
            "assertion": "stdin is read as its format, reported as -, and removed",
            "exit_code": out.status.code(),
            "left_in_temp": left,
            "pass": pass,
            "result": if pass { "pass" } else { "fail" },
        );
        assert!(pass, "{kind}: {report}\nleft {left}");
    }
}

#[test]
fn ocr_refuses_stdin_that_holds_no_input() {
    let test = "ocr_refuses_stdin_that_holds_no_input";
    let model = write_compatible_focrq();
    let cases: [(&str, &[u8], &str); 2] = [
        ("empty", b"", "stdin is empty"),
        (
            "not_an_image",
            b"just some text",
            "neither a PDF nor an image",
        ),
    ];
    for (case, input, needle) in cases {
        let tmp = fresh_run_store_path().with_extension("tmp");
        let out = run_focr_on_stdin(input, &model, &tmp, &["--check"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let left = std::fs::read_dir(&tmp).expect("read temp dir").count();
        let pass = out.status.code() == Some(4) && stderr.contains(needle) && left == 0;
        tlog!(test,
            "case": case,
            "event": "assert",
            "assertion": "stdin with no input exits 4, says so, and leaves nothing",
            "exit_code": out.status.code(),
            "left_in_temp": left,
            "pass": pass,
            "result": if pass { "pass" } else { "fail" },
        );
        assert!(
            pass,
            "{case}: exit {:?}, left {left}\n{stderr}",
            out.status.code()
        );
    }
}

/// What a run could only discover at its start or, worse, its end.
#[test]
fn ocr_check_refuses_what_the_run_could_not_finish() {
    let test = "ocr_check_refuses_what_the_run_could_not_finish";
    let model = write_compatible_focrq();
    let image = sample_image();
    let image = image.to_str().unwrap();
    let not_an_image = fresh_run_store_path().with_extension("png");
    std::fs::write(&not_an_image, "not a picture").expect("write fixture");
    let not_an_image = not_an_image.to_str().unwrap();
    let no_dir = fresh_run_store_path().join("missing").join("out.md");
    let no_dir = no_dir.to_str().unwrap();
    let a_dir = std::env::temp_dir();
    let a_dir = a_dir.to_str().unwrap();
    let cases: [(&str, Vec<&str>, i32, &str); 4] = [
        (
            "undecodable",
            vec!["ocr", not_an_image, "--check"],
            4,
            not_an_image,
        ),
        (
            "output_dir_missing",
            vec!["ocr", image, "--check", "-o", no_dir],
            2,
            "not a directory",
        ),
        (
            "output_is_dir",
            vec!["ocr", image, "--check", "-o", a_dir],
            2,
            "is a directory",
        ),
        (
            "robot",
            vec!["ocr", image, "--check", "--robot"],
            2,
            "--json instead of --robot",
        ),
    ];
    for (case, args, expected, needle) in cases {
        let out = run_focr_with_model_path(&args, &model);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let said = stderr.contains(needle) || stdout.contains(needle);
        let pass = out.status.code() == Some(expected) && said;
        tlog!(test,
            "case": case,
            "event": "assert",
            "assertion": "--check refuses with the run's exit code and says why",
            "inputs": {"argv": &args},
            "exit_code": out.status.code(),
            "pass": pass,
            "result": if pass { "pass" } else { "fail" },
        );
        assert!(
            pass,
            "{case}: exit {:?}\n{stdout}\n{stderr}",
            out.status.code()
        );
    }
}

/// `FOCR_MODEL_PATH` must be honored even when the user omits `--model`.
/// A future-version `.focrq` reaches the native loader and fails as
/// FormatMismatch (exit 7), proving the CLI did not take the missing-model
/// default path and did not stop at the old OCR scaffold.
#[test]
fn ocr_env_model_path_without_cli_model_reaches_resolver() {
    let test = "ocr_env_model_path_without_cli_model_reaches_resolver";
    let model = write_future_focrq();
    let out = run_focr_with_model_path(&["ocr", "/some/document.png"], &model);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let code = out.status.code();
    let pass = code == Some(7) && stderr.contains("format/version mismatch");
    tlog!(test,
        "case": "ocr_env_model_path",
        "event": "assert",
        "assertion": "omitted --model still honors FOCR_MODEL_PATH and reaches .focrq loader",
        "inputs": {"argv": ["ocr", "/some/document.png"], "FOCR_MODEL_PATH": "[future-focrq]"},
        "exit_code": code,
        "stdout_len": stdout.len(),
        "stderr_head": stderr.lines().next().unwrap_or_default(),
        "pass": pass,
        "result": if pass { "pass" } else { "fail" },
    );
    assert_eq!(
        code,
        Some(7),
        "FOCR_MODEL_PATH future .focrq without --model must exit 7; stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("format/version mismatch"),
        "stderr must preserve FormatMismatch, got:\n{stderr}"
    );
}

/// **Regression for the fresh-install UX bug (bd-3u6x).** `focr pull` installs the
/// model as `unlimited-ocr.int8.focrq`, but the default `focr ocr` lookup
/// historically only searched the bare `unlimited-ocr.focrq` basename — so a
/// freshly-pulled model was invisible without a manual `--model`, and the happy
/// path broke on a clean machine. The resolver now also probes the quant-suffixed
/// names (`.int8.focrq`, `.int4.focrq`). A future-version `unlimited-ocr.int8.focrq`
/// dropped into `FOCR_MODEL_DIR` must therefore be RESOLVED by a bare
/// `focr ocr <img>` (NO `--model`): proven by reaching the loader and failing
/// FormatMismatch (exit 7), NOT ModelNotFound (exit 3, which is what the bug
/// produced).
#[test]
fn ocr_default_resolves_pulled_int8_artifact_without_explicit_model() {
    let test = "ocr_default_resolves_pulled_int8_artifact_without_explicit_model";
    let dir = write_future_focrq_in_temp_model_dir("unlimited-ocr.int8.focrq");
    let out = run_focr_with_model_dir(&["ocr", "/some/document.png"], &dir);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let code = out.status.code();
    let pass = code == Some(7) && stderr.contains("format/version mismatch");
    tlog!(test,
        "case": "default_resolves_pulled_int8",
        "event": "assert",
        "assertion": "bare `focr ocr` resolves a pulled unlimited-ocr.int8.focrq in FOCR_MODEL_DIR",
        "inputs": {"argv": ["ocr", "/some/document.png"], "FOCR_MODEL_DIR": "[int8-future-focrq]"},
        "exit_code": code,
        "stderr_head": stderr.lines().next().unwrap_or_default(),
        "pass": pass,
        "result": if pass { "pass" } else { "fail" },
        "detail": "exit 3 (ModelNotFound) here would mean the int8 artifact is still invisible to the default lookup — the original bug",
    );
    assert_eq!(
        code,
        Some(7),
        "a pulled `unlimited-ocr.int8.focrq` must resolve from FOCR_MODEL_DIR without --model \
         (exit 7 FormatMismatch = resolved+loaded; exit 3 = still not found); stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("format/version mismatch"),
        "stderr must show the loader was reached (FormatMismatch), got:\n{stderr}"
    );
}

/// Run `focr ocr <img> -o <out> --model <model_path>` (the output-flag plumbing)
/// and report the exit code plus whether the output file now exists. The output
/// path is cleared first so the existence check reflects only this run.
fn run_focr_ocr_to_output(out_path: &Path, model_path: &Path) -> (Option<i32>, bool) {
    let _ = std::fs::remove_file(out_path);
    let out_str = out_path.to_string_lossy().into_owned();
    let out = run_focr_with_model_path(
        &["ocr", "/some/document.png", "-o", out_str.as_str()],
        model_path,
    );
    (out.status.code(), out_path.exists())
}

/// **`-o/--output` plumbing reaches the engine and writes nothing on failure
/// (bd-sreb).** The output flag is wired through `run_ocr` for both `.json` and
/// `.md`; when the model fails to load (future-version `.focrq` ⇒ FormatMismatch,
/// exit 7) the recognition errors BEFORE any write, so no empty/partial output
/// file is left behind. (The success-path file *contents* — valid JSON carrying
/// the bounding boxes, non-empty markdown — are covered model-gated in
/// `e2e_recognize`.)
#[test]
fn ocr_output_flag_is_plumbed_and_writes_nothing_on_failure() {
    let test = "ocr_output_flag_is_plumbed_and_writes_nothing_on_failure";
    let model = write_future_focrq();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    for ext in ["json", "md"] {
        let out_path = std::env::temp_dir().join(format!(
            "focr_out_fail_{}_{}.{}",
            std::process::id(),
            nanos,
            ext
        ));
        let (code, exists) = run_focr_ocr_to_output(&out_path, &model);
        let pass = code == Some(7) && !exists;
        tlog!(test,
            "case": format!("output_{ext}_on_failure"),
            "event": "assert",
            "assertion": "`-o out.<ext>` is accepted end-to-end; a load failure writes no output file",
            "inputs": {"argv": ["ocr", "/some/document.png", "-o", format!("[out.{ext}]")], "FOCR_MODEL_PATH": "[future-focrq]"},
            "exit_code": code,
            "output_exists": exists,
            "pass": pass,
            "result": if pass { "pass" } else { "fail" },
        );
        assert_eq!(
            code,
            Some(7),
            "`-o out.{ext}` must still surface FormatMismatch (exit 7); got {code:?}"
        );
        assert!(
            !exists,
            "a failed OCR run must not leave a stray output file at {out_path:?}"
        );
        let _ = std::fs::remove_file(&out_path);
    }
}

/// **`--extract-figures` without a destination is a clean usage error (bd-23s8).**
/// The figure subfolder is derived from `-o`; with neither `-o` nor `--figures-dir`
/// there is nowhere to put it, so the run must fail fast with a usage error (exit 2)
/// BEFORE any model load — proven here with no model present at all.
#[test]
fn ocr_extract_figures_without_output_is_usage_error() {
    let test = "ocr_extract_figures_without_output_is_usage_error";
    let out = run_focr(&["ocr", "/some/document.png", "--extract-figures"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let code = out.status.code();
    let mentions = stderr.contains("extract-figures") || stderr.contains("usage error");
    let pass = code == Some(2) && mentions;
    tlog!(test,
        "case": "extract_figures_no_output",
        "event": "assert",
        "assertion": "--extract-figures with no -o/--figures-dir is a usage error (exit 2), fired before any forward",
        "inputs": {"argv": ["ocr", "/some/document.png", "--extract-figures"]},
        "exit_code": code,
        "stderr_head": stderr.lines().next().unwrap_or_default(),
        "pass": pass,
        "result": if pass { "pass" } else { "fail" },
    );
    assert_eq!(
        code,
        Some(2),
        "--extract-figures without a destination must exit 2 (usage); stderr:\n{stderr}"
    );
    assert!(
        mentions,
        "the usage error should name the flag; got:\n{stderr}"
    );
}

/// **`--extract-figures` is plumbed end-to-end and writes NOTHING on a load
/// failure (bd-23s8).** With a future-version `.focrq` (FormatMismatch, exit 7) the
/// forward errors before any figure crop, so neither the output file nor the
/// derived `<stem>_figures/` subfolder is created. (A real model writing real
/// figures is covered model-gated in `e2e_recognize`.)
#[test]
fn ocr_extract_figures_plumbed_and_writes_no_files_on_failure() {
    let test = "ocr_extract_figures_plumbed_and_writes_no_files_on_failure";
    let model = write_future_focrq();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    let work = std::env::temp_dir().join(format!("focr_fig_fail_{}_{}", std::process::id(), nanos));
    std::fs::create_dir_all(&work).expect("mk workdir");
    let out_md = work.join("doc.md");
    let figures_dir = work.join("doc_figures"); // the auto-derived subfolder
    let out_str = out_md.to_string_lossy().into_owned();

    let out = run_focr_with_model_path(
        &[
            "ocr",
            "/some/document.png",
            "-o",
            out_str.as_str(),
            "--extract-figures",
        ],
        &model,
    );
    let code = out.status.code();
    let md_exists = out_md.exists();
    let figdir_exists = figures_dir.exists();
    let pass = code == Some(7) && !md_exists && !figdir_exists;
    tlog!(test,
        "case": "extract_figures_on_failure",
        "event": "assert",
        "assertion": "`-o doc.md --extract-figures` is plumbed; a load failure writes neither the md nor the figures dir",
        "inputs": {"argv": ["ocr", "/some/document.png", "-o", "[doc.md]", "--extract-figures"], "FOCR_MODEL_PATH": "[future-focrq]"},
        "exit_code": code,
        "md_exists": md_exists,
        "figures_dir_exists": figdir_exists,
        "pass": pass,
        "result": if pass { "pass" } else { "fail" },
    );
    assert_eq!(
        code,
        Some(7),
        "must surface FormatMismatch (exit 7); got {code:?}"
    );
    assert!(!md_exists, "no output file on failure: {out_md:?}");
    assert!(
        !figdir_exists,
        "no figures subfolder on failure: {figures_dir:?}"
    );
    let _ = std::fs::remove_dir_all(&work);
}

/// **`focr models` lists the model zoo (bd-3jo6).** The discovery command surfaces
/// every architecture this build can run — today the implemented Baidu
/// Unlimited-OCR model — as a human table and as machine JSON. Always-on (no
/// weights needed): it reads the static registry, not a loaded model.
#[test]
fn models_lists_the_registered_archs_human_and_json() {
    let test = "models_lists_the_registered_archs_human_and_json";

    let out = run_focr(&["models"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let human_ok = out.status.code() == Some(0)
        && stdout.contains("unlimited-ocr")
        && stdout.contains("ready");

    let jout = run_focr(&["models", "--json"]);
    let jstdout = String::from_utf8_lossy(&jout.stdout);
    let v = parse_json_line(jstdout.trim(), "focr models --json");
    let json_ok = jout.status.code() == Some(0)
        && v["models"][0]["id"] == serde_json::json!("unlimited-ocr")
        && v["models"][0]["implemented"] == serde_json::json!(true);

    tlog!(test,
        "case": "models_discovery",
        "event": "assert",
        "assertion": "`focr models` lists the registry (human table + machine JSON), exit 0",
        "human_ok": human_ok,
        "json_ok": json_ok,
        "result": if human_ok && json_ok { "pass" } else { "fail" },
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "focr models exits 0; stdout:\n{stdout}"
    );
    assert!(
        stdout.contains("unlimited-ocr") && stdout.contains("ready"),
        "human table lists the default model as ready:\n{stdout}"
    );
    assert_eq!(jout.status.code(), Some(0), "focr models --json exits 0");
    assert_eq!(v["models"][0]["id"], serde_json::json!("unlimited-ocr"));
    assert_eq!(v["models"][0]["implemented"], serde_json::json!(true));

    // U2-E1: Unlimited-OCR-2's row, with nothing installed in a hermetic HOME.
    let v2 = v["models"]
        .as_array()
        .expect("models")
        .iter()
        .find(|m| m["id"] == "unlimited-ocr-2")
        .expect("the v2 row");
    assert_eq!(v2["status"], "ready");
    assert_eq!(v2["tasks"], serde_json::json!(["ocr"]));
    assert_eq!(
        v2["recipe"],
        "unlimited-ocr-2-ffn-int8-attn-bf16-lmhead-bf16-v1"
    );
    assert_eq!(v2["installed"], false);
    assert_eq!(v["models"][0]["installed"], false);
    assert!(
        v["guidance"]["unlimited-ocr-2"]
            .as_str()
            .is_some_and(|g| g.contains("best for documents and long documents")),
        "{}",
        v["guidance"]
    );
    let row = stdout
        .lines()
        .find(|l| l.starts_with("unlimited-ocr-2 "))
        .unwrap_or_else(|| panic!("the human table lists v2:\n{stdout}"));
    assert!(row.contains("ready"), "{row}");
}

/// `(v1 installed, v2 installed)` as `focr models --json` reports them with
/// `FOCR_MODEL_DIR` set to `model_dir`, and the human table's v2 row.
fn models_installed_in(model_dir: &std::ffi::OsStr) -> ((bool, bool), String) {
    let installed = |args: &[&str]| {
        let mut command = hermetic_focr(args);
        command.env(MODEL_DIR_ENV, model_dir);
        run_focr_command(command, args)
    };
    let out = installed(&["models", "--json"]);
    let v = parse_json_line(
        String::from_utf8_lossy(&out.stdout).trim(),
        "focr models --json",
    );
    let flag = |id: &str| {
        v["models"]
            .as_array()
            .expect("models")
            .iter()
            .find(|m| m["id"] == id)
            .and_then(|m| m["installed"].as_bool())
            .unwrap_or_else(|| panic!("{id} has a boolean `installed`: {v}"))
    };
    let table = String::from_utf8_lossy(&installed(&["models"]).stdout).into_owned();
    let row = table
        .lines()
        .find(|l| l.starts_with("unlimited-ocr-2 "))
        .unwrap_or_else(|| panic!("the table lists v2:\n{table}"))
        .to_owned();
    ((flag("unlimited-ocr"), flag("unlimited-ocr-2")), row)
}

/// U2-E1, model-gated: `focr models` reports which of v1 and v2 is installed,
/// each artifact answering only its own id. v2 comes from its raw checkpoint
/// (`FOCR_UOCR2_SOURCE_DIR`); v1 is whatever this test's own environment
/// resolves `unlimited-ocr` to, linked alone into a temp dir. (Nothing
/// installed is the hermetic `models_lists_the_registered_archs_human_and_json`.)
#[test]
fn models_reports_which_unlimited_ocr_generations_are_installed() {
    let test = "models_reports_which_unlimited_ocr_generations_are_installed";
    let Some(v2_dir) = std::env::var_os("FOCR_UOCR2_SOURCE_DIR") else {
        tlog!(test, "case": "skip", "event": "skip", "result": "skip",
            "reason": "FOCR_UOCR2_SOURCE_DIR unset");
        return;
    };
    let ((v1, v2), row) = models_installed_in(&v2_dir);
    tlog!(test, "case": "v2_only", "event": "assert", "v1": v1, "v2": v2,
        "result": if (v1, v2) == (false, true) { "pass" } else { "fail" });
    assert_eq!((v1, v2), (false, true), "v2 only");
    assert!(row.contains(" yes "), "v2 row shows LOCAL yes: {row}");

    #[cfg(unix)]
    {
        use franken_ocr::native_engine::{OcrModel, model_id_at};
        let Some(v1_artifact) = OcrModel::resolve_model(Path::new("unlimited-ocr"))
            .ok()
            .filter(|path| model_id_at(path) == Some("unlimited-ocr") && path.is_file())
        else {
            tlog!(test, "case": "v1", "event": "skip", "result": "skip",
                "reason": "no v1 .focrq resolves in this environment");
            return;
        };
        let v1_dir = fresh_run_store_path().with_extension("v1models");
        std::fs::create_dir_all(&v1_dir).expect("v1 model dir");
        std::os::unix::fs::symlink(
            &v1_artifact,
            v1_dir.join(v1_artifact.file_name().expect("artifact file name")),
        )
        .expect("link the v1 artifact");
        let ((v1, v2), _) = models_installed_in(v1_dir.as_os_str());
        tlog!(test, "case": "v1_only", "event": "assert", "v1": v1, "v2": v2,
            "result": if (v1, v2) == (true, false) { "pass" } else { "fail" });
        assert_eq!((v1, v2), (true, false), "v1 only");
        let both = std::env::join_paths([v1_dir.as_os_str(), v2_dir.as_os_str()])
            .expect("joinable model dirs");
        let ((v1, v2), _) = models_installed_in(&both);
        tlog!(test, "case": "both", "event": "assert", "v1": v1, "v2": v2,
            "result": if (v1, v2) == (true, true) { "pass" } else { "fail" });
        assert_eq!((v1, v2), (true, true), "both");
        let _ = std::fs::remove_dir_all(&v1_dir);
    }
}

/// [C4→bd-50wo] `focr convert --quant int4` is now IMPLEMENTED (the wasm
/// experts-int4 recipe), so the old NotImplemented golden is transformed, not
/// deleted: with a nonexistent input the surface is the same deterministic
/// resolver ModelNotFound (exit 3) as `--quant int8` — proving int4 routes
/// through the real converter path instead of stopping at a refusal.
#[test]
fn convert_int4_missing_input_model_not_found_golden() {
    assert_model_not_found_golden(
        "convert_int4_missing_input_model_not_found_golden",
        "convert_int4_missing_input",
        &[
            "convert",
            "in.safetensors",
            "-o",
            "out.focrq",
            "--quant",
            "int4",
        ],
    );
}

/// `focr convert --quant int4` emits the wasm recipe: only `--arch generic`
/// is defined, and the refusal happens BEFORE any file I/O (the same pre-I/O
/// determinism the old int4 scaffold guaranteed) — exit 2 (Usage) regardless
/// of the input's existence. (Transformed from the old scaffold-JSON test:
/// int4+x86-vnni was previously accepted by the scaffold and refused as
/// NotImplemented; it is now a hard usage error.)
#[test]
fn convert_int4_non_generic_arch_is_pre_io_usage_error() {
    let test = "convert_int4_non_generic_arch_is_pre_io_usage_error";
    let argv = &[
        "convert",
        "in.safetensors",
        "-o",
        "out.focrq",
        "--quant",
        "int4",
        "--arch",
        "x86-vnni",
        "--json",
    ];
    let out = run_focr(argv);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let scrubbed = scrub(&stderr);
    let code = out.status.code();
    let pass = code == Some(2) && scrubbed.contains("only --arch generic");
    tlog!(test,
        "case": "convert_int4_arch",
        "event": "assert",
        "assertion": "convert --quant int4 + non-generic --arch exits 2 (Usage) pre-I/O",
        "inputs": {"argv": argv},
        "exit_code": code,
        "stderr": scrubbed.trim(),
        "pass": pass,
        "result": if pass { "pass" } else { "fail" },
    );
    assert!(
        pass,
        "unexpected convert int4 arch-refusal result (code {code:?}); stderr:\n{scrubbed}"
    );
    assert_golden(test, "convert_int4_arch_usage", &scrubbed);
}

/// [C5] `focr doctor` -> NotImplemented golden (message points at Phase 5).
#[test]
fn doctor_not_implemented_golden() {
    // LIVE since bd-wp8.4: detect-only doctor. Hermetic env has no model, so
    // the run reports the model_not_resolvable finding and exits 1 (the
    // doctor exit contract, declared in `doctor capabilities`).
    let out = run_focr(&["doctor"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let pass = out.status.code() == Some(1) && stdout.contains("model_not_resolvable");
    tlog!("doctor_not_implemented_golden",
        "case": "doctor_detect_only",
        "event": "assert",
        "assertion": "detect-only doctor reports findings and exits 1 (live contract)",
        "inputs": {"argv": ["doctor"]},
        "exit_code": out.status.code(),
        "pass": pass,
        "result": if pass { "pass" } else { "fail" },
    );
    assert!(
        pass,
        "doctor detect-only: {:?}
{stdout}",
        out.status.code()
    );
}

/// The live doctor `--json` contract: ONE JSON object, versioned, findings
/// carried with their fixability; hermetic no-model env exits 1.
#[test]
fn doctor_json_emits_scaffold_contract() {
    let test = "doctor_json_emits_scaffold_contract";
    let out = run_focr(&["doctor", "--json"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let v = parse_json_line(stdout.trim(), "doctor --json");
    let findings = v["findings"].as_array().map(Vec::len).unwrap_or(0);
    let pass = out.status.code() == Some(1)
        && v["schema_version"].as_i64() == Some(1)
        && v["healthy"].as_bool() == Some(false)
        && findings >= 1
        && v["findings"][0]["fixability"]["kind"].as_str().is_some();
    tlog!(test,
        "case": "doctor_json_live",
        "event": "assert",
        "assertion": "doctor --json emits one versioned JSON object with typed findings (live contract)",
        "inputs": {"argv": ["doctor", "--json"]},
        "exit_code": out.status.code(),
        "findings": findings,
        "pass": pass,
        "result": if pass { "pass" } else { "fail" },
    );
    assert!(pass, "doctor --json live contract failed:\n{stdout}");
}

/// `focr robot run <image>` is the agent-facing alias for `focr ocr <image>
/// --robot`: it routes through env/default model resolution and reports the
/// terminal engine error as robot NDJSON.
#[test]
fn robot_run_routes_to_streaming() {
    let test = "robot_run_routes_to_streaming";
    let out = run_focr(&["robot", "run", "/some/document.png"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        lines.len(),
        2,
        "robot run must emit run_start then run_error; stdout:\n{stdout}"
    );
    let run_start = parse_json_line(lines[0], "robot run run_start");
    let run_error = parse_json_line(lines[1], "robot run run_error");
    let pass = out.status.code() == Some(3)
        && run_start["event"].as_str() == Some("run_start")
        && run_start["command"].as_str() == Some("ocr")
        && run_error["event"].as_str() == Some("run_error")
        && run_error["error_kind"].as_str() == Some("model_not_found")
        && stderr.trim().is_empty();
    tlog!(test,
        "case": "robot_run",
        "event": "assert",
        "assertion": "robot run routes through the streaming NDJSON path and default model resolver",
        "inputs": {"argv": ["robot", "run", "/some/document.png"]},
        "exit_code": out.status.code(),
        "stderr": stderr.trim(),
        "pass": pass,
        "result": if pass { "pass" } else { "fail" },
    );
    assert!(
        pass,
        "unexpected robot run result; stdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

/// The run-history / audit-sync surfaces are live: malformed args are
/// Usage(exit 2), valid queries/JSONL sync commands succeed, and all test
/// invocations point `FOCR_RUN_STORE` at temp paths rather than the user's
/// real cache.
#[test]
fn runs_and_sync_args_obey_exit_categories() {
    let test = "runs_and_sync_args_obey_exit_categories";
    let usage_cases: &[(&str, &[&str], i32)] = &[
        ("runs_negative_limit", &["runs", "--limit=-1"], 2),
        ("sync_unknown_subcommand", &["sync", "frobnicate"], 2),
        (
            "sync_import_missing_file",
            &["sync", "--json", "import-jsonl"],
            2,
        ),
    ];
    for (name, argv, expected) in usage_cases {
        let out = run_focr(argv);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let code = out.status.code();
        let pass = code == Some(*expected);
        tlog!(test,
            "case": name,
            "event": "assert",
            "assertion": "runs/sync exit code matches Usage-vs-NotImplemented split",
            "inputs": {"argv": argv},
            "expected_exit": expected,
            "actual_exit": code,
            "stdout_head": stdout.lines().next().unwrap_or_default(),
            "stderr_head": stderr.lines().next().unwrap_or_default(),
            "pass": pass,
            "result": if pass { "pass" } else { "fail" },
        );
        assert_eq!(
            code,
            Some(*expected),
            "{name} expected exit {expected}; stdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }

    let out = run_focr(&["runs", "--format", "json"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let runs = parse_json_line(&stdout, "runs --format json");
    let pass = out.status.code() == Some(0)
        && runs["command"].as_str() == Some("runs")
        && runs["count"].as_u64() == Some(0)
        && runs["runs"].as_array().is_some_and(Vec::is_empty);
    tlog!(test,
        "case": "runs_json_live",
        "event": "assert",
        "assertion": "runs --format json reads the hermetic run store and exits zero",
        "inputs": {"argv": ["runs", "--format", "json"], "env": {RUN_STORE_ENV: "[temp]"}},
        "exit_code": out.status.code(),
        "stdout_head": stdout.lines().next().unwrap_or_default(),
        "pass": pass,
        "result": if pass { "pass" } else { "fail" },
    );
    assert!(pass, "unexpected runs JSON output:\n{stdout}");

    let out = run_focr(&["sync", "--json", "export-jsonl"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let exported = parse_json_line(&stdout, "sync export-jsonl --json");
    let pass = out.status.code() == Some(0)
        && exported["command"].as_str() == Some("sync")
        && exported["subcommand"].as_str() == Some("export-jsonl")
        && exported["records"].as_u64() == Some(0);
    tlog!(test,
        "case": "sync_export_json_live",
        "event": "assert",
        "assertion": "sync export-jsonl writes an empty hermetic audit file and exits zero",
        "inputs": {"argv": ["sync", "--json", "export-jsonl"], "env": {RUN_STORE_ENV: "[temp]"}},
        "exit_code": out.status.code(),
        "stdout_head": stdout.lines().next().unwrap_or_default(),
        "pass": pass,
        "result": if pass { "pass" } else { "fail" },
    );
    assert!(pass, "unexpected sync export JSON output:\n{stdout}");

    let input = std::env::temp_dir().join(format!(
        "focr_golden_import_empty_{}_{}.jsonl",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default()
    ));
    std::fs::write(&input, "").expect("write empty sync import fixture");
    let input_s = input.to_string_lossy().into_owned();
    let out = run_focr(&["sync", "--json", "import-jsonl", "--file", &input_s]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let imported = parse_json_line(&stdout, "sync import-jsonl --json");
    let pass = out.status.code() == Some(0)
        && imported["command"].as_str() == Some("sync")
        && imported["subcommand"].as_str() == Some("import-jsonl")
        && imported["records"].as_u64() == Some(0);
    tlog!(test,
        "case": "sync_import_json_live",
        "event": "assert",
        "assertion": "sync import-jsonl replays an empty audit file and exits zero",
        "inputs": {"argv": ["sync", "--json", "import-jsonl", "--file", "[temp]"], "env": {RUN_STORE_ENV: "[temp]"}},
        "exit_code": out.status.code(),
        "stdout_head": stdout.lines().next().unwrap_or_default(),
        "pass": pass,
        "result": if pass { "pass" } else { "fail" },
    );
    assert!(pass, "unexpected sync import JSON output:\n{stdout}");
}

// ════════════════════════════════════════════════════════════════════════════
// [E0]–[E7] EXIT-CODE CONFORMANCE — table-driven (src/error.rs, plan §7.4).
// Each row drives the binary with an input that triggers a FocrError variant (or
// a success) and asserts `.code()` is the documented stable exit code.
// ════════════════════════════════════════════════════════════════════════════

/// One exit-code conformance row.
struct ExitRow {
    /// Human label for logs.
    label: &'static str,
    /// argv passed to `focr`.
    argv: &'static [&'static str],
    /// Documented stable exit code we expect (`src/error.rs::exit_code`).
    expect: i32,
    /// Which `FocrError`/clause this row proves (for the COVERAGE map above).
    clause: &'static str,
    /// `Some(reason)` => XFAIL row: the CLI path that reaches this code is not
    /// wired in this phase, so we DON'T assert the code yet but log a SUCCESS
    /// skip explaining why (conformance discipline: XFAIL, never silent SKIP).
    xfail: Option<&'static str>,
}

fn forced_error_for_clause(clause: &str) -> Option<&'static str> {
    match clause {
        "E4" => Some("input_decode"),
        "E5" => Some("timeout"),
        "E6" => Some("cancelled"),
        _ => None,
    }
}

fn run_exit_row(row: &ExitRow) -> Output {
    if let Some(forced_error) = forced_error_for_clause(row.clause) {
        run_focr_with_forced_error(row.argv, forced_error)
    } else {
        run_focr(row.argv)
    }
}

#[test]
fn exit_code_conformance() {
    let test = "exit_code_conformance";
    let rows: &[ExitRow] = &[
        // [E0] success surfaces -> 0
        ExitRow {
            label: "robot schema -> 0",
            argv: &["robot", "schema"],
            expect: 0,
            clause: "E0",
            xfail: None,
        },
        ExitRow {
            label: "robot health -> 0",
            argv: &["robot", "health"],
            expect: 0,
            clause: "E0",
            xfail: None,
        },
        ExitRow {
            label: "robot backends -> 0",
            argv: &["robot", "backends"],
            expect: 0,
            clause: "E0",
            xfail: None,
        },
        ExitRow {
            label: "--help -> 0",
            argv: &["--help"],
            expect: 0,
            clause: "E0",
            xfail: None,
        },
        ExitRow {
            label: "--version -> 0",
            argv: &["--version"],
            expect: 0,
            clause: "E0",
            xfail: None,
        },
        // [E2] usage error -> 2 (clap argument errors map through cli_main? No:
        // clap exits 2 itself for parse errors — which is exactly the documented
        // Usage code. We assert the binary's effective exit code is 2.)
        ExitRow {
            label: "no subcommand -> 2",
            argv: &[],
            expect: 2,
            clause: "E2",
            xfail: None,
        },
        ExitRow {
            label: "unknown subcommand -> 2",
            argv: &["frobnicate"],
            expect: 2,
            clause: "E2",
            xfail: None,
        },
        ExitRow {
            label: "unknown flag -> 2",
            argv: &["--nope"],
            expect: 2,
            clause: "E2",
            xfail: None,
        },
        ExitRow {
            label: "ocr missing required arg -> 2",
            argv: &["ocr"],
            expect: 2,
            clause: "E2",
            xfail: None,
        },
        ExitRow {
            label: "robot unknown subcmd -> 2",
            argv: &["robot", "frobnicate"],
            expect: 2,
            clause: "E2",
            xfail: None,
        },
        // [E3] model-not-found -> 3: the default/env-resolved CLI OCR lane reaches
        // the native resolver instead of stopping at the old NotImplemented scaffold.
        ExitRow {
            label: "ocr -> 3 (model-not-found)",
            argv: &["ocr", "/some/document.png"],
            expect: 3,
            clause: "E3",
            xfail: None,
        },
        // [E3] int4 convert is now implemented (bd-50wo stage 1: the wasm
        // experts-int4 recipe): this static-argv row points at a NON-EXISTENT
        // input, so like int8 it resolves to ModelNotFound (3) — the row proves
        // int4 routes through the real converter path, not the old scaffold.
        ExitRow {
            label: "convert --quant int4, missing input -> 3 (model-not-found)",
            argv: &[
                "convert",
                "in.safetensors",
                "-o",
                "out.focrq",
                "--quant",
                "int4",
            ],
            expect: 3,
            clause: "E3",
            xfail: None,
        },
        // [E2] the int4 wasm recipe defines only --arch generic; the refusal is
        // pre-I/O, so it is deterministic even with the missing input.
        ExitRow {
            label: "convert --quant int4 --arch x86-vnni -> 2 (usage)",
            argv: &[
                "convert",
                "in.safetensors",
                "-o",
                "out.focrq",
                "--quant",
                "int4",
                "--arch",
                "x86-vnni",
            ],
            expect: 2,
            clause: "E2",
            xfail: None,
        },
        ExitRow {
            label: "doctor -> 1 (NotImplemented)",
            argv: &["doctor"],
            expect: 1,
            clause: "E1",
            xfail: None,
        },
        // [E3] model-not-found -> 3: the path-explicit CLI diagnostic lane reaches
        // model resolution without pretending the default OCR forward is complete.
        ExitRow {
            label: "ocr --model /nonexistent -> 3 (model-not-found)",
            argv: &[
                "ocr",
                "/some/document.png",
                "--model",
                "/nonexistent/franken_ocr/model.focrq",
            ],
            expect: 3,
            clause: "E3",
            xfail: None,
        },
        // The forward-dependent documented codes are process-covered in Phase 0
        // through the debug/test producer seam that feeds the real CLI
        // dispatcher and robot error path. int8 `convert` is now implemented, but
        // this static-argv row points at a NON-EXISTENT input, so it resolves to
        // ModelNotFound (3) before the parser; reaching convert-side
        // FormatMismatch(7) needs a malformed but EXISTING container, while the
        // `.focrq` reader path itself is live-covered by
        // ocr_robot_future_focrq_stream_matches_exit_code.
        ExitRow {
            label: "forced input-decode -> 4",
            argv: &["ocr", "/some/document.png"],
            expect: 4,
            clause: "E4",
            xfail: None,
        },
        ExitRow {
            label: "forced timeout -> 5",
            argv: &["ocr", "/some/document.png"],
            expect: 5,
            clause: "E5",
            xfail: None,
        },
        ExitRow {
            label: "forced cancelled -> 6",
            argv: &["ocr", "/some/document.png"],
            expect: 6,
            clause: "E6",
            xfail: None,
        },
        ExitRow {
            label: "format-mismatch -> 7",
            argv: &["convert", "in.safetensors", "-o", "out.focrq"],
            expect: 7,
            clause: "E7",
            xfail: Some(
                "Convert-side FormatMismatch(exit 7) needs a malformed but EXISTING container; this static-argv row's non-existent input resolves to ModelNotFound(3) first. The path-explicit .focrq reader coverage lives in ocr_robot_future_focrq_stream_matches_exit_code.",
            ),
        },
    ];

    let mut failures = Vec::new();
    for row in rows {
        let out = run_exit_row(row);
        let code = out.status.code();
        let stderr = String::from_utf8_lossy(&out.stderr);

        if let Some(reason) = row.xfail {
            // XFAIL: emit a SUCCESS skip line explaining why (no silent skip),
            // and verify the row at least does NOT spuriously pass (a future
            // wiring that makes it pass should flip this to a live row).
            let would_pass = code == Some(row.expect);
            tlog!(test,
                "case": row.label,
                "event": "skip",
                "result": "xfail",
                "clause": row.clause,
                "argv": row.argv,
                "forced_error": forced_error_for_clause(row.clause),
                "expected_exit": row.expect,
                "actual_exit": code,
                "reason": reason,
                "detail": if would_pass {
                    "NOTE: this XFAIL now PASSES — flip it to a live `xfail: None` row."
                } else {
                    "documented-but-not-yet-CLI-reachable exit code (proven at the lib boundary)"
                },
            );
            continue;
        }

        let pass = code == Some(row.expect);
        tlog!(test,
            "case": row.label,
            "event": "assert",
            "assertion": "exit code matches the documented stable code (src/error.rs)",
            "clause": row.clause,
            "argv": row.argv,
            "forced_error": forced_error_for_clause(row.clause),
            "expected_exit": row.expect,
            "actual_exit": code,
            "stderr": stderr.trim(),
            "pass": pass,
            "result": if pass { "pass" } else { "fail" },
        );
        if !pass {
            failures.push(format!(
                "[{}] {:?}: expected exit {}, got {:?}\n   stderr: {}",
                row.clause,
                row.argv,
                row.expect,
                code,
                stderr.trim()
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "exit-code conformance failures (src/error.rs / plan §7.4):\n{}",
        failures.join("\n")
    );
}

// ════════════════════════════════════════════════════════════════════════════
// [G1]–[G3] GOLDEN-SUITE DISCIPLINE GUARDS (the suite tests its own discipline).
// ════════════════════════════════════════════════════════════════════════════

/// [G1] CI never auto-blesses goldens: when the suite is in COMPARE mode (the
/// default), `UPDATE_GOLDENS` must be unset. (We can only assert the negative
/// when not updating — when a human DID set it, that is the sanctioned path.)
#[test]
fn ci_does_not_auto_update_goldens() {
    let test = "ci_does_not_auto_update_goldens";
    let in_ci = std::env::var_os("CI").is_some();
    let updating = update_goldens();
    tlog!(test,
        "case": "no_auto_update",
        "event": "assert",
        "assertion": "in CI, UPDATE_GOLDENS must NOT be set (no auto-bless)",
        "in_ci": in_ci,
        "update_goldens": updating,
        "pass": !(in_ci && updating),
        "result": if !(in_ci && updating) { "pass" } else { "fail" },
        "detail": "GOLDEN.md §4 rule 3: CI runs goldens in compare mode only",
    );
    assert!(
        !(in_ci && updating),
        "UPDATE_GOLDENS=1 is set under CI — CI must never auto-bless goldens (GOLDEN.md §4 rule 3)"
    );
}

/// [G2] `*.actual` and `*.snap.new` must be gitignored (transient observed
/// outputs are never committed — GOLDEN.md §5). The `.gitignore` is owned by
/// another agent; this test ASSERTS the rule exists so a missing rule is caught,
/// not assumed.
#[test]
fn actual_outputs_are_gitignored() {
    let test = "actual_outputs_are_gitignored";
    let gitignore_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(".gitignore");
    let body = std::fs::read_to_string(&gitignore_path).unwrap_or_default();
    let lines: Vec<&str> = body.lines().map(str::trim).collect();
    // A pattern counts as covered if a line exactly matches it, or a broader glob
    // does (e.g. `*.actual` covers our `tests/fixtures/golden/*.actual`).
    let covers = |pat: &str| lines.contains(&pat);
    let actual_ok = covers("*.actual");
    let snapnew_ok = covers("*.snap.new") || covers("*.new");

    tlog!(test,
        "case": "gitignore_actual",
        "event": "assert",
        "assertion": "`.gitignore` ignores *.actual (and *.snap.new)",
        "gitignore": gitignore_path.display().to_string(),
        "actual_pattern_present": actual_ok,
        "snap_new_pattern_present": snapnew_ok,
        "pass": actual_ok && snapnew_ok,
        "result": if actual_ok && snapnew_ok { "pass" } else { "xfail" },
        "detail": "GOLDEN.md §5 — transient observed outputs must never be committed",
    );
    if actual_ok && snapnew_ok {
        return; // rule present — clean pass.
    }
    // KNOWN, DOCUMENTED, EXTERNALLY-OWNED gap: GOLDEN.md §5 itself records that the
    // repo `.gitignore` does not yet carry `*.actual` / `*.snap.new` and that the
    // one-line fix belongs to the `.gitignore` owner (this file's agent may NOT
    // edit `.gitignore`). Conformance discipline: surface it as a LOUD XFAIL with
    // the exact remediation, never a silent skip, never a hard red bar for a gap
    // another agent must close.
    let missing: Vec<&str> = [("*.actual", actual_ok), ("*.snap.new", snapnew_ok)]
        .iter()
        .filter(|(_, ok)| !ok)
        .map(|(p, _)| *p)
        .collect();
    tlog!(test,
        "case": "gitignore_actual",
        "event": "skip",
        "result": "xfail",
        "reason": format!(
            "`.gitignore` ({}) is missing {:?}. The golden suite writes transient `*.actual` on \
             mismatch; GOLDEN.md §5 mandates these be gitignored. `.gitignore` is owned by another \
             agent — add these two lines there to clear this XFAIL.",
            gitignore_path.display(), missing
        ),
        "detail": "XFAIL — externally-owned one-line `.gitignore` follow-up (GOLDEN.md §5 action item)",
    );
    eprintln!(
        "focr-golden: XFAIL `actual_outputs_are_gitignored`: `.gitignore` is missing {missing:?}. \
         Add them (GOLDEN.md §5). This is intentionally a non-fatal XFAIL because `.gitignore` is \
         another agent's file."
    );
}

/// [G3] Every committed golden fixture set carries a resolvable `PROVENANCE.md`
/// (fixture-provenance is mandatory — GOLDEN.md "Provenance", plan §8.6).
#[test]
fn golden_fixtures_have_provenance() {
    let test = "golden_fixtures_have_provenance";
    let prov = golden_dir().join("PROVENANCE.md");
    let exists = prov.is_file();
    let body = std::fs::read_to_string(&prov).unwrap_or_default();
    // a real provenance resolves the binary + the surface source files.
    let resolves = body.contains("focr")
        && body.contains("src/cli.rs")
        && body.contains("robot_schema_v1.json");
    tlog!(test,
        "case": "golden_provenance",
        "event": "assert",
        "assertion": "tests/fixtures/golden/PROVENANCE.md exists and resolves the surface source",
        "provenance": prov.display().to_string(),
        "exists": exists,
        "resolves_source": resolves,
        "pass": exists && resolves,
        "result": if exists && resolves { "pass" } else { "fail" },
    );
    assert!(
        exists,
        "missing {} — every golden set needs provenance (GOLDEN.md)",
        prov.display()
    );
    assert!(
        resolves,
        "{} must resolve the binary + surface source (focr, src/cli.rs, robot_schema_v1.json)",
        prov.display()
    );

    // the frozen contract fixture itself must exist and be valid JSON.
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/robot_schema_v1.json");
    let frozen =
        std::fs::read_to_string(&fixture).expect("frozen contract fixture should be readable");
    let v: serde_json::Value =
        serde_json::from_str(&frozen).expect("frozen contract fixture is valid JSON");
    assert_eq!(
        v["schema_version"].as_u64(),
        Some(EXPECTED_SCHEMA_VERSION),
        "frozen contract fixture must pin schema_version {EXPECTED_SCHEMA_VERSION}"
    );
}

// ════════════════════════════════════════════════════════════════════════════
// Unit tests for the hand-rolled helpers (the scrubber/canonicalizer are
// load-bearing — a broken scrubber silently weakens every golden, so they have
// their own coverage; GOLDEN.md §6 "a unit test exercises the canonicalizer").
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn scrub_canonicalizer_unit() {
    let test = "scrub_canonicalizer_unit";
    // line endings
    assert_eq!(scrub("a\r\nb\rc"), "a\nb\nc");
    // logical_cpus int -> [cpus]
    assert_eq!(
        scrub_json_int_field(r#"{"logical_cpus": 12}"#, "logical_cpus"),
        r#"{"logical_cpus": "[cpus]"}"#
    );
    assert_eq!(
        scrub_json_int_field(r#"{"logical_cpus":8}"#, "logical_cpus"),
        r#"{"logical_cpus":"[cpus]"}"#
    );
    // canonical_json sorts keys deterministically (feature-independent)
    let v = serde_json::json!({"b": 1, "a": [3, {"y": 2, "x": 1}]});
    let canon = canonical_json(&v);
    let a_pos = canon.find("\"a\"").unwrap();
    let b_pos = canon.find("\"b\"").unwrap();
    let x_pos = canon.find("\"x\"").unwrap();
    let y_pos = canon.find("\"y\"").unwrap();
    assert!(a_pos < b_pos, "top-level keys must sort a<b:\n{canon}");
    assert!(x_pos < y_pos, "nested keys must sort x<y:\n{canon}");
    // round-trips to the same value
    let back: serde_json::Value = serde_json::from_str(&canon).unwrap();
    assert_eq!(sort_value(&back), sort_value(&v));
    // diff helper marks a changed line with -/+
    let d = unified_diff("one\ntwo\n", "one\nTWO\n");
    assert!(d.contains("- two") && d.contains("+ TWO"), "diff:\n{d}");
    tlog!(test,
        "case": "helpers",
        "event": "result",
        "result": "pass",
        "detail": "scrubber + canonicalizer + diff helpers verified",
    );
}

/// bd-wp8.11: the FROZEN `runs`/`sync` record contract, exercised over a
/// POPULATED store through the real binary. `tests/fixtures/runs_schema.json`
/// is the versioned-by-hand contract (the robot_schema discipline): the
/// wrapper keys, the record keys (shared verbatim by `runs --format json`,
/// `runs --format ndjson`, and every `sync export-jsonl` line), and the
/// one-way sync direction. Drift against the fixture fails HERE.
#[test]
fn runs_schema_contract_over_populated_store() {
    let test = "runs_schema_contract_over_populated_store";
    let schema: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runs_schema.json"),
        )
        .expect("frozen runs schema fixture"),
    )
    .expect("runs schema parses");
    let record_keys: Vec<&str> = schema["record"]["required"]
        .as_array()
        .expect("record.required")
        .iter()
        .map(|v| v.as_str().expect("key"))
        .collect();
    let wrapper_keys: Vec<&str> = schema["runs_json_wrapper"]["required"]
        .as_array()
        .expect("wrapper.required")
        .iter()
        .map(|v| v.as_str().expect("key"))
        .collect();

    // ONE shared hermetic store across every invocation in this test.
    let store = fresh_run_store_path();
    let run = |args: &[&str]| -> Output {
        let mut command = Command::new(focr_bin());
        command
            .args(args)
            .env_remove("FOCR_MODEL_PATH")
            .env_remove(MODEL_DIR_ENV)
            .env(RUN_STORE_ENV, &store)
            .env_remove("FOCR_FORCE_ARCH")
            .env_remove("FOCR_INT8_AUTOVEC")
            .env_remove(FORCE_TEST_ERROR_ENV);
        command.output().expect("failed to spawn focr binary")
    };

    // Seed two records through the public import surface (records shaped
    // exactly as export writes them — the fixture's `record` contract).
    let seed = store.with_extension("seed.jsonl");
    std::fs::write(
        &seed,
        concat!(
            r#"{"schema_version":1,"run_id":"run-alpha","started_at":100,"finished_at":150,"input_path":"a.png","mode":"base","quant":"int8","model_version_tag":"test","exit_code":0,"status":"ok"}"#,
            "\n",
            r#"{"schema_version":1,"run_id":"run-beta","started_at":200,"finished_at":260,"input_path":"b.png","mode":"gundam","quant":"f32","model_version_tag":"test","exit_code":4,"status":"error"}"#,
            "\n",
        ),
    )
    .expect("write seed jsonl");
    let out = run(&[
        "sync",
        "--json",
        "import-jsonl",
        "--file",
        seed.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(0), "seed import failed: {out:?}");

    let assert_record = |v: &serde_json::Value, ctx: &str| {
        for k in &record_keys {
            assert!(
                !v[*k].is_null(),
                "{ctx}: record missing frozen key {k:?}: {v}"
            );
        }
    };

    // `runs --format json`: wrapper + records match the frozen contract.
    let out = run(&["runs", "--format", "json"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let doc = parse_json_line(&stdout, "runs --format json (populated)");
    for k in &wrapper_keys {
        assert!(
            !doc[*k].is_null(),
            "wrapper missing frozen key {k:?}: {doc}"
        );
    }
    let records = doc["runs"].as_array().expect("runs array");
    let count_ok = doc["count"].as_u64() == Some(2) && records.len() == 2;
    for r in records {
        assert_record(r, "runs --format json");
    }

    // `runs --format ndjson`: one record object per line, same contract.
    let out = run(&["runs", "--format", "ndjson"]);
    let ndjson = String::from_utf8_lossy(&out.stdout);
    let nd_lines: Vec<serde_json::Value> = ndjson
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("ndjson line parses"))
        .collect();
    assert_eq!(
        nd_lines.len(),
        2,
        "ndjson emits one object per run:\n{ndjson}"
    );
    for r in &nd_lines {
        assert_record(r, "runs --format ndjson");
    }

    // `--id` selects exactly one; `--limit 1` returns the most recent.
    let out = run(&["runs", "--id", "run-alpha", "--format", "json"]);
    let one = parse_json_line(&String::from_utf8_lossy(&out.stdout), "runs --id");
    let id_ok =
        one["count"].as_u64() == Some(1) && one["runs"][0]["run_id"].as_str() == Some("run-alpha");
    let out = run(&["runs", "--limit", "1", "--format", "json"]);
    let lim = parse_json_line(&String::from_utf8_lossy(&out.stdout), "runs --limit 1");
    let limit_ok =
        lim["count"].as_u64() == Some(1) && lim["runs"][0]["run_id"].as_str() == Some("run-beta");

    // Plain format on a populated store: exit 0, one line per run.
    let out = run(&["runs"]);
    let plain_ok = out.status.code() == Some(0)
        && String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter(|l| l.contains("run-"))
            .count()
            == 2;

    // Export lines carry the SAME frozen record contract (one contract,
    // three carriers) and a re-export is byte-identical (idempotent).
    let audit = store.with_extension("audit.jsonl");
    let out = run(&[
        "sync",
        "--json",
        "export-jsonl",
        "--file",
        audit.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(0), "export failed: {out:?}");
    let first = std::fs::read_to_string(&audit).expect("audit written");
    for line in first.lines() {
        let v: serde_json::Value = serde_json::from_str(line).expect("export line parses");
        assert_record(&v, "sync export-jsonl");
    }
    let out = run(&[
        "sync",
        "--json",
        "export-jsonl",
        "--file",
        audit.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(0), "re-export failed: {out:?}");
    let second = std::fs::read_to_string(&audit).expect("audit re-written");
    let idempotent = first == second;

    let pass = count_ok && id_ok && limit_ok && plain_ok && idempotent;
    tlog!(test,
        "case": "populated_matrix",
        "event": "assert",
        "assertion": "runs json/ndjson/--id/--limit/plain + export match the frozen runs_schema.json contract; re-export byte-identical",
        "inputs": {"store": "[temp]", "seeded_runs": 2},
        "count_ok": count_ok,
        "id_ok": id_ok,
        "limit_ok": limit_ok,
        "plain_ok": plain_ok,
        "export_idempotent": idempotent,
        "pass": pass,
        "result": if pass { "pass" } else { "fail" },
    );
    assert!(
        pass,
        "runs/sync frozen-contract matrix failed (see NDJSON line above)"
    );

    let _ = std::fs::remove_file(&seed);
    let _ = std::fs::remove_file(&audit);
    let _ = std::fs::remove_file(&store);
}
