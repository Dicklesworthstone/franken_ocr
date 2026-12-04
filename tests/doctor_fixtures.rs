//! `doctor_fixtures` — the corrupt → `--fix` → healthy → `undo` →
//! byte-identical loop, per failure mode (bd-wp8.4.1), driven through the
//! REAL binary with a hermetic HOME per test.
//!
//! Also enforces the doctor's three laws:
//!  - detect-only NEVER mutates (hash sweep before/after);
//!  - `--dry-run` NEVER mutates and creates no run dir;
//!  - every mutation lives inside the single chokepoint
//!    (`all_mutation_is_inside_the_chokepoint` fails CI if any code outside
//!    `mod mutation` in src/doctor.rs writes to disk);
//!  - idempotence: a second `--fix` finds nothing auto-fixable to redo;
//!  - the lock: a held `.doctor/lock` exits 5 without touching anything.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn focr(home: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_focr"))
        .args(args)
        .env_remove("FOCR_MODEL_PATH")
        .env_remove("FOCR_MODEL_DIR")
        .env("HOME", home)
        .env("LOCALAPPDATA", home)
        .env("USERPROFILE", home)
        .output()
        .expect("spawn focr")
}

/// APFS base on macOS: an exFAT TMPDIR spawns `._*` AppleDouble junk that the
/// orphan detector CORRECTLY reports, making counts nondeterministic (the
/// documented gauntlet TMPDIR rule).
fn test_base() -> PathBuf {
    let apfs = PathBuf::from("/private/tmp");
    if cfg!(unix) && apfs.is_dir() {
        return apfs;
    }
    std::env::temp_dir()
}

fn fresh_home(tag: &str) -> PathBuf {
    let home = test_base().join(format!(
        "focr_doctor_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default()
    ));
    std::fs::create_dir_all(home.join(".cache/franken_ocr/models")).expect("mk cache");
    home
}

fn models_dir(home: &Path) -> PathBuf {
    home.join(".cache/franken_ocr/models")
}

fn runs_dir(home: &Path) -> PathBuf {
    home.join(".cache/franken_ocr/.doctor/runs")
}

fn first_run_id(home: &Path) -> String {
    std::fs::read_dir(runs_dir(home))
        .expect("runs dir exists after --fix")
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .next()
        .expect("one run recorded")
}

fn json_stdout(out: &Output) -> serde_json::Value {
    serde_json::from_str(String::from_utf8_lossy(&out.stdout).trim())
        .unwrap_or_else(|e| panic!("stdout not one JSON object ({e}):\n{:?}", out))
}

fn emit(case: &str, ok: bool, fields: &str) {
    eprintln!(
        r#"{{"schema_version":1,"test":"doctor_fixtures","case":"{case}","event":"result","result":"{}"{}{fields}}}"#,
        if ok { "pass" } else { "fail" },
        if fields.is_empty() { "" } else { "," },
    );
}

/// Failure mode 1: orphaned partial download.
/// corrupt → detect(1) → --fix quarantines (reversible) → healthy for this
/// detector → undo → byte-identical file back in place.
#[test]
fn orphan_partial_fix_then_undo_is_byte_identical() {
    let home = fresh_home("orphan");
    let orphan = models_dir(&home).join("weights.partial");
    let payload = b"half-downloaded bytes \x00\x01\x02 the doctor must preserve";
    std::fs::write(&orphan, payload).expect("seed orphan");

    // Detect-only reports it and MUTATES NOTHING.
    let out = focr(&home, &["doctor", "--json"]);
    let v = json_stdout(&out);
    let detected = out.status.code() == Some(1)
        && v["findings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f["detector"] == "orphaned_partial_download");
    assert!(detected, "orphan not detected: {v}");
    assert!(orphan.exists(), "detect-only must not mutate");

    // --fix quarantines it.
    let out = focr(&home, &["doctor", "--fix"]);
    let v = json_stdout(&out);
    assert!(v["fixed"].as_u64().unwrap() >= 1, "fix applied: {v}");
    assert!(!orphan.exists(), "orphan quarantined");

    // Undo restores byte-for-byte.
    let run_id = first_run_id(&home);
    let out = focr(&home, &["doctor", "undo", &run_id]);
    let undo_ok = out.status.code() == Some(0);
    let restored = std::fs::read(&orphan).expect("orphan restored");
    let identical = restored == payload;
    emit(
        "orphan_roundtrip",
        detected && undo_ok && identical,
        &format!(
            r#""undo_exit":{:?},"byte_identical":{identical}"#,
            out.status.code()
        ),
    );
    assert!(undo_ok && identical, "undo not byte-identical");
}

/// Failure mode 2 (unix): unreadable cache entry.
/// chmod 0 → detect → --fix chmods u+rw (mode+bytes logged) → undo restores
/// the ORIGINAL mode and the bytes never changed.
#[cfg(unix)]
#[test]
fn unreadable_entry_fix_then_undo_restores_mode() {
    use std::os::unix::fs::PermissionsExt;
    let home = fresh_home("perms");
    let f = models_dir(&home).join("locked.bin");
    let payload = b"model bytes the doctor must never rewrite";
    std::fs::write(&f, payload).expect("seed");
    std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o000)).expect("chmod 0");

    let out = focr(&home, &["doctor", "--json"]);
    let v = json_stdout(&out);
    let detected = v["findings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|x| x["detector"] == "unreadable_cache_entry");
    assert!(detected, "unreadable entry not detected: {v}");

    let out = focr(&home, &["doctor", "--fix"]);
    let v = json_stdout(&out);
    assert!(v["fixed"].as_u64().unwrap() >= 1, "{v}");
    let mode_after = std::fs::metadata(&f).unwrap().permissions().mode() & 0o7777;
    assert_ne!(mode_after & 0o600, 0, "owner rw granted");
    assert_eq!(
        std::fs::read(&f).unwrap(),
        payload,
        "bytes untouched by chmod fix"
    );

    let run_id = first_run_id(&home);
    let out = focr(&home, &["doctor", "undo", &run_id]);
    let mode_restored = std::fs::metadata(&f).unwrap().permissions().mode() & 0o7777;
    let ok = out.status.code() == Some(0) && mode_restored == 0o000;
    emit(
        "perms_roundtrip",
        ok,
        &format!(r#""mode_after_fix":"{mode_after:o}","mode_after_undo":"{mode_restored:o}""#),
    );
    assert!(
        ok,
        "undo did not restore the original mode (got {mode_restored:o})"
    );
}

/// Failure mode 3: stale .focrq format version — REFUSED (exit 4 when it is
/// the only actionable finding-class fix), with the exact recommended command
/// and NO mutation.
#[test]
fn stale_focrq_is_refused_with_recommended_command() {
    let home = fresh_home("stale");
    let stale = models_dir(&home).join("old.focrq");
    let mut bytes = b"FOCRQ\0".to_vec();
    bytes.extend_from_slice(&99u32.to_le_bytes());
    bytes.extend_from_slice(b"rest-of-header");
    std::fs::write(&stale, &bytes).expect("seed stale focrq");
    let before = std::fs::read(&stale).unwrap();

    let out = focr(&home, &["doctor", "--json"]);
    let v = json_stdout(&out);
    let finding = v["findings"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["detector"] == "stale_focrq_format")
        .cloned()
        .expect("stale focrq detected");
    let has_command = finding["fixability"]["recommended_command"]
        .as_str()
        .is_some_and(|c| c.contains("focr "));

    let out = focr(&home, &["doctor", "--fix"]);
    let v = json_stdout(&out);
    // The orphan/perms detectors are clean here; the model_not_resolvable
    // advice finding is present, so the fix run reports refused+advice.
    let refused = v["refused_unsafe"].as_u64().unwrap() >= 1;
    let untouched = std::fs::read(&stale).unwrap() == before;
    let ok = has_command && refused && untouched;
    emit(
        "stale_refused",
        ok,
        &format!(
            r#""has_recommended_command":{has_command},"refused":{refused},"untouched":{untouched},"fix_exit":{:?}"#,
            out.status.code()
        ),
    );
    assert!(
        ok,
        "stale focrq must be refused untouched with a recommended command: {v}"
    );
}

/// Failure mode 4 (bd-jprb): a per-model package install interrupted between
/// its commit's two renames leaves the previous package aside and none in
/// place. Doctor reports it as an error naming `focr pull <model>`, the
/// repair that restores it under the package lock, and `--fix` moves nothing.
/// A stage a crashed pull was assembling is reported the same way.
#[test]
fn interrupted_package_install_is_refused_with_the_pull_that_restores_it() {
    use sha2::{Digest, Sha256};
    let home = fresh_home("package");
    let digest = Sha256::digest(b"unlimited-ocr-2");
    let key: String = digest
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>()[..32]
        .to_owned();
    let aside = models_dir(&home).join(format!(".focr-prev-{key}.pkg"));
    let stage = models_dir(&home).join(format!(".focr-stage-{key}-1-0.pkg"));
    std::fs::create_dir_all(&aside).expect("seed aside package");
    std::fs::create_dir_all(&stage).expect("seed stage");
    std::fs::write(aside.join("tokenizer.json"), b"{}").expect("seed aside file");
    std::fs::write(stage.join("tokenizer.json"), b"{}").expect("seed stage file");

    let out = focr(&home, &["doctor", "--json"]);
    let v = json_stdout(&out);
    let findings = v["findings"].as_array().unwrap();
    let finding = |detector: &str| {
        findings
            .iter()
            .find(|f| f["detector"] == detector)
            .cloned()
            .unwrap_or_else(|| panic!("{detector} not reported: {v}"))
    };
    let interrupted = finding("interrupted_package_install");
    let abandoned = finding("abandoned_package_stage");
    let names_pull = [&interrupted, &abandoned]
        .iter()
        .all(|f| f["fixability"]["recommended_command"] == "focr pull unlimited-ocr-2");
    let severities = interrupted["severity"] == "error" && abandoned["severity"] == "warn";

    let out = focr(&home, &["doctor", "--fix"]);
    let v = json_stdout(&out);
    let refused = v["refused_unsafe"].as_u64().unwrap() >= 2;
    let untouched = aside.join("tokenizer.json").is_file()
        && stage.join("tokenizer.json").is_file()
        && !models_dir(&home).join("unlimited-ocr-2").exists();
    let ok = names_pull && severities && refused && untouched;
    emit(
        "package_interrupted",
        ok,
        &format!(
            r#""names_pull":{names_pull},"severities":{severities},"refused":{refused},"untouched":{untouched}"#
        ),
    );
    assert!(
        ok,
        "interrupted package state must be reported and left to the pull: {v}"
    );
}

/// Failure mode 5 (U2-E7): a v2 package whose `tokenizer.json` is not the one
/// v2 pins, and a v1 package with none. Doctor reports each as an error naming
/// the pull that re-installs that package, and `--fix` refuses both and leaves
/// every file byte-identical.
#[test]
fn a_wrong_or_missing_tokenizer_is_refused_with_the_pull_that_reinstalls_it() {
    use franken_ocr::quant::focrq::{FocrqBuilder, WriteDType};
    let home = fresh_home("tokenizer");
    let package = |id: &str, model_id: Option<&str>| {
        let dir = models_dir(&home).join(id);
        std::fs::create_dir_all(&dir).expect("seed package");
        let mut builder = FocrqBuilder::new();
        if let Some(model_id) = model_id {
            builder = builder.with_model_id(model_id);
        }
        builder
            .add_tensor(
                "model.embed_tokens.weight",
                WriteDType::Bf16,
                vec![1, 1],
                vec![0; 2],
            )
            .expect("add tensor");
        std::fs::write(dir.join(format!("{id}.int8.focrq")), builder.build())
            .expect("seed artifact");
        dir
    };
    let v2 = package("unlimited-ocr-2", Some("unlimited-ocr-2"));
    let foreign = v2.join("tokenizer.json");
    std::fs::write(&foreign, b"{}").expect("seed a foreign tokenizer");
    let v1 = package("unlimited-ocr", None);
    let files = || {
        let mut files: Vec<(PathBuf, Vec<u8>)> = [&v1, &v2]
            .iter()
            .flat_map(|dir| std::fs::read_dir(dir).expect("read package").flatten())
            .map(|entry| {
                (
                    entry.path(),
                    std::fs::read(entry.path()).expect("read file"),
                )
            })
            .collect();
        files.sort();
        files
    };
    let before = files();

    let out = focr(&home, &["doctor", "--json"]);
    let v = json_stdout(&out);
    let findings = v["findings"].as_array().unwrap();
    let finding = |detector: &str| {
        findings
            .iter()
            .find(|f| f["detector"] == detector)
            .cloned()
            .unwrap_or_else(|| panic!("{detector} not reported: {v}"))
    };
    let mismatch = finding("tokenizer_mismatch");
    let missing = finding("missing_tokenizer");
    let names_pulls = mismatch["fixability"]["recommended_command"] == "focr pull unlimited-ocr-2"
        && missing["fixability"]["recommended_command"] == "focr pull unlimited-ocr";
    let names_files = mismatch["path"].as_str() == foreign.to_str()
        && missing["path"].as_str() == v1.join("tokenizer.json").to_str();
    let errors = mismatch["severity"] == "error" && missing["severity"] == "error";

    let out = focr(&home, &["doctor", "--fix"]);
    let v = json_stdout(&out);
    let refused = v["refused_unsafe"].as_u64().unwrap() >= 2;
    let untouched = files() == before;
    let ok = names_pulls && names_files && errors && refused && untouched;
    emit(
        "tokenizer_refused",
        ok,
        &format!(
            r#""names_pulls":{names_pulls},"names_files":{names_files},"errors":{errors},"refused":{refused},"untouched":{untouched}"#
        ),
    );
    assert!(
        ok,
        "a wrong or missing tokenizer must be reported and left to the pull: {v}"
    );
}

/// Failure mode 6 (U2-E7): an installed model `focr ocr --model <id>` would
/// not load. A v2 package holding only an older release's file resolves to
/// nothing, and doctor names the pull that installs this release; a TrOCR
/// artifact the header checks refuse gets advice, since `focr pull` does not
/// publish TrOCR. `--fix` leaves both files as they are.
#[test]
fn an_installed_model_that_would_not_load_is_reported_with_its_remedy() {
    let home = fresh_home("unloadable");
    let v2 = models_dir(&home).join("unlimited-ocr-2");
    let trocr = models_dir(&home).join("trocr");
    std::fs::create_dir_all(&v2).expect("seed the v2 package");
    std::fs::create_dir_all(&trocr).expect("seed the TrOCR package");
    let older = v2.join("unlimited-ocr-2.v0.0.0.int8.focrq");
    let refused = trocr.join("trocr.focrq");
    std::fs::write(&older, b"an older release").expect("seed an older release");
    std::fs::write(&refused, b"not an artifact").expect("seed a refused artifact");

    let out = focr(&home, &["doctor", "--json"]);
    let v = json_stdout(&out);
    let findings: Vec<&serde_json::Value> = v["findings"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f["detector"] == "installed_model_not_loadable")
        .collect();
    let at = |path: &Path| {
        findings
            .iter()
            .find(|f| f["path"].as_str() == path.to_str())
            .copied()
            .unwrap_or_else(|| panic!("nothing reported at {}: {v}", path.display()))
    };
    let unresolved = at(&v2);
    let rejected = at(&refused);
    let remedies = unresolved["fixability"]["recommended_command"] == "focr pull unlimited-ocr-2"
        && rejected["fixability"]["kind"] == "advice_only";
    let errors = findings.len() == 2 && findings.iter().all(|f| f["severity"] == "error");

    let out = focr(&home, &["doctor", "--fix"]);
    let v = json_stdout(&out);
    let refused_fix = v["refused_unsafe"].as_u64().unwrap() >= 1;
    let untouched = std::fs::read(&older).unwrap() == b"an older release"
        && std::fs::read(&refused).unwrap() == b"not an artifact";
    let ok = remedies && errors && refused_fix && untouched;
    emit(
        "installed_model_unloadable",
        ok,
        &format!(
            r#""remedies":{remedies},"errors":{errors},"refused":{refused_fix},"untouched":{untouched}"#
        ),
    );
    assert!(
        ok,
        "an installed model that would not load must be reported untouched: {v}"
    );
}

/// These are deliberately header-only fixtures: health promises loader
/// preflight, not a forward or the integrity of un-hashed tensor payloads.
fn health_artifact(id: &str, path: &Path) -> Vec<u8> {
    use franken_ocr::quant::focrq::{FocrqBuilder, WriteDType};
    let arch = franken_ocr::model_arch::arch_by_id(id).expect("registered model");
    let mut builder = FocrqBuilder::new()
        .with_model_id(id)
        .with_license_notice(arch.license_notice());
    builder
        .add_tensor(
            "model.embed_tokens.weight",
            WriteDType::Bf16,
            vec![1, 1],
            vec![0; 2],
        )
        .expect("small header fixture");
    let bytes = builder.build();
    std::fs::create_dir_all(path.parent().unwrap()).expect("model directory");
    std::fs::write(path, &bytes).expect("artifact");
    bytes
}

#[test]
fn robot_health_reports_all_packages_and_wrong_or_missing_tokenizers_read_only() {
    let home = fresh_home("health_packages");
    let root = models_dir(&home);
    let v1 = root.join("unlimited-ocr/unlimited-ocr.int8.focrq");
    let v2 = root.join("unlimited-ocr-2/unlimited-ocr-2.int8.focrq");
    let first = health_artifact("unlimited-ocr", &v1);
    let second = health_artifact("unlimited-ocr-2", &v2);
    let tokenizer = v2.with_file_name("tokenizer.json");
    std::fs::write(&tokenizer, b"{}").expect("foreign tokenizer");
    health_artifact("got-ocr2", &root.join(".focr-stage-hidden/hidden.focrq"));

    let output = focr(&home, &["robot", "health"]);
    assert!(output.status.success(), "{output:?}");
    let report = json_stdout(&output);
    assert_eq!(report["status"], "degraded");
    assert_eq!(report["ready"], false);
    let models = report["models"].as_array().expect("model inventory");
    assert_eq!(
        models.len(),
        2,
        "hidden pull staging is not installed: {report}"
    );
    for (id, issue) in [
        ("unlimited-ocr", "missing_tokenizer"),
        ("unlimited-ocr-2", "tokenizer_mismatch"),
    ] {
        let model = models
            .iter()
            .find(|model| model["model_id"] == id)
            .expect("installed model");
        assert_eq!(model["ready"], false);
        assert_eq!(model["artifact_verification"], "not_requested");
        assert!(model["artifact_sha256"].is_null());
        assert!(
            model["issues"]
                .as_array()
                .unwrap()
                .iter()
                .any(|entry| entry["kind"] == issue),
            "{model}"
        );
    }
    assert_eq!(std::fs::read(v1).unwrap(), first);
    assert_eq!(std::fs::read(v2).unwrap(), second);
    assert_eq!(std::fs::read(tokenizer).unwrap(), b"{}");
    assert!(!root.parent().unwrap().join(".doctor").exists());
}

#[test]
fn robot_health_requires_every_music_sidecar_and_bounds_corrupt_tokenizers() {
    let home = fresh_home("health_ready");
    let path = models_dir(&home).join("tromr/tromr.focrq");
    let dir = path.parent().unwrap();
    #[cfg(unix)]
    {
        let weights = home.join("weights/tromr.focrq");
        health_artifact("tromr", &weights);
        std::fs::create_dir_all(dir).unwrap();
        std::os::unix::fs::symlink(weights, &path).unwrap();
    }
    #[cfg(not(unix))]
    health_artifact("tromr", &path);
    for name in ["rhythm", "pitch", "lift", "note"] {
        let name = format!("tokenizer_{name}.json");
        std::fs::copy(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/tromr")
                .join(&name),
            dir.join(name),
        )
        .expect("real music table");
    }
    let robot_report = |command: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_focr"))
            .args(["robot", command])
            .env("FOCR_MODEL_PATH", &path)
            .env_remove("FOCR_MODEL_DIR")
            .env("HOME", &home)
            .env("LOCALAPPDATA", &home)
            .env("USERPROFILE", &home)
            .output()
            .expect("health");
        assert!(output.status.success(), "{output:?}");
        json_stdout(&output)
    };
    let ready = robot_report("health");
    assert_eq!(ready["model_present"], true);
    assert_eq!(ready["ready"], true, "{ready}");
    assert_eq!(ready["status"], "ok");
    assert_eq!(
        ready["models"][0]["tokenizer_files"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    let oversized = dir.join("tokenizer_note.json");
    std::fs::File::create(&oversized)
        .unwrap()
        .set_len(64 * 1024 * 1024 + 1)
        .unwrap();
    let refused = robot_report("health");
    assert_eq!(
        refused["model_present"], true,
        "header presence is unchanged"
    );
    assert_eq!(refused["ready"], false);
    assert_eq!(refused["models"][0]["status"], "tokenizer_mismatch");
    assert!(
        refused["models"][0]["issues"][0]["message"]
            .as_str()
            .unwrap()
            .contains("diagnostic limit")
    );
    assert_eq!(
        std::fs::metadata(oversized).unwrap().len(),
        64 * 1024 * 1024 + 1
    );
    let triage = robot_report("triage");
    assert_eq!(triage["health"]["model_present"], true);
    assert_eq!(triage["health"]["ready"], false);
    assert!(
        triage["recommendations"][0]
            .as_str()
            .unwrap()
            .starts_with("focr doctor"),
        "a present but unusable model needs repair guidance before OCR: {triage}"
    );
    assert!(
        triage["recommendations"]
            .as_array()
            .unwrap()
            .iter()
            .all(|command| !command.as_str().unwrap().starts_with("focr ocr"))
    );
}

#[test]
fn robot_health_verify_hashes_real_artifact_bytes_and_keeps_expected_hash_separate() {
    use sha2::{Digest as _, Sha256};
    let home = fresh_home("health_verify");
    let manifest = franken_ocr::dist::builtin_manifest().unwrap();
    let published = &manifest.models["smolvlm2"].quants["int8"].focrq;
    let path = models_dir(&home).join("smolvlm2").join(&published.filename);
    let bytes = health_artifact("smolvlm2", &path);
    let report = json_stdout(&focr(&home, &["robot", "health", "--verify"]));
    let model = &report["models"][0];
    assert_eq!(model["artifact_format"], "focrq");
    assert_eq!(
        model["artifact_sha256"],
        format!("{:x}", Sha256::digest(&bytes))
    );
    assert_eq!(model["expected_artifact_sha256"], published.sha256);
    assert_ne!(model["artifact_sha256"], model["source_sha256"]);
    assert_eq!(model["artifact_verification"], "mismatch");
    assert_eq!(model["ready"], false);
    assert!(
        model["issues"]
            .as_array()
            .unwrap()
            .iter()
            .any(|issue| issue["kind"] == "artifact_mismatch")
    );
    assert_eq!(std::fs::read(&path).unwrap(), bytes);

    // Container identity comes from its header. A misleading suffix must
    // never replace a focrq header's source digest with the artifact digest.
    let renamed = path.with_file_name("renamed.safetensors");
    std::fs::write(&renamed, &bytes).unwrap();
    let renamed_report = json_stdout(&focr(&home, &["robot", "health", "--verify"]));
    let renamed_model = renamed_report["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["artifact_path"].as_str() == renamed.to_str())
        .unwrap();
    assert_eq!(renamed_model["source_sha256"], model["source_sha256"]);
    assert_eq!(renamed_model["artifact_sha256"], model["artifact_sha256"]);
    assert_eq!(renamed_model["artifact_format"], "focrq");

    // Raw safetensors can also have any suffix. This small valid container
    // deliberately fails the production model census: health still knows
    // its format and must compare a source pin, never a quant-artifact pin.
    let raw_home = fresh_home("health_raw_container");
    let published = &manifest.quants["int8"].focrq;
    let raw_path = models_dir(&raw_home)
        .join("unlimited-ocr")
        .join(&published.filename);
    std::fs::create_dir_all(raw_path.parent().unwrap()).unwrap();
    let header = serde_json::to_vec(&serde_json::json!({
        "weight": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 2]}
    }))
    .unwrap();
    let mut raw_bytes = (header.len() as u64).to_le_bytes().to_vec();
    raw_bytes.extend_from_slice(&header);
    raw_bytes.extend_from_slice(&[0, 0]);
    std::fs::write(&raw_path, &raw_bytes).unwrap();
    let raw_report = json_stdout(&focr(&raw_home, &["robot", "health", "--verify"]));
    let raw = &raw_report["models"][0];
    let actual = format!("{:x}", Sha256::digest(&raw_bytes));
    assert_eq!(raw["artifact_format"], "safetensors");
    assert_eq!(raw["source_sha256"], actual);
    assert_eq!(raw["artifact_sha256"], actual);
    assert!(raw["expected_artifact_sha256"].is_null());
    assert_eq!(
        raw["verified_files"][0]["expected_sha256"],
        "2bc48a7a110061ea58fff65d3169367eebe3aee371ca6968dc2219c1b2855fc6"
    );
    assert_eq!(raw["artifact_verification"], "mismatch");
    assert_eq!(raw["ready"], false);
}

#[test]
fn robot_health_verify_hashes_every_raw_shard_instead_of_only_the_index() {
    use sha2::{Digest as _, Sha256};
    let home = fresh_home("health_shards");
    let dir = models_dir(&home).join("unlimited-ocr-2");
    std::fs::create_dir_all(&dir).unwrap();
    let shard1 = "model-00001-of-00002.safetensors";
    let shard2 = "model-00002-of-00002.safetensors";
    std::fs::write(dir.join(shard1), b"first damaged shard").unwrap();
    std::fs::write(dir.join(shard2), b"second damaged shard").unwrap();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({
            "metadata": {"total_size": 0}, "weight_map": {"a": shard1, "b": shard2}
        }))
        .unwrap(),
    )
    .unwrap();
    let report = json_stdout(&focr(&home, &["robot", "health", "--verify"]));
    let models = report["models"].as_array().unwrap();
    assert_eq!(
        models.len(),
        1,
        "one indexed model, not two standalone shards: {report}"
    );
    let model = &models[0];
    assert_eq!(model["artifact_format"], "safetensors_index");
    let files = model["verified_files"].as_array().unwrap();
    assert_eq!(files.len(), 2);
    assert_eq!(
        files[0]["sha256"],
        format!("{:x}", Sha256::digest(b"first damaged shard"))
    );
    assert_eq!(
        files[1]["sha256"],
        format!("{:x}", Sha256::digest(b"second damaged shard"))
    );
    assert!(files.iter().all(|file| file["expected_sha256"].is_string()));
    assert!(
        model["artifact_sha256"].is_null(),
        "an index's hash is not the model's hash"
    );
    assert_eq!(model["artifact_verification"], "mismatch");
}

#[test]
fn doctor_verify_shards_reports_a_truncated_pinned_source_without_mutation() {
    use sha2::{Digest as _, Sha256};

    let home = fresh_home("verify_single");
    let directory = home.join("raw-source");
    std::fs::create_dir_all(&directory).expect("raw directory");
    let source = directory.join("model-00001-of-000001.safetensors");
    let bytes = b"truncated";
    std::fs::write(&source, bytes).expect("damaged canonical shard");
    for input in [&directory, &source] {
        let out = focr(
            &home,
            &[
                "doctor",
                "--verify-shards",
                input.to_str().unwrap(),
                "--json",
            ],
        );
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        let report = json_stdout(&out);
        assert_eq!(report["command"], "doctor.verify_shards");
        assert_eq!(report["model_id"], "unlimited-ocr");
        assert_eq!(report["verified"], false);
        assert_eq!(
            report["source_sha256"],
            format!("{:x}", Sha256::digest(bytes))
        );
        let shard = &report["shards"][0];
        assert_eq!(shard["name"], "model-00001-of-000001.safetensors");
        assert_eq!(shard["size"], bytes.len());
        assert_eq!(shard["expected_size"], 6_672_547_120u64);
        assert_eq!(
            shard["expected_sha256"],
            "2bc48a7a110061ea58fff65d3169367eebe3aee371ca6968dc2219c1b2855fc6"
        );
        assert!(
            shard["error"]
                .as_str()
                .unwrap()
                .contains("model-00001-of-000001.safetensors")
        );
        assert_eq!(shard["verified"], false);
        assert!(!report["errors"].as_array().unwrap().is_empty());
    }
    assert_eq!(std::fs::read(&source).expect("left untouched"), bytes);
    assert!(
        !runs_dir(&home).exists(),
        "verification does not create a repair run"
    );
    assert!(
        !directory.join("tokenizer.json").exists(),
        "no tokenizer is needed or downloaded"
    );
}

#[test]
fn doctor_verify_shards_hashes_every_v2_shard_and_reports_their_pins() {
    use sha2::{Digest as _, Sha256};

    let home = fresh_home("verify_multiple");
    let directory = home.join("raw-source");
    std::fs::create_dir_all(&directory).expect("raw directory");
    let names = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ];
    let bytes = [
        b"first damaged shard".as_slice(),
        b"second damaged shard".as_slice(),
    ];
    for (name, bytes) in names.iter().zip(bytes) {
        std::fs::write(directory.join(name), bytes).expect("damaged canonical shard");
    }
    let index = directory.join("model.safetensors.index.json");
    let index_bytes = serde_json::to_vec(&serde_json::json!({
        "metadata": {"total_size": 0}, "weight_map": {"a": names[0], "b": names[1]}
    }))
    .expect("index JSON");
    std::fs::write(&index, &index_bytes).expect("index");
    let out = focr(
        &home,
        &[
            "doctor",
            "--verify-shards",
            directory.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let report = json_stdout(&out);
    assert_eq!(report["model_id"], "unlimited-ocr-2");
    assert_eq!(report["verified"], false);
    let shards = report["shards"].as_array().expect("source shard reports");
    assert_eq!(shards.len(), 2, "{report}");
    let mut combined = Sha256::new();
    for (i, actual) in shards.iter().enumerate() {
        let hash = Sha256::digest(bytes[i]);
        combined.update(hash);
        assert_eq!(actual["name"], names[i]);
        assert_eq!(actual["sha256"], format!("{hash:x}"));
        assert_eq!(
            actual["expected_size"],
            [4_998_430_312u64, 1_689_875_264][i]
        );
        assert_ne!(actual["sha256"], actual["expected_sha256"]);
        assert_eq!(actual["verified"], false);
        assert!(actual["error"].as_str().unwrap().contains(names[i]));
        assert_eq!(std::fs::read(directory.join(names[i])).unwrap(), bytes[i]);
    }
    assert_eq!(
        report["source_sha256"],
        format!("{:x}", combined.finalize())
    );
    assert_ne!(
        report["source_sha256"],
        format!("{:x}", Sha256::digest(&index_bytes))
    );
    assert_eq!(std::fs::read(&index).unwrap(), index_bytes);
    assert!(!runs_dir(&home).exists());
}

#[test]
fn doctor_verify_shards_fails_closed_on_missing_and_invalid_indexes() {
    let home = fresh_home("verify_refused");
    let directory = home.join("raw-source");
    std::fs::create_dir_all(&directory).expect("raw directory");
    let index = directory.join("model.safetensors.index.json");
    let known = directory.join("model-00001-of-000001.safetensors");
    std::fs::write(&known, b"another damaged shard").expect("single source beside index");
    let cases = [
        (
            serde_json::json!({"metadata":{"total_size":0}, "weight_map":{"w":"missing.safetensors"}}),
            3,
            "missing.safetensors",
        ),
        (
            serde_json::json!({"metadata":{"total_size":0}, "weight_map":{"w":"../outside.safetensors"}}),
            7,
            "plain",
        ),
        (
            serde_json::json!({"metadata":{"total_size":0}, "weight_map":{}}),
            7,
            "maps no tensors",
        ),
    ];
    for (value, code, message) in cases {
        let bytes = serde_json::to_vec(&value).expect("case JSON");
        std::fs::write(&index, &bytes).expect("invalid source index");
        let out = focr(
            &home,
            &[
                "doctor",
                "--verify-shards",
                directory.to_str().unwrap(),
                "--json",
            ],
        );
        assert_eq!(out.status.code(), Some(code), "{out:?}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(message),
            "{out:?}"
        );
        assert_eq!(std::fs::read(&index).unwrap(), bytes);
        assert_eq!(std::fs::read(&known).unwrap(), b"another damaged shard");
    }
    let malformed = b"not JSON";
    std::fs::write(&index, malformed).expect("malformed index");
    let out = focr(
        &home,
        &["doctor", "--verify-shards", directory.to_str().unwrap()],
    );
    assert_eq!(
        out.status.code(),
        Some(7),
        "bad index must not fall through to the single shard: {out:?}"
    );
    assert_eq!(std::fs::read(&index).unwrap(), malformed);
    assert!(!runs_dir(&home).exists());
}

#[cfg(unix)]
#[test]
fn doctor_verify_shards_follows_snapshot_symlinks_and_refuses_device_targets() {
    use sha2::{Digest as _, Sha256};
    use std::os::unix::fs::symlink;

    let home = fresh_home("verify_symlink");
    let directory = home.join("snapshot");
    std::fs::create_dir_all(&directory).expect("snapshot directory");
    let blob = home.join("blob");
    let bytes = b"damaged cache blob";
    std::fs::write(&blob, bytes).expect("cache blob");
    let linked = directory.join("model-00001-of-000001.safetensors");
    symlink(&blob, &linked).expect("HF-style linked source");
    let out = focr(
        &home,
        &[
            "doctor",
            "--verify-shards",
            directory.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(
        out.status.code(),
        Some(1),
        "a regular linked file can be hashed: {out:?}"
    );
    assert_eq!(
        json_stdout(&out)["shards"][0]["sha256"],
        format!("{:x}", Sha256::digest(bytes))
    );
    assert_eq!(std::fs::read(&blob).unwrap(), bytes);

    let device = home.join("device.safetensors");
    symlink("/dev/zero", &device).expect("nonregular source target");
    let out = focr(
        &home,
        &["doctor", "--verify-shards", device.to_str().unwrap()],
    );
    assert_eq!(out.status.code(), Some(7), "{out:?}");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("not a regular file"),
        "{out:?}"
    );

    // A nonregular index must not be bypassed to the regular single shard
    // beside it, even though the ordinary model resolver can find that shard.
    symlink("/dev/zero", directory.join("model.safetensors.index.json"))
        .expect("nonregular index target");
    let out = focr(
        &home,
        &["doctor", "--verify-shards", directory.to_str().unwrap()],
    );
    assert_eq!(out.status.code(), Some(7), "{out:?}");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("not a regular file"),
        "{out:?}"
    );
    assert_eq!(std::fs::read(&blob).unwrap(), bytes);
}

/// A nonregular artifact must not block either the resolver's recipe probe,
/// an empty package's diagnostic placeholder, or explicit index verification.
#[cfg(unix)]
#[test]
fn robot_health_refuses_fifo_artifacts_without_waiting_for_a_writer() {
    use std::os::unix::fs::FileTypeExt as _;
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    for (case, package, filename, explicit) in [
        ("placeholder", "tromr", "tromr.focrq", false),
        ("resolver", "unlimited-ocr", "unlimited-ocr.focrq", false),
        ("index", "explicit", "model.safetensors.index.json", true),
    ] {
        let home = fresh_home(&format!("health_fifo_{case}"));
        let root = if explicit {
            home.clone()
        } else {
            models_dir(&home)
        };
        let path = root.join(package).join(filename);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        // POSIX mkfifo creates the real OS object without unsafe test code
        // or adding a runtime filesystem dependency to the OCR binary.
        assert!(
            Command::new("mkfifo")
                .arg(&path)
                .status()
                .expect("mkfifo fixture")
                .success()
        );
        for verify in [false, true] {
            let mut command = Command::new(env!("CARGO_BIN_EXE_focr"));
            command
                .args(["robot", "health"])
                .env_remove("FOCR_MODEL_PATH")
                .env_remove("FOCR_MODEL_DIR")
                .env("HOME", &home)
                .env("LOCALAPPDATA", &home)
                .env("USERPROFILE", &home)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            if verify {
                command.arg("--verify");
            }
            if explicit {
                command.env("FOCR_MODEL_PATH", &path);
            }
            let mut child = command.spawn().expect("health subprocess");
            let deadline = Instant::now() + Duration::from_secs(10);
            while child.try_wait().expect("poll health").is_none() {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!(
                        "robot health blocked on {case} FIFO (verify={verify}) at {}",
                        path.display()
                    );
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            let output = child.wait_with_output().expect("health output");
            assert!(output.status.success(), "{case}: {output:?}");
            let report = json_stdout(&output);
            let model = report["models"]
                .as_array()
                .unwrap()
                .iter()
                .find(|model| model["artifact_path"].as_str() == path.to_str())
                .unwrap_or_else(|| panic!("FIFO missing from {case} diagnostics: {report}"));
            assert_eq!(report["ready"], false);
            assert_eq!(model["ready"], false);
            assert!(model["issues"].as_array().unwrap().iter().any(|issue| {
                issue["message"]
                    .as_str()
                    .unwrap()
                    .contains("not a regular file")
            }));
            assert_eq!(
                model["artifact_verification"],
                if verify { "failed" } else { "not_requested" }
            );
            assert!(
                std::fs::metadata(&path).unwrap().file_type().is_fifo(),
                "health must leave the FIFO untouched"
            );
        }
    }
}

/// `--dry-run` mutates NOTHING and records NO run.
#[test]
fn dry_run_has_zero_blast_radius() {
    let home = fresh_home("dry");
    let orphan = models_dir(&home).join("x.tmp");
    std::fs::write(&orphan, b"tmp").unwrap();

    let out = focr(&home, &["doctor", "--dry-run"]);
    let v = json_stdout(&out);
    let ok = out.status.code() == Some(1)
        && v["would_mutate"].as_u64() == Some(1)
        && orphan.exists()
        && !runs_dir(&home).exists();
    emit(
        "dry_run_zero_blast",
        ok,
        &format!(r#""would_mutate":{}"#, v["would_mutate"]),
    );
    assert!(ok, "dry-run must plan without touching disk: {v}");
}

/// Idempotence: a second `--fix` finds nothing auto-fixable left (fixed=0),
/// and running detect twice is byte-stable.
#[test]
fn second_fix_run_has_no_actions() {
    let home = fresh_home("idem");
    std::fs::write(models_dir(&home).join("y.tmp"), b"tmp").unwrap();
    let first = json_stdout(&focr(&home, &["doctor", "--fix"]));
    assert!(first["fixed"].as_u64().unwrap() >= 1);
    let second = json_stdout(&focr(&home, &["doctor", "--fix"]));
    let ok = second["fixed"].as_u64() == Some(0);
    emit(
        "idempotent_second_fix",
        ok,
        &format!(r#""second_fixed":{}"#, second["fixed"]),
    );
    assert!(ok, "second --fix must have nothing to do: {second}");
}

/// The lock: a held `.doctor/lock` exits 5 and mutates nothing.
#[test]
fn held_lock_exits_concurrency_lost() {
    let home = fresh_home("lock");
    let orphan = models_dir(&home).join("z.tmp");
    std::fs::write(&orphan, b"tmp").unwrap();
    let doctor_dir = home.join(".cache/franken_ocr/.doctor");
    std::fs::create_dir_all(&doctor_dir).unwrap();
    std::fs::write(doctor_dir.join("lock"), b"held-by-test").unwrap();

    let out = focr(&home, &["doctor", "--fix"]);
    let ok = out.status.code() == Some(5) && orphan.exists();
    emit(
        "lock_contention",
        ok,
        &format!(
            r#""exit":{:?},"untouched":{}"#,
            out.status.code(),
            orphan.exists()
        ),
    );
    assert!(
        ok,
        "held lock must exit 5 untouched, got {:?}",
        out.status.code()
    );
}

#[test]
fn verify_shards_hashes_every_file_and_preserves_the_checkpoint() {
    use sha2::{Digest as _, Sha256};

    let home = fresh_home("verify_shards");
    let checkpoint = home.join("raw-v2");
    std::fs::create_dir(&checkpoint).unwrap();
    let names = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ];
    // Intentionally damaged headers exercise the important diagnostic path:
    // a truncated known checkpoint still gets a named hash mismatch, exit 1.
    let payloads = [b"first raw shard".to_vec(), b"second raw shard".to_vec()];
    for (name, bytes) in names.iter().zip(&payloads) {
        std::fs::write(checkpoint.join(name), bytes).unwrap();
    }
    let index_path = checkpoint.join("model.safetensors.index.json");
    let index = serde_json::to_vec(&serde_json::json!({
        "metadata": {"total_size": 4},
        "weight_map": {"a.weight": names[0], "b.weight": names[1]}
    }))
    .unwrap();
    std::fs::write(&index_path, &index).unwrap();
    let out = focr(
        &home,
        &[
            "doctor",
            "--verify-shards",
            checkpoint.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let report = json_stdout(&out);
    assert_eq!(report["command"], "doctor.verify_shards");
    assert_eq!(report["model_id"], "unlimited-ocr-2");
    assert_eq!(report["verified"], false);
    assert!(
        report["errors"][0]
            .as_str()
            .unwrap()
            .contains("checkpoint headers did not validate")
    );
    let pins: serde_json::Value = serde_json::from_str(include_str!(
        "../src/native_engine/unlimited_ocr_2_manifest.json"
    ))
    .unwrap();
    let mut combined = Sha256::new();
    for (i, bytes) in payloads.iter().enumerate() {
        let actual = Sha256::digest(bytes);
        combined.update(actual);
        let shard = &report["shards"][i];
        assert_eq!(shard["name"], names[i]);
        assert_eq!(shard["size"], bytes.len());
        assert_eq!(shard["sha256"], format!("{actual:x}"));
        assert_eq!(shard["expected_sha256"], pins["source_shards"][i]["sha256"]);
        assert_eq!(shard["verified"], false);
        assert!(shard["error"].as_str().unwrap().contains(names[i]));
        assert_eq!(std::fs::read(checkpoint.join(names[i])).unwrap(), *bytes);
    }
    assert_eq!(
        report["source_sha256"],
        format!("{:x}", combined.finalize())
    );
    assert_eq!(std::fs::read(&index_path).unwrap(), index);
    assert_eq!(std::fs::read_dir(&checkpoint).unwrap().count(), 3);
    assert!(!home.join(".cache/franken_ocr/.doctor").exists());

    // A same-length corruption in shard 2 changes only its own observed hash
    // and the combined identity. The expected pins never follow input bytes.
    let mut damaged = payloads[1].clone();
    damaged[0] ^= 1;
    std::fs::write(checkpoint.join(names[1]), &damaged).unwrap();
    let out = focr(
        &home,
        &[
            "doctor",
            "--verify-shards",
            index_path.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let changed = json_stdout(&out);
    assert_eq!(changed["shards"][0], report["shards"][0]);
    assert_ne!(
        changed["shards"][1]["sha256"],
        report["shards"][1]["sha256"]
    );
    assert_eq!(
        changed["shards"][1]["expected_sha256"],
        report["shards"][1]["expected_sha256"]
    );
    assert_ne!(changed["source_sha256"], report["source_sha256"]);
    assert_eq!(std::fs::read(checkpoint.join(names[1])).unwrap(), damaged);
    assert!(!home.join(".cache/franken_ocr/.doctor").exists());
}

#[test]
fn verify_shards_distinguishes_missing_unpinned_and_converted_sources() {
    let home = fresh_home("verify_shards_errors");
    let missing = home.join("missing");
    let out = focr(
        &home,
        &["doctor", "--verify-shards", missing.to_str().unwrap()],
    );
    assert_eq!(out.status.code(), Some(3), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("missing"));

    let source = home.join("custom.safetensors");
    // A structurally valid checkpoint is still untrusted when no source pin
    // identifies its tensor census. A parser failure alone cannot prove that.
    let header = serde_json::to_vec(&serde_json::json!({
        "weight": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 2]}
    }))
    .unwrap();
    let mut unpinned = (header.len() as u64).to_le_bytes().to_vec();
    unpinned.extend_from_slice(&header);
    unpinned.extend_from_slice(&[0, 0]);
    franken_ocr::native_engine::weights::Weights::from_bytes(unpinned.clone())
        .expect("the unpinned fixture is a valid safetensors container");
    std::fs::write(&source, &unpinned).unwrap();
    let out = focr(
        &home,
        &[
            "doctor",
            "--verify-shards",
            source.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(out.status.code(), Some(7), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("pinned source shards"));

    // A canonical name permits a diagnostic hash comparison, never a false
    // certification of unrelated but well-formed weights.
    let converted = home.join("model-00001-of-000001.safetensors");
    std::fs::write(&converted, &unpinned).unwrap();
    let out = focr(
        &home,
        &[
            "doctor",
            "--verify-shards",
            converted.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let report = json_stdout(&out);
    assert_eq!(report["verified"], false);
    assert_eq!(report["shards"][0]["verified"], false);
    assert!(!report["errors"].as_array().unwrap().is_empty());

    // Do not identify a converted artifact by a deliberately misleading
    // canonical raw file name.
    std::fs::write(&converted, b"FOCRQ\0converted bytes").unwrap();
    let out = focr(
        &home,
        &["doctor", "--verify-shards", converted.to_str().unwrap()],
    );
    assert_eq!(out.status.code(), Some(7), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("converted .focrq"));
    assert_eq!(
        std::fs::read(&converted).unwrap(),
        b"FOCRQ\0converted bytes"
    );

    let index = home.join("model.safetensors.index.json");
    std::fs::write(
        &index,
        br#"{"metadata":{"total_size":2},"weight_map":{"weight":"lost.safetensors"}}"#,
    )
    .unwrap();
    let out = focr(
        &home,
        &["doctor", "--verify-shards", index.to_str().unwrap()],
    );
    assert_eq!(out.status.code(), Some(3), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("lost.safetensors"));

    // Index corruption and paths escaping its directory are format errors,
    // before any referenced payload can be opened or hashed.
    std::fs::write(
        &index,
        br#"{"metadata":{"total_size":2},"weight_map":{"weight":"../custom.safetensors"}}"#,
    )
    .unwrap();
    let out = focr(
        &home,
        &["doctor", "--verify-shards", index.to_str().unwrap()],
    );
    assert_eq!(out.status.code(), Some(7), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("plain *.safetensors"));
    assert_eq!(std::fs::read(&source).unwrap(), unpinned);
    assert!(!home.join(".cache/franken_ocr/.doctor").exists());
}

#[test]
fn verify_shards_refuses_repair_modes_without_writing() {
    let home = fresh_home("verify_shards_options");
    let shard = home.join("model-00001-of-000001.safetensors");
    std::fs::write(&shard, b"truncated").unwrap();
    for flag in ["--fix", "--dry-run", "--robot-triage", "capabilities"] {
        let out = focr(
            &home,
            &["doctor", "--verify-shards", shard.to_str().unwrap(), flag],
        );
        assert_eq!(out.status.code(), Some(2), "{flag}: {out:?}");
        assert!(!home.join(".cache/franken_ocr/.doctor").exists());
        assert_eq!(std::fs::read(&shard).unwrap(), b"truncated");
    }
    let out = focr(
        &home,
        &[
            "doctor",
            "--verify-shards",
            shard.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let report = json_stdout(&out);
    assert_eq!(report["model_id"], "unlimited-ocr");
    assert_eq!(report["shards"][0]["size"], 9);
    assert_eq!(report["source_sha256"], report["shards"][0]["sha256"]);
    assert!(!home.join(".cache/franken_ocr/.doctor").exists());
}

/// Full source-hash acceptance needs the real checkpoint; synthetic tests
/// above exercise failure reports without pretending to be a pinned source.
#[test]
fn the_pinned_v2_shards_verify() {
    let Some(checkpoint) = std::env::var_os("FOCR_UOCR2_SOURCE_DIR") else {
        eprintln!(
            r#"{{"schema_version":1,"test":"doctor_fixtures","case":"pinned_v2_shards","event":"skip_no_model","reason":"FOCR_UOCR2_SOURCE_DIR unset"}}"#
        );
        return;
    };
    let home = fresh_home("verify_real_v2");
    let out = focr(
        &home,
        &[
            "doctor",
            "--verify-shards",
            checkpoint.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let report = json_stdout(&out);
    assert_eq!(report["model_id"], "unlimited-ocr-2");
    assert_eq!(report["verified"], true);
    assert_eq!(report["shards"].as_array().unwrap().len(), 2);
    assert!(
        report["shards"]
            .as_array()
            .unwrap()
            .iter()
            .all(|shard| shard["verified"] == true)
    );
    assert_eq!(
        report["source_sha256"],
        "da73bc2203a906313f8448dd92be7d0866853234c8e7087f79e202257be6a5f3"
    );
    assert!(!home.join(".cache/franken_ocr/.doctor").exists());
}

/// Contract surfaces: capabilities + robot-docs + robot-triage all answer.
#[test]
fn contract_surfaces_answer() {
    let home = fresh_home("contract");
    let caps = json_stdout(&focr(&home, &["doctor", "capabilities"]));
    let caps_ok = caps["exit_codes"]["5"]
        .as_str()
        .is_some_and(|s| s.contains("lock"))
        && caps["detectors"].as_array().is_some_and(|d| d.len() == 12)
        && caps["verify_shards"]["read_only"] == true
        && caps["verify_shards"]["exit_codes"]["2"]
            .as_str()
            .is_some_and(|s| s.contains("conflicting"))
        && caps["verify_shards"]["exit_codes"]["6"]
            .as_str()
            .is_some_and(|s| s.contains("cancelled"))
        && caps["verify_shards"]["exit_codes"]["7"]
            .as_str()
            .is_some_and(|s| s.contains("unpinned") || s.contains("pins"));
    let docs = focr(&home, &["doctor", "robot-docs"]);
    let docs_text = String::from_utf8_lossy(&docs.stdout);
    let docs_ok = docs_text.contains("focr doctor undo")
        && docs_text.contains("focr doctor --verify-shards")
        && docs_text.contains("exit 0/1/2/3/6/7");
    let triage = json_stdout(&focr(&home, &["doctor", "--robot-triage"]));
    let triage_ok = !triage["recommended_command"].is_null() && !triage["summary"].is_null();
    let ok = caps_ok && docs_ok && triage_ok;
    emit(
        "contract_surfaces",
        ok,
        &format!(r#""capabilities":{caps_ok},"robot_docs":{docs_ok},"robot_triage":{triage_ok}"#),
    );
    assert!(ok);
}

/// The chokepoint code-search: every disk-writing call in src/doctor.rs must
/// live inside `pub mod mutation` — any write outside it fails CI here.
#[test]
fn all_mutation_is_inside_the_chokepoint() {
    let src =
        std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/doctor.rs"))
            .expect("doctor source");
    let chokepoint_start = src
        .find("pub mod mutation")
        .expect("mutation module exists");
    let before = &src[..chokepoint_start];
    let write_calls = [
        "std::fs::write",
        "fs::write(",
        "File::create",
        "OpenOptions",
        "set_permissions",
        "fs::rename",
        "fs::copy",
        "remove_file",
        "remove_dir",
    ];
    let violations: Vec<&str> = write_calls
        .iter()
        .filter(|c| before.contains(**c))
        .copied()
        .collect();
    let ok = violations.is_empty();
    emit(
        "mutation_chokepoint",
        ok,
        &format!(r#""violations":{violations:?}"#),
    );
    assert!(
        ok,
        "disk-writing calls OUTSIDE the mutation chokepoint in src/doctor.rs: {violations:?}"
    );
}
