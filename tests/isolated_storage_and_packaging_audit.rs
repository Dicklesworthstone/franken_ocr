//! `isolated_storage_and_packaging_audit` — acceptance checks for isolated
//! dependency resolution (no sibling checkouts), explicit storage / network-fetch
//! feature boundaries, unified `asupersync` runtime identity, and real
//! FrankenSQLite import, query, reopen, cancellation, and migration outcomes.
//!
//! Process isolation: this binary exercises the process-global cooperative
//! cancellation flag (`request_shutdown` / `reset_shutdown`) in exactly one
//! test (`storage_import_query_reopen_cancel_and_migration_outcomes`) so it can
//! never race sibling test functions in other binaries.

#![cfg(feature = "storage")]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use franken_ocr::storage::{
    RunRecord, RunStore, SCHEMA_VERSION, export_jsonl, import_jsonl, now_millis,
};
use franken_ocr::{FocrError, request_shutdown, reset_shutdown};

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn on_big_stack(body: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .name("focr-audit-store".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(body)
        .expect("spawn big-stack test thread")
        .join()
        .unwrap_or_else(|e| std::panic::resume_unwind(e));
}

fn scratch_dir(name: &str) -> PathBuf {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let nonce = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "focr-iso-audit-{name}-{}-{}-{nonce}",
        std::process::id(),
        now_millis()
    ));
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn sample_record(id: &str, started_at: i64, exit_code: i64, status: &str) -> RunRecord {
    RunRecord {
        run_id: id.to_owned(),
        started_at,
        finished_at: Some(started_at + 250),
        input_path: format!("/corpus/{id}.png"),
        mode: "ocr".to_owned(),
        quant: "int8".to_owned(),
        model_version_tag: "unlimited-ocr@sha256:2bc48a7a1100".to_owned(),
        exit_code,
        status: status.to_owned(),
    }
}

fn cargo_tree_lines(extra_args: &[&str]) -> Vec<String> {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let out = Command::new(cargo)
        .arg("tree")
        .arg("--manifest-path")
        .arg(manifest_dir().join("Cargo.toml"))
        .args([
            "--locked",
            "--offline",
            "--edges",
            "normal",
            "--prefix",
            "none",
        ])
        .args(extra_args)
        .output()
        .expect("spawn cargo tree");
    assert!(
        out.status.success(),
        "cargo tree {extra_args:?} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_owned)
        .collect()
}

fn crate_names(lines: &[String]) -> BTreeSet<String> {
    lines
        .iter()
        .filter_map(|line| line.split_whitespace().next().map(str::to_owned))
        .collect()
}

fn distinct_identities(lines: &[String], crate_name: &str) -> BTreeSet<String> {
    lines
        .iter()
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            let name = parts.next()?;
            if name != crate_name {
                return None;
            }
            let ver = parts.next().unwrap_or_default();
            let source = parts
                .next()
                .filter(|tok| tok.starts_with('(') && *tok != "(*)")
                .unwrap_or("(crates.io)");
            Some(format!("{name} {ver} {source}"))
        })
        .collect()
}

fn external_path_entries(lines: &[String], root: &Path) -> Vec<String> {
    let canonical_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    lines
        .iter()
        .filter_map(|line| {
            let start = line.find("(/")?;
            let end = line[start + 1..].find(')')? + start + 1;
            let raw_path = Path::new(&line[start + 1..end]);
            let resolved =
                std::fs::canonicalize(raw_path).unwrap_or_else(|_| raw_path.to_path_buf());
            if resolved.starts_with(&canonical_root) {
                None
            } else {
                Some(line.clone())
            }
        })
        .collect()
}

#[test]
fn manifests_have_no_sibling_path_dependencies_or_patches() {
    let root_manifest =
        std::fs::read_to_string(manifest_dir().join("Cargo.toml")).expect("read root Cargo.toml");
    for forbidden in [
        "../asupersync",
        "../frankensqlite",
        "../frankentorch",
        "[patch.crates-io]",
    ] {
        assert!(
            !root_manifest.contains(forbidden),
            "root Cargo.toml must not depend on sibling layout ({forbidden})"
        );
    }

    let fuzz_manifest_path = manifest_dir().join("fuzz/Cargo.toml");
    if fuzz_manifest_path.is_file() {
        let fuzz_manifest =
            std::fs::read_to_string(&fuzz_manifest_path).expect("read fuzz/Cargo.toml");
        for forbidden in ["../../asupersync", "../asupersync", "[patch.crates-io]"] {
            assert!(
                !fuzz_manifest.contains(forbidden),
                "fuzz/Cargo.toml must not depend on sibling layout ({forbidden})"
            );
        }
    }
}

#[test]
fn feature_graph_keeps_runtime_unified_and_network_crypto_explicit() {
    let root = manifest_dir();

    // 1. Storage-only build: unified asupersync + fsqlite, zero external paths,
    //    and NO network-fetch / native-crypto crates (rustls, ring, webpki-roots).
    let storage_tree = cargo_tree_lines(&["--no-default-features", "--features", "storage"]);
    assert!(
        external_path_entries(&storage_tree, &root).is_empty(),
        "storage tree must have zero external path sources: {:?}",
        external_path_entries(&storage_tree, &root)
    );
    let storage_asupersync = distinct_identities(&storage_tree, "asupersync");
    assert_eq!(
        storage_asupersync.len(),
        1,
        "storage must resolve exactly one asupersync identity: {storage_asupersync:?}"
    );
    let storage_fsqlite = distinct_identities(&storage_tree, "fsqlite");
    assert_eq!(
        storage_fsqlite.len(),
        1,
        "storage must resolve exactly one fsqlite identity: {storage_fsqlite:?}"
    );
    let storage_crates = crate_names(&storage_tree);
    for forbidden in ["clap", "ctrlc", "ring", "rustls", "webpki-roots"] {
        assert!(
            !storage_crates.contains(forbidden),
            "storage-only feature must not pull {forbidden}"
        );
    }

    // 2. Combined library + storage build: still zero external paths, single
    //    asupersync identity, zero network-fetch / native-crypto crates.
    let lib_storage_tree =
        cargo_tree_lines(&["--no-default-features", "--features", "library,storage"]);
    assert!(
        external_path_entries(&lib_storage_tree, &root).is_empty(),
        "library,storage tree must have zero external path sources"
    );
    assert_eq!(
        distinct_identities(&lib_storage_tree, "asupersync"),
        storage_asupersync,
        "library,storage must keep the same single asupersync identity"
    );
    let lib_storage_crates = crate_names(&lib_storage_tree);
    for required in [
        "frankentorch-core",
        "frankentorch-kernel-cpu",
        "fsqlite",
        "lopdf",
        "memmap2",
    ] {
        assert!(
            lib_storage_crates.contains(required),
            "library,storage missing required crate {required}"
        );
    }
    for forbidden in ["clap", "ring", "rustls", "webpki-roots"] {
        assert!(
            !lib_storage_crates.contains(forbidden),
            "library,storage must not pull {forbidden}"
        );
    }

    // 3. Full native build (CLI + daemon + storage + explicit network-fetch):
    //    zero external paths, single unified asupersync identity shared with
    //    fsqlite, and explicit network-fetch / native-crypto crates present.
    let native_tree = cargo_tree_lines(&["--no-default-features", "--features", "native"]);
    assert!(
        external_path_entries(&native_tree, &root).is_empty(),
        "native tree must have zero external path sources: {:?}",
        external_path_entries(&native_tree, &root)
    );
    let native_asupersync = distinct_identities(&native_tree, "asupersync");
    assert_eq!(
        native_asupersync, storage_asupersync,
        "native and storage must share one exact asupersync runtime identity"
    );
    let native_crates = crate_names(&native_tree);
    for required in [
        "asupersync",
        "fsqlite",
        "fsqlite-types",
        "ring",
        "rustls",
        "webpki-roots",
    ] {
        assert!(
            native_crates.contains(required),
            "native feature missing explicit dependency {required}"
        );
    }
}

/// Real FrankenSQLite storage lifecycle: import, query, reopen, atomic rollback
/// on malformed input, cooperative cancellation preserving prior records, and
/// actionable migration outcomes for incompatible schema versions.
#[test]
fn storage_import_query_reopen_cancel_and_migration_outcomes() {
    on_big_stack(|| {
        reset_shutdown();
        let dir = scratch_dir("lifecycle");
        let db_path = dir.join("runs.db");

        // 1. Seed a real FrankenSQLite v1 store and reopen to verify persistence.
        let r1 = sample_record("run-0001", 1_700_000_001_000, 0, "ok");
        let r2 = sample_record("run-0002", 1_700_000_002_000, 4, "error");
        let r3 = sample_record("run-0003", 1_700_000_003_000, 0, "ok");
        {
            let store = RunStore::open(&db_path).expect("open fresh store");
            assert_eq!(store.schema_version().expect("schema v1"), SCHEMA_VERSION);
            store.insert_run(&r1).expect("insert r1");
            store.insert_run(&r2).expect("insert r2");
        }
        let store = RunStore::open(&db_path).expect("reopen existing v1 store");
        assert_eq!(
            store.query(Some(&r1.run_id), 10).expect("query by id"),
            vec![r1.clone()]
        );
        assert_eq!(
            store.query(None, 1).expect("query latest"),
            vec![r2.clone()]
        );

        // 2. Canonical export + import into a fresh store + reopen parity.
        let audit = dir.join("export.jsonl");
        assert_eq!(export_jsonl(&store, &audit).expect("export 2"), 2);
        let original_export_bytes = std::fs::read_to_string(&audit).expect("read audit");

        let db2_path = dir.join("replayed.db");
        {
            let store2 = RunStore::open(&db2_path).expect("open replay target");
            assert_eq!(import_jsonl(&store2, &audit).expect("import 2"), 2);
        }
        let store2 = RunStore::open(&db2_path).expect("reopen replay target");
        assert_eq!(
            store2.all_runs_canonical().expect("reopened canonical"),
            vec![r1.clone(), r2.clone()]
        );

        // 3. Atomic rollback on malformed line 2: valid line 1 must NOT be
        //    partially committed, and previously supported records stay intact.
        let partial_bad = dir.join("partial_bad.jsonl");
        std::fs::write(
            &partial_bad,
            format!(
                "{{\"schema_version\":1,\"run_id\":\"{}\",\"started_at\":{},\"finished_at\":{},\"input_path\":\"{}\",\"mode\":\"{}\",\"quant\":\"{}\",\"model_version_tag\":\"{}\",\"exit_code\":{},\"status\":\"{}\"}}\n{{\"run_id\":999}}\n",
                r3.run_id,
                r3.started_at,
                r3.finished_at.unwrap(),
                r3.input_path,
                r3.mode,
                r3.quant,
                r3.model_version_tag,
                r3.exit_code,
                r3.status,
            ),
        )
        .expect("write partial_bad.jsonl");
        let bad_err = import_jsonl(&store2, &partial_bad).expect_err("must reject line 2");
        assert!(
            matches!(bad_err, FocrError::FormatMismatch(_)),
            "{bad_err:?}"
        );
        assert!(bad_err.to_string().contains(":2:"), "{bad_err}");
        assert!(
            !partial_bad.with_extension("jsonl.lock").exists(),
            "lock released after rollback"
        );
        drop(store2);
        let store2 = RunStore::open(&db2_path).expect("reopen after malformed import");
        assert_eq!(
            store2.all_runs_canonical().expect("prior rows preserved"),
            vec![r1.clone(), r2.clone()]
        );

        // 4. Cooperative cancellation across query, export, and import leaves
        //    prior records intact, target files untouched, and zero lock/tmp residue.
        let good_add = dir.join("good_add.jsonl");
        std::fs::write(
            &good_add,
            format!(
                "{{\"schema_version\":1,\"run_id\":\"{}\",\"started_at\":{},\"finished_at\":{},\"input_path\":\"{}\",\"mode\":\"{}\",\"quant\":\"{}\",\"model_version_tag\":\"{}\",\"exit_code\":{},\"status\":\"{}\"}}\n",
                r3.run_id,
                r3.started_at,
                r3.finished_at.unwrap(),
                r3.input_path,
                r3.mode,
                r3.quant,
                r3.model_version_tag,
                r3.exit_code,
                r3.status,
            ),
        )
        .expect("write good_add.jsonl");

        request_shutdown();
        assert!(matches!(store2.query(None, 10), Err(FocrError::Cancelled)));
        assert!(matches!(
            store2.all_runs_canonical(),
            Err(FocrError::Cancelled)
        ));
        assert!(matches!(
            export_jsonl(&store2, &audit),
            Err(FocrError::Cancelled)
        ));
        assert!(matches!(
            import_jsonl(&store2, &good_add),
            Err(FocrError::Cancelled)
        ));
        assert!(
            !audit.with_extension("jsonl.tmp").exists(),
            "cancelled export leaves no temp file"
        );
        assert!(
            !audit.with_extension("jsonl.lock").exists(),
            "cancelled export releases lock"
        );
        assert!(
            !good_add.with_extension("jsonl.lock").exists(),
            "cancelled import releases lock"
        );
        assert_eq!(
            std::fs::read_to_string(&audit).expect("audit intact"),
            original_export_bytes,
            "cancelled export must preserve prior file bytes"
        );

        // Reset cancellation, reopen, verify prior rows survived, and complete import.
        reset_shutdown();
        drop(store2);
        let store2 = RunStore::open(&db2_path).expect("reopen after cancel");
        assert_eq!(
            store2
                .all_runs_canonical()
                .expect("rows intact post-cancel"),
            vec![r1.clone(), r2.clone()]
        );
        assert_eq!(
            import_jsonl(&store2, &good_add).expect("import succeeds after reset"),
            1
        );
        assert_eq!(
            store2.all_runs_canonical().expect("all 3 present"),
            vec![r1, r2, r3]
        );
        drop(store2);

        // 5. Actionable migration outcomes for both unsupported older (v0) and
        //    newer (v2) stores without silently mutating or opening incompatible state.
        let older_db = dir.join("older_v0.db");
        {
            let tmp = RunStore::open(&older_db).expect("seed older_v0.db");
            drop(tmp);
            let rt = asupersync::runtime::RuntimeBuilder::current_thread()
                .build()
                .expect("rt");
            let conn = rt
                .block_on(fsqlite::Connection::open(older_db.display().to_string()))
                .expect("raw open");
            rt.block_on(conn.execute("UPDATE _meta SET schema_version = 0"))
                .expect("set v0");
        }
        let older_err =
            RunStore::open(&older_db).expect_err("v0 must fail with migration guidance");
        assert!(
            matches!(older_err, FocrError::FormatMismatch(_)),
            "expected FormatMismatch for v0, got {older_err:?}"
        );
        assert_eq!(older_err.exit_code(), 7);
        assert!(
            older_err.to_string().contains("export-jsonl")
                && older_err.to_string().contains("schema_version 0"),
            "older migration error must be actionable: {older_err}"
        );

        let newer_db = dir.join("newer_v2.db");
        {
            let tmp = RunStore::open(&newer_db).expect("seed newer_v2.db");
            drop(tmp);
            let rt = asupersync::runtime::RuntimeBuilder::current_thread()
                .build()
                .expect("rt");
            let conn = rt
                .block_on(fsqlite::Connection::open(newer_db.display().to_string()))
                .expect("raw open");
            rt.block_on(conn.execute(&format!(
                "UPDATE _meta SET schema_version = {}",
                SCHEMA_VERSION + 1
            )))
            .expect("set v2");
        }
        let newer_err = RunStore::open(&newer_db).expect_err("v2 must fail with upgrade guidance");
        assert!(
            matches!(newer_err, FocrError::FormatMismatch(_)),
            "expected FormatMismatch for v2, got {newer_err:?}"
        );
        assert_eq!(newer_err.exit_code(), 7);
        assert!(
            newer_err.to_string().contains("upgrade focr"),
            "newer migration error must be actionable: {newer_err}"
        );
    });
}
