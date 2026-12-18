//! bd-223.4: the `RunStore` — durable local run state + telemetry on
//! **fsqlite** (frankensqlite; NEVER `rusqlite` — AGENTS.md/G3), backing
//! `focr runs` and `focr sync export-jsonl|import-jsonl`.
//!
//! * `_meta` is a versioned single-row table (`schema_version`, `created_at`,
//!   `franken_ocr_version`, `model_version_tag`). Opening an older store runs
//!   FORWARD migrations to [`SCHEMA_VERSION`]; a store whose version exceeds
//!   the binary's is REFUSED with [`FocrError::FormatMismatch`] (exit 7) —
//!   forward-only, no downgrade, no compatibility shims.
//! * `runs` records one row per recognition run (uuid, timestamps, input,
//!   mode, quant, model tag, exit code, status). Recording is BEST-EFFORT
//!   telemetry: a store failure never fails the user's run (the CLI logs and
//!   continues).
//! * JSONL sync (this module — the audit story): `export_jsonl` writes the
//!   canonically-ordered run set atomically (temp file in the same dir →
//!   fsync → rename) under an exclusive `.lock` sentinel; `import_jsonl`
//!   replays records idempotently (`INSERT OR REPLACE` by `run_id`).
//!
//! Doctrine note: no rayon runs under any store lock — the store is plain
//! sequential I/O on the CLI thread.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use asupersync::runtime::{Runtime, RuntimeBuilder};
use fsqlite::{Connection, FrankenError, SqliteValue};

use crate::error::{FocrError, FocrResult};

/// The store schema version THIS binary writes (and migrates up to).
pub const SCHEMA_VERSION: i64 = 1;

/// Env override for the store path (default `~/.cache/franken_ocr/runs.db`).
pub const RUN_STORE_ENV: &str = "FOCR_RUN_STORE";

/// How long a first open waits out other first opens of the same store.
const FIRST_OPEN_WAIT: Duration = Duration::from_secs(10);

/// The pause between attempts at creating a store another process is creating.
const FIRST_OPEN_BACKOFF: Duration = Duration::from_millis(5);

/// One recorded run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunRecord {
    /// UUID v4, the primary key.
    pub run_id: String,
    /// Unix milliseconds.
    pub started_at: i64,
    /// Unix milliseconds; `None` while in flight (never, for Phase-recorded
    /// completions).
    pub finished_at: Option<i64>,
    /// The input path as given.
    pub input_path: String,
    /// The command mode (`ocr`, `convert`, …).
    pub mode: String,
    /// The precision actually run (`int8`, `f32`, `unknown`).
    pub quant: String,
    /// The model provenance tag: `<model_id>@<source_sha256>` for the model
    /// that ran, the bare `model_id` when its artifact records no digest (a
    /// raw checkpoint), `unknown` when no model loaded.
    pub model_version_tag: String,
    /// The process exit code the run mapped to.
    pub exit_code: i64,
    /// `ok` | `error` | `cancelled`.
    pub status: String,
}

/// The open store.
///
/// fsqlite exposes an async-compatible `Connection` surface over the shared
/// `asupersync` runtime; the store keeps its public SYNC facade (plain
/// sequential CLI I/O per the doctrine note above) by owning a tiny dedicated
/// current-thread `asupersync` runtime and driving every fsqlite future to
/// completion via `block_on`. The runtime is NEVER exposed: no store method
/// may be called from async context (the engine's runtime is separate).
pub struct RunStore {
    runtime: Runtime,
    conn: Connection,
    path: PathBuf,
}

impl std::fmt::Debug for RunStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunStore")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

fn text(v: &SqliteValue) -> String {
    match v {
        SqliteValue::Text(s) => s.as_str().to_owned(),
        other => format!("{other:?}"),
    }
}

fn int(v: &SqliteValue) -> i64 {
    match v {
        SqliteValue::Integer(i) => *i,
        _ => 0,
    }
}

impl RunStore {
    /// Resolve the default store path: [`RUN_STORE_ENV`] else
    /// `~/.cache/franken_ocr/runs.db` (directories created).
    ///
    /// # Errors
    /// No resolvable home directory, or directory creation failure.
    pub fn default_path() -> FocrResult<PathBuf> {
        if let Some(p) = std::env::var_os(RUN_STORE_ENV) {
            return Ok(PathBuf::from(p));
        }
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .ok_or_else(|| FocrError::Other(anyhow::anyhow!("no HOME for the run store")))?;
        let dir = home.join(".cache").join("franken_ocr");
        std::fs::create_dir_all(&dir)
            .map_err(|e| FocrError::Other(anyhow::anyhow!("create {}: {e}", dir.display())))?;
        Ok(dir.join("runs.db"))
    }

    /// Open (creating/migrating as needed) the store at `path`.
    ///
    /// # Errors
    /// [`FocrError::FormatMismatch`] when the on-disk `schema_version`
    /// EXCEEDS this binary's (forward-only); any fsqlite failure as
    /// [`FocrError::Other`].
    pub fn open(path: &Path) -> FocrResult<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                FocrError::Other(anyhow::anyhow!("create {}: {e}", parent.display()))
            })?;
        }
        // current_thread: block_on drives fsqlite futures on the CALLER's
        // stack (plain sequential CLI I/O). A worker-pool runtime here both
        // wastes threads and overflows the small worker stacks on fsqlite's
        // deep VDBE recursion.
        let runtime = RuntimeBuilder::current_thread().build().map_err(|e| {
            FocrError::Other(anyhow::anyhow!("asupersync runtime build (run store): {e}"))
        })?;
        let conn = runtime
            .block_on(Connection::open(path.display().to_string()))
            .map_err(|e| FocrError::Other(anyhow::anyhow!("fsqlite open: {e}")))?;
        let store = Self {
            runtime,
            conn,
            path: path.to_path_buf(),
        };
        store.init_or_migrate()?;
        Ok(store)
    }

    /// The store's on-disk path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Drive one fsqlite future to completion on the store's own runtime,
    /// on the CALLING thread (fsqlite futures are not `Send`).
    ///
    /// Stack note: fsqlite 0.2's VDBE recursion needs more than the 2 MiB
    /// default of secondary threads. The CLI calls the store from the main
    /// thread (8 MiB default); any other caller must provide a generously
    /// sized stack (see `tests::on_big_stack`).
    fn drive<F: std::future::Future>(&self, fut: F) -> F::Output {
        self.runtime.block_on(fut)
    }

    fn has_meta(&self) -> FocrResult<bool> {
        let rows = self
            .drive(
                self.conn
                    .query("SELECT name FROM sqlite_master WHERE type='table' AND name='_meta'"),
            )
            .map_err(|e| FocrError::Other(anyhow::anyhow!("fsqlite query: {e}")))?;
        Ok(!rows.is_empty())
    }

    /// Create the tables and the `_meta` row unless another process just did.
    /// The caller holds the write transaction.
    fn create_tables(&self) -> Result<(), FrankenError> {
        let existing = self.drive(
            self.conn
                .query("SELECT name FROM sqlite_master WHERE type='table' AND name='_meta'"),
        )?;
        if !existing.is_empty() {
            return Ok(());
        }
        self.drive(self.conn.execute(
            "CREATE TABLE _meta (\n\
                 schema_version INTEGER NOT NULL,\n\
                 created_at INTEGER NOT NULL,\n\
                 franken_ocr_version TEXT NOT NULL,\n\
                 model_version_tag TEXT NOT NULL)",
        ))?;
        self.drive(self.conn.execute(
            "CREATE TABLE runs (\n\
                 run_id TEXT PRIMARY KEY,\n\
                 started_at INTEGER NOT NULL,\n\
                 finished_at INTEGER,\n\
                 input_path TEXT NOT NULL,\n\
                 mode TEXT NOT NULL,\n\
                 quant TEXT NOT NULL,\n\
                 model_version_tag TEXT NOT NULL,\n\
                 exit_code INTEGER NOT NULL,\n\
                 status TEXT NOT NULL)",
        ))?;
        self.drive(self.conn.execute_with_params(
            "INSERT INTO _meta (schema_version, created_at, franken_ocr_version, \
             model_version_tag) VALUES (?, ?, ?, ?)",
            &[
                SqliteValue::Integer(SCHEMA_VERSION),
                SqliteValue::Integer(now_millis()),
                SqliteValue::Text(env!("CARGO_PKG_VERSION").into()),
                SqliteValue::Text("unknown".into()),
            ],
        ))?;
        Ok(())
    }

    /// One attempt at creating the schema in one transaction, so another
    /// process sees no store or a whole one, never `_meta` without its row.
    fn try_create_schema(&self) -> Result<(), FrankenError> {
        let outcome = self
            .drive(self.conn.execute("BEGIN IMMEDIATE"))
            .and_then(|_| self.create_tables())
            .and_then(|()| self.drive(self.conn.execute("COMMIT")).map(drop));
        if outcome.is_err() && self.conn.in_transaction() {
            // The first error is the one that says what happened.
            let _ = self.drive(self.conn.execute("ROLLBACK"));
        }
        outcome
    }

    /// Create the schema, waiting out other first opens. fsqlite's writers
    /// conflict at COMMIT rather than queue at BEGIN, so the loser retries
    /// from BEGIN and finds the winner's tables.
    fn create_schema(&self) -> FocrResult<()> {
        let started = Instant::now();
        loop {
            match self.try_create_schema() {
                Err(
                    FrankenError::Busy
                    | FrankenError::BusyRecovery
                    | FrankenError::BusySnapshot { .. },
                ) if started.elapsed() < FIRST_OPEN_WAIT => std::thread::sleep(FIRST_OPEN_BACKOFF),
                outcome => {
                    return outcome.map_err(|e| {
                        FocrError::Other(anyhow::anyhow!("fsqlite create schema: {e}"))
                    });
                }
            }
        }
    }

    fn init_or_migrate(&self) -> FocrResult<()> {
        if !self.has_meta()? {
            self.create_schema()?;
        }
        let version = self.schema_version()?;
        if version > SCHEMA_VERSION {
            return Err(FocrError::FormatMismatch(format!(
                "run store {} has schema_version {version}, newer than this binary's \
                 {SCHEMA_VERSION} — upgrade focr (forward-only migrations, no downgrade)",
                self.path.display()
            )));
        }
        // Forward migrations land here as versions grow:
        //   1 -> 2: ALTER/backfill, then bump _meta.schema_version — always
        //   additive, applied in order, each step leaving a valid store.
        // (v1 is current; the match keeps the migration seam explicit.)
        match version {
            SCHEMA_VERSION => Ok(()),
            older => Err(FocrError::FormatMismatch(format!(
                "run store {} has unsupported older schema_version {older} (this binary requires \
                 schema_version {SCHEMA_VERSION}): no in-place migration is defined for v{older}; \
                 export records with the older binary (`focr sync export-jsonl`) and replay into a \
                 fresh store (`focr sync import-jsonl`)",
                self.path.display()
            ))),
        }
    }

    /// The on-disk `_meta.schema_version`.
    ///
    /// # Errors
    /// An fsqlite failure or a malformed `_meta`.
    pub fn schema_version(&self) -> FocrResult<i64> {
        let rows = self
            .drive(self.conn.query("SELECT schema_version FROM _meta"))
            .map_err(|e| FocrError::Other(anyhow::anyhow!("fsqlite query _meta: {e}")))?;
        match (rows.len(), rows.first().and_then(|r| r.get(0).map(int))) {
            (1, Some(version)) => Ok(version),
            (count, _) => Err(FocrError::Other(anyhow::anyhow!(
                "malformed _meta: {count} rows, expected 1"
            ))),
        }
    }

    /// Insert (or replace, keyed by `run_id`) one run record.
    ///
    /// # Errors
    /// An fsqlite failure.
    pub fn insert_run(&self, r: &RunRecord) -> FocrResult<()> {
        self.drive(
            self.conn.execute_with_params(
                "INSERT OR REPLACE INTO runs (run_id, started_at, finished_at, input_path, \
             mode, quant, model_version_tag, exit_code, status) \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                &[
                    SqliteValue::Text(r.run_id.as_str().into()),
                    SqliteValue::Integer(r.started_at),
                    r.finished_at
                        .map_or(SqliteValue::Null, SqliteValue::Integer),
                    SqliteValue::Text(r.input_path.as_str().into()),
                    SqliteValue::Text(r.mode.as_str().into()),
                    SqliteValue::Text(r.quant.as_str().into()),
                    SqliteValue::Text(r.model_version_tag.as_str().into()),
                    SqliteValue::Integer(r.exit_code),
                    SqliteValue::Text(r.status.as_str().into()),
                ],
            ),
        )
        .map_err(|e| FocrError::Other(anyhow::anyhow!("fsqlite insert run: {e}")))?;
        Ok(())
    }

    fn rows_to_records(rows: &[fsqlite::Row]) -> Vec<RunRecord> {
        rows.iter()
            .filter_map(|row| {
                let v = row.values();
                if v.len() < 9 {
                    return None;
                }
                Some(RunRecord {
                    run_id: text(&v[0]),
                    started_at: int(&v[1]),
                    finished_at: match &v[2] {
                        SqliteValue::Null => None,
                        other => Some(int(other)),
                    },
                    input_path: text(&v[3]),
                    mode: text(&v[4]),
                    quant: text(&v[5]),
                    model_version_tag: text(&v[6]),
                    exit_code: int(&v[7]),
                    status: text(&v[8]),
                })
            })
            .collect()
    }

    /// Query runs: by exact id, else the most recent `limit` (started_at
    /// descending, run_id as the tiebreak).
    ///
    /// # Errors
    /// [`FocrError::Cancelled`] if cooperative shutdown was requested, or an
    /// fsqlite failure.
    pub fn query(&self, id: Option<&str>, limit: i64) -> FocrResult<Vec<RunRecord>> {
        crate::cancel_checkpoint()?;
        const COLS: &str = "run_id, started_at, finished_at, input_path, mode, quant, \
                            model_version_tag, exit_code, status";
        let rows = match id {
            Some(id) => self
                .drive(self.conn.query_with_params(
                    &format!("SELECT {COLS} FROM runs WHERE run_id = ?"),
                    &[SqliteValue::Text(id.into())],
                ))
                .map_err(|e| FocrError::Other(anyhow::anyhow!("fsqlite query runs: {e}")))?,
            None => self
                .drive(self.conn.query_with_params(
                    &format!(
                        "SELECT {COLS} FROM runs ORDER BY started_at DESC, run_id DESC LIMIT ?"
                    ),
                    &[SqliteValue::Integer(limit.max(0))],
                ))
                .map_err(|e| FocrError::Other(anyhow::anyhow!("fsqlite query runs: {e}")))?,
        };
        Ok(Self::rows_to_records(&rows))
    }

    /// Every run in CANONICAL export order (`run_id` ascending — byte-stable
    /// across stores regardless of insertion order).
    ///
    /// # Errors
    /// [`FocrError::Cancelled`] if cooperative shutdown was requested, or an
    /// fsqlite failure.
    pub fn all_runs_canonical(&self) -> FocrResult<Vec<RunRecord>> {
        crate::cancel_checkpoint()?;
        let rows = self
            .drive(self.conn.query(
                "SELECT run_id, started_at, finished_at, input_path, mode, quant, \
                 model_version_tag, exit_code, status FROM runs ORDER BY run_id ASC",
            ))
            .map_err(|e| FocrError::Other(anyhow::anyhow!("fsqlite query runs: {e}")))?;
        Ok(Self::rows_to_records(&rows))
    }
}

/// Unix milliseconds now.
#[must_use]
pub fn now_millis() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

fn record_to_json(r: &RunRecord) -> serde_json::Value {
    serde_json::json!({
        "schema_version": SCHEMA_VERSION,
        "run_id": r.run_id,
        "started_at": r.started_at,
        "finished_at": r.finished_at,
        "input_path": r.input_path,
        "mode": r.mode,
        "quant": r.quant,
        "model_version_tag": r.model_version_tag,
        "exit_code": r.exit_code,
        "status": r.status,
    })
}

/// One JSONL line back to a record.
///
/// # Errors
/// Malformed JSON or a missing required field.
pub fn record_from_json(line: &str) -> FocrResult<RunRecord> {
    let v: serde_json::Value = serde_json::from_str(line)
        .map_err(|e| FocrError::FormatMismatch(format!("run JSONL line: {e}")))?;
    let s = |k: &str| -> FocrResult<String> {
        v[k].as_str().map(str::to_owned).ok_or_else(|| {
            FocrError::FormatMismatch(format!("run JSONL line missing string field {k:?}"))
        })
    };
    let i = |k: &str| -> FocrResult<i64> {
        v[k].as_i64()
            .ok_or_else(|| FocrError::FormatMismatch(format!("run JSONL line missing int {k:?}")))
    };
    Ok(RunRecord {
        run_id: s("run_id")?,
        started_at: i("started_at")?,
        finished_at: v["finished_at"].as_i64(),
        input_path: s("input_path")?,
        mode: s("mode")?,
        quant: s("quant")?,
        model_version_tag: s("model_version_tag")?,
        exit_code: i("exit_code")?,
        status: s("status")?,
    })
}

/// RAII exclusive-lock sentinel (`<path>.lock`, `create_new`): a concurrent
/// export fails FAST with a clear error instead of corrupting the audit file
/// (a stale lock is reported with its path so the operator can remove it).
struct LockFile(PathBuf);

impl LockFile {
    fn acquire(target: &Path) -> FocrResult<Self> {
        let lock = target.with_extension("jsonl.lock");
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock)
        {
            Ok(_) => Ok(Self(lock)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                Err(FocrError::Other(anyhow::anyhow!(
                    "run-store sync lock held: {} (another export/import in progress? \
                     remove the file if it is stale)",
                    lock.display()
                )))
            }
            Err(e) => Err(FocrError::Other(anyhow::anyhow!(
                "acquire {}: {e}",
                lock.display()
            ))),
        }
    }
}

impl Drop for LockFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Export every run as canonical JSONL — locked, ATOMIC (temp file in the
/// same directory → fsync → rename; a crash or cancellation never leaves a
/// partial file at `out`). Returns the number of records written.
///
/// # Errors
/// [`FocrError::Cancelled`], lock contention, I/O, or an fsqlite failure.
pub fn export_jsonl(store: &RunStore, out: &Path) -> FocrResult<usize> {
    crate::cancel_checkpoint()?;
    let _lock = LockFile::acquire(out)?;
    let records = store.all_runs_canonical()?;
    let tmp = out.with_extension("jsonl.tmp");
    let write_result: FocrResult<()> = (|| {
        let mut f = std::fs::File::create(&tmp)
            .map_err(|e| FocrError::Other(anyhow::anyhow!("create {}: {e}", tmp.display())))?;
        for r in &records {
            crate::cancel_checkpoint()?;
            let line = serde_json::to_string(&record_to_json(r))
                .map_err(|e| FocrError::Other(anyhow::anyhow!("serialize run: {e}")))?;
            writeln!(f, "{line}")
                .map_err(|e| FocrError::Other(anyhow::anyhow!("write {}: {e}", tmp.display())))?;
        }
        crate::cancel_checkpoint()?;
        f.sync_all()
            .map_err(|e| FocrError::Other(anyhow::anyhow!("fsync {}: {e}", tmp.display())))?;
        Ok(())
    })();
    if let Err(err) = write_result {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    std::fs::rename(&tmp, out).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        FocrError::Other(anyhow::anyhow!(
            "rename {} -> {}: {e}",
            tmp.display(),
            out.display()
        ))
    })?;
    Ok(records.len())
}

/// Import (replay) a JSONL audit file — locked and transactional; records
/// replace by `run_id` (idempotent). On cancellation or a malformed line the
/// transaction rolls back cleanly so previously supported records stay intact.
/// Returns the number of records imported.
///
/// # Errors
/// [`FocrError::Cancelled`], lock contention, I/O, a malformed line (fails
/// LOUD with its line number), or an fsqlite failure.
pub fn import_jsonl(store: &RunStore, input: &Path) -> FocrResult<usize> {
    crate::cancel_checkpoint()?;
    let _lock = LockFile::acquire(input)?;
    let text = std::fs::read_to_string(input)
        .map_err(|e| FocrError::Other(anyhow::anyhow!("read {}: {e}", input.display())))?;
    store
        .drive(store.conn.execute("BEGIN IMMEDIATE"))
        .map_err(|e| FocrError::Other(anyhow::anyhow!("fsqlite begin import tx: {e}")))?;
    let mut n = 0usize;
    let outcome: FocrResult<usize> = (|| {
        for (idx, line) in text.lines().enumerate() {
            crate::cancel_checkpoint()?;
            if line.trim().is_empty() {
                continue;
            }
            let record = record_from_json(line).map_err(|e| {
                FocrError::FormatMismatch(format!("{}:{}: {e}", input.display(), idx + 1))
            })?;
            store.insert_run(&record)?;
            n += 1;
        }
        crate::cancel_checkpoint()?;
        store
            .drive(store.conn.execute("COMMIT"))
            .map_err(|e| FocrError::Other(anyhow::anyhow!("fsqlite commit import tx: {e}")))?;
        Ok(n)
    })();
    if outcome.is_err() && store.conn.in_transaction() {
        let _ = store.drive(store.conn.execute("ROLLBACK"));
    }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run a test body on a thread with a generous stack: fsqlite 0.2's VDBE
    /// recursion overflows the 2 MiB default of Rust test threads (the CLI
    /// itself always drives the store from the 8 MiB main thread).
    fn on_big_stack(body: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new()
            .name("focr-store-test".into())
            .stack_size(16 * 1024 * 1024)
            .spawn(body)
            .expect("spawn big-stack test thread")
            .join()
            .unwrap_or_else(|e| std::panic::resume_unwind(e));
    }

    fn scratch_store(name: &str) -> (RunStore, PathBuf) {
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let nonce = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "focr-runstore-{name}-{}-{}-{nonce}",
            std::process::id(),
            now_millis()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("runs.db");
        (RunStore::open(&path).expect("store opens"), dir)
    }

    fn sample(n: u8) -> RunRecord {
        RunRecord {
            run_id: format!("00000000-0000-4000-8000-0000000000{n:02x}"),
            started_at: 1_700_000_000_000 + i64::from(n),
            finished_at: Some(1_700_000_000_500 + i64::from(n)),
            input_path: format!("/pages/page_{n}.png"),
            mode: "ocr".into(),
            quant: "int8".into(),
            model_version_tag: "unlimited-ocr@sha256:2bc48a7a1100".into(),
            exit_code: 0,
            status: "ok".into(),
        }
    }

    #[test]
    fn a_store_without_exactly_one_meta_row_is_refused() {
        on_big_stack(|| {
            for (change, rows) in [
                ("DELETE FROM _meta", 0),
                ("INSERT INTO _meta SELECT * FROM _meta", 2),
            ] {
                let (store, _dir) = scratch_store("metarows");
                let path = store.path().to_path_buf();
                store.drive(store.conn.execute(change)).unwrap();
                drop(store);
                let err = RunStore::open(&path).expect_err("a malformed store must refuse");
                assert!(err.to_string().contains(&format!("{rows} rows")), "{err}");
            }
        });
    }

    #[test]
    fn meta_schema_created_and_versioned() {
        on_big_stack(|| {
            let (store, _dir) = scratch_store("meta");
            assert_eq!(store.schema_version().unwrap(), SCHEMA_VERSION);
            // Reopen: no re-init, version stable.
            let path = store.path().to_path_buf();
            drop(store);
            let again = RunStore::open(&path).expect("reopen migrates/no-ops");
            assert_eq!(again.schema_version().unwrap(), SCHEMA_VERSION);
        });
    }

    #[test]
    fn too_new_store_refused_with_format_mismatch() {
        on_big_stack(|| {
            let (store, _dir) = scratch_store("toonew");
            let path = store.path().to_path_buf();
            let bump = format!("UPDATE _meta SET schema_version = {}", SCHEMA_VERSION + 1);
            store.drive(store.conn.execute(&bump)).unwrap();
            drop(store);
            let err = RunStore::open(&path).expect_err("newer store must refuse");
            assert!(matches!(err, FocrError::FormatMismatch(_)), "{err:?}");
            assert_eq!(err.exit_code(), 7, "FormatMismatch is exit 7");
        });
    }

    #[test]
    fn run_insert_and_query_by_id_and_limit() {
        on_big_stack(|| {
            let (store, _dir) = scratch_store("query");
            for n in 0..5u8 {
                store.insert_run(&sample(n)).unwrap();
            }
            // By id.
            let one = store.query(Some(&sample(3).run_id), 20).unwrap();
            assert_eq!(one.len(), 1);
            assert_eq!(one[0], sample(3));
            // Recent-first with limit.
            let recent = store.query(None, 2).unwrap();
            assert_eq!(recent.len(), 2);
            assert_eq!(recent[0], sample(4), "most recent first");
            assert_eq!(recent[1], sample(3));
            // Unknown id = empty, not an error.
            assert!(store.query(Some("nope"), 20).unwrap().is_empty());
        });
    }

    #[test]
    fn sync_jsonl_roundtrip_and_atomicity() {
        on_big_stack(sync_jsonl_roundtrip_and_atomicity_body);
    }

    fn sync_jsonl_roundtrip_and_atomicity_body() {
        let (store, dir) = scratch_store("sync");
        for n in [3u8, 0, 4, 1, 2] {
            store.insert_run(&sample(n)).unwrap();
        }
        let out = dir.join("audit.jsonl");
        let n = export_jsonl(&store, &out).expect("export");
        assert_eq!(n, 5);
        // No temp/lock residue (atomic rename + RAII lock release).
        assert!(!out.with_extension("jsonl.tmp").exists(), "no temp residue");
        assert!(!out.with_extension("jsonl.lock").exists(), "lock released");
        // Every line parses and carries schema_version.
        let text = std::fs::read_to_string(&out).unwrap();
        for line in text.lines() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!(v["schema_version"].as_i64(), Some(SCHEMA_VERSION));
        }
        // Import into a FRESH store: sets equal; re-export byte-stable.
        let (fresh, dir2) = scratch_store("sync2");
        let m = import_jsonl(&fresh, &out).expect("import");
        assert_eq!(m, 5);
        assert_eq!(
            fresh.all_runs_canonical().unwrap(),
            store.all_runs_canonical().unwrap()
        );
        let out2 = dir2.join("audit.jsonl");
        export_jsonl(&fresh, &out2).unwrap();
        assert_eq!(
            std::fs::read_to_string(&out).unwrap(),
            std::fs::read_to_string(&out2).unwrap(),
            "canonical export is byte-stable across stores"
        );
        // Held lock fails fast with a clear error.
        let _held = LockFile::acquire(&out).unwrap();
        let err = export_jsonl(&store, &out).expect_err("lock contention");
        assert!(format!("{err}").contains("lock held"), "{err}");
    }

    #[test]
    fn malformed_import_fails_loud_with_line_number() {
        on_big_stack(|| {
            let (store, dir) = scratch_store("badline");
            let bad = dir.join("bad.jsonl");
            std::fs::write(&bad, "{\"run_id\": 42}\n").unwrap();
            let err = import_jsonl(&store, &bad).expect_err("malformed line");
            assert!(matches!(err, FocrError::FormatMismatch(_)), "{err:?}");
            assert!(
                format!("{err}").contains(":1:"),
                "carries the line number: {err}"
            );
        });
    }
}
