//! Resident engine: a per-user background process that keeps the loaded model
//! in memory so consecutive `focr ocr` invocations skip the multi-gigabyte
//! artifact load (GH #9 — "run as a server like llama.cpp").
//!
//! Shape: `focr ocr` connects to a loopback TCP daemon (spawned on demand from
//! the same binary) and sends one recognition request; the daemon holds the
//! hydrated [`OcrEngine`] (and therefore the cached `OcrModel`) between
//! requests and exits by itself after a configurable idle period (default ten
//! minutes). Everything else — argument handling, output writing, robot
//! events, run telemetry — stays in the client process, so the observable
//! contract of `focr ocr` is unchanged.
//!
//! Loopback TCP is the one transport that behaves identically on Linux, macOS,
//! and Windows with only the standard library. Access control is the state
//! file, not the port: the daemon binds an ephemeral 127.0.0.1 port and writes
//! `{port, token, …}` to a file only the invoking user can read (0600 on
//! Unix), and every request must present that token. Document images are
//! sensitive, so the daemon holds no request history.
//!
//! Failure philosophy (inherited from the frankentts resident engine this
//! ports): the resident path may only ever make `focr ocr` FASTER, never break
//! it. Every transport-level problem (no daemon, stale state file, version or
//! artifact mismatch, differing inference environment, malformed reply) falls
//! back to the classic in-process load. Only a genuine recognition error
//! crosses the wire as an error, carrying its stable exit-code class.
//!
//! Because decode/preprocess overrides are resolved at model load
//! (`decode_params_from_env` runs inside `OcrModel::load`), the daemon keys
//! its hydrated engine by an option fingerprint: a request with different
//! load-resolved options drops the resident engine and rehydrates, so a warm
//! answer is never served with stale decode parameters. Environment variables
//! that steer inference cannot be re-applied to a live process, so an env
//! fingerprint mismatch refuses the request and the client runs inline.

use std::collections::BTreeMap;
use std::fs;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};

use serde::Deserialize as _;
use serde_json::{Value, json};

use crate::error::{
    EXIT_CANCELLED, EXIT_FORMAT_MISMATCH, EXIT_INPUT_DECODE, EXIT_MODEL_NOT_FOUND, EXIT_TIMEOUT,
    EXIT_USAGE, FocrError, FocrResult,
};
use crate::native_engine::got::{FrameColor, Region};
use crate::native_engine::tromr::{MusicWarning, StaffBBox, StaffSkip};
use crate::native_engine::{
    ChartPageMeta, DecodeOverrides, DecodeReport, ModelIdentity, MusicPageMeta, MusicStaffResult,
    PreprocessOverrides, RawTokenMarginSummary,
};
use crate::resident_coordinator::{FallbackDecision, RequestVisibility, StageTimings};
use crate::{LayoutSpan, OcrEngine, RecognizedDocument};

/// Default idle unload period. Overridable through `FOCR_RESIDENT_IDLE_SECS`
/// (sub-second daemons are for tests; the floor is 1 second).
const DEFAULT_IDLE: Duration = Duration::from_secs(600);

/// How long the client waits for a reply at least. A 3B-parameter VLM page on
/// CPU is minutes, not seconds; the default mirrors the engine's own 10-minute
/// forward-stage budget, and each stage the daemon enters extends it to that
/// stage's own bound ([`ReplyWait::Staged`]).
/// `FOCR_RESIDENT_CLIENT_TIMEOUT_SECS` replaces it with a fixed wait.
const DEFAULT_CLIENT_READ_TIMEOUT: Duration = Duration::from_secs(600);

/// The time a reply takes to reach the client after its stage ends: past a
/// stage's bound plus this, the daemon is wedged.
const REPLY_SLACK: Duration = Duration::from_secs(30);

/// How long a client keeps waiting after Ctrl+C (bd-toeb). The client
/// half-closes its connection, which stops the daemon's decode at its next
/// step, and an Unlimited-OCR-2 page answers with the text it has, which the
/// client writes as an inline run would.
const CANCEL_GRACE: Duration = Duration::from_secs(5);

/// How often the daemon looks for a client that hung up mid-request.
const CLIENT_WATCH_TICK: Duration = Duration::from_millis(100);

/// How long the client waits for the daemon's acknowledgement. The daemon's
/// acceptor thread answers at once, even while its model serves another
/// request, so silence this long means a stopped or wedged process, not a busy
/// one, and the client runs inline (bd-mapo).
const CLIENT_ACK_WAIT: Duration = Duration::from_secs(5);

/// The `kind` of the line the acceptor answers every connection with.
const ACK_KIND: &str = "accepted";

/// The `kind` of a line saying the request's run entered a stage. Any number
/// come between the acknowledgement and the reply.
const STAGE_KIND: &str = "stage";

/// Connections acknowledged and waiting for the model. Past this the acceptor
/// blocks, and later clients wait in the OS backlog for their acknowledgement.
const ACCEPT_QUEUE: usize = 16;

/// How long the client waits for a freshly spawned daemon to write its state
/// file and accept. The daemon binds BEFORE loading the model, so this covers
/// process start only; thirty seconds absorbs a first-launch antivirus scan on
/// Windows. `FOCR_RESIDENT_SPAWN_WAIT_SECS` overrides it.
const DEFAULT_SPAWN_WAIT: Duration = Duration::from_secs(30);

/// Reply size cap. A single page's markdown + layout JSON is well under a
/// megabyte; 64 MiB refuses a corrupt or hostile daemon before it can size an
/// absurd allocation in the client.
const MAX_REPLY_BYTES: usize = 64 * 1024 * 1024;

/// Request size cap (pre-auth TCP): paths + option scalars run a few KB.
const MAX_REQUEST_BYTES: usize = 1024 * 1024;

/// Request size cap for authenticated Unix-socket requests carrying inline
/// base64-encoded PNG/JPEG image payloads (`op: "ocr_regions_batch"`).
#[cfg(unix)]
const MAX_UNIX_REQUEST_BYTES: usize = 32 * 1024 * 1024;

/// Resident daemon wire protocol version (v9 adds Unix-socket multi-model LRU
/// and batched in-memory region OCR `"op": "ocr_regions_batch"`).
pub const PROTOCOL: u64 = 9;

/// Upper clamp for user-supplied second counts (one year). `Instant + Duration`
/// PANICS on overflow, so an absurd `FOCR_RESIDENT_*_SECS` value must not reach
/// deadline arithmetic — in the daemon's case that panic would fire at startup
/// and turn every later client run into a full spawn-wait stall.
const MAX_CONFIG_SECS: u64 = 31_536_000;

/// `FOCR_*` variables EXEMPT from the inference-environment fingerprint.
///
/// The fingerprint is a prefix scan over every `FOCR_*` variable rather than a
/// curated allow-list: the daemon inherits the environment of the client that
/// spawned it, and a later client with a DIFFERENT inference environment must
/// not be served from that process, so any variable this list does not exempt
/// participates in the match and a mismatch refuses the request (the client
/// then runs inline, which honors its own environment). The scan direction is
/// deliberate — a NEW inference-steering variable is fingerprinted by default;
/// forgetting to exempt a harmless one costs only an unnecessary inline
/// fallback, while the inverse (a curated include-list missing a real steering
/// variable) would serve a warm answer computed under the wrong environment.
///
/// Exempt: the resident transport's own knobs (they select HOW the run is
/// served, not what it computes) and client-process-only surfaces (progress
/// rendering, run telemetry, pull-time manifest override).
const ENV_FINGERPRINT_EXEMPT: &[&str] = &[
    "FOCR_NO_RESIDENT",
    "FOCR_RESIDENT_IDLE_SECS",
    "FOCR_RESIDENT_DIR",
    "FOCR_RESIDENT_LOG",
    "FOCR_RESIDENT_SPAWN_WAIT_SECS",
    "FOCR_RESIDENT_CLIENT_TIMEOUT_SECS",
    "FOCR_NO_PROGRESS",
    "FOCR_RUN_STORE",
    "FOCR_MANIFEST_URL",
    // FOCR_TIMING additionally disables the resident client entirely (its
    // stderr trace would print invisibly in the daemon).
    "FOCR_TIMING",
];

/// How long the client waits for the daemon's reply after its request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReplyWait {
    /// `FOCR_RESIDENT_CLIENT_TIMEOUT_SECS`: this long, whatever the daemon
    /// reports.
    Fixed(Duration),
    /// The default: this long, or until the stage the daemon last entered
    /// must have ended, whichever is later. A stage's bound is its budget,
    /// the grace the engine gives a stopped stage
    /// ([`crate::native_engine::document_budget_grace`]) and [`REPLY_SLACK`].
    /// A stage without a budget has no bound, and neither has the wait, as
    /// inline: a v2 page that stops at its budget is answered, never read
    /// again inline.
    Staged(Duration),
}

impl ReplyWait {
    /// The deadline (`None`: none) once the daemon enters a stage with
    /// `budget` at `now`, for a request sent at `started` and waited on
    /// until `current`. The bound is clamped like a configured wait, since
    /// `Instant + Duration` panics on overflow.
    fn after_stage(
        self,
        started: Instant,
        now: Instant,
        budget: Option<Duration>,
        current: Option<Instant>,
    ) -> Option<Instant> {
        match self {
            Self::Fixed(_) => current,
            Self::Staged(floor) => budget.map(|budget| {
                let bound = budget
                    .saturating_add(crate::native_engine::document_budget_grace(budget))
                    .saturating_add(REPLY_SLACK)
                    .min(Duration::from_secs(MAX_CONFIG_SECS));
                (now + bound).max(started + floor)
            }),
        }
    }

    /// The deadline before any stage.
    fn first(self, started: Instant) -> Instant {
        match self {
            Self::Fixed(wait) | Self::Staged(wait) => started + wait,
        }
    }
}

fn client_reply_wait() -> ReplyWait {
    std::env::var("FOCR_RESIDENT_CLIENT_TIMEOUT_SECS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        // Zero is rejected rather than honored: `set_read_timeout(Some(ZERO))`
        // is an error in std, so a literal 0 would fail every connect.
        .filter(|&seconds| seconds > 0)
        .map_or(ReplyWait::Staged(DEFAULT_CLIENT_READ_TIMEOUT), |seconds| {
            ReplyWait::Fixed(Duration::from_secs(seconds.min(MAX_CONFIG_SECS)))
        })
}

fn spawn_wait() -> Duration {
    std::env::var("FOCR_RESIDENT_SPAWN_WAIT_SECS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .map_or(DEFAULT_SPAWN_WAIT, |seconds| {
            Duration::from_secs(seconds.min(MAX_CONFIG_SECS))
        })
}

fn idle_period() -> Duration {
    std::env::var("FOCR_RESIDENT_IDLE_SECS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|&seconds| seconds > 0)
        .map_or(DEFAULT_IDLE, |seconds| {
            Duration::from_secs(seconds.min(MAX_CONFIG_SECS))
        })
}

/// Whether the resident path is enabled at all: on by default, disabled by the
/// `--no-resident` flag or by `FOCR_NO_RESIDENT=1|true` for callers that
/// cannot pass flags.
#[must_use]
pub fn enabled(no_resident_flag: bool) -> bool {
    if no_resident_flag {
        return false;
    }
    !matches!(
        std::env::var("FOCR_NO_RESIDENT").ok().as_deref(),
        Some("1") | Some("true")
    )
}

// -------------------------------------------------------------------- state file

fn resident_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("FOCR_RESIDENT_DIR") {
        return Some(PathBuf::from(dir));
    }
    crate::dist::cache_root()
}

/// A short stable digest of the resolved model artifact path, so distinct
/// models get distinct daemons. `RandomState` keys vary per process, so this
/// hand-rolls FNV-1a. Canonicalized first: two spellings of the same artifact
/// must share a daemon, while `./m.focrq` from two directories must not.
fn root_digest(root: &Path) -> u64 {
    let canonical = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in canonical.to_string_lossy().as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn state_path(root: &Path) -> Option<PathBuf> {
    resident_dir().map(|dir| dir.join(format!("resident-{:016x}.json", root_digest(root))))
}

struct DaemonState {
    port: u16,
    token: String,
}

fn read_state(root: &Path) -> Option<DaemonState> {
    let path = state_path(root)?;
    let raw = fs::read_to_string(path).ok()?;
    let value: Value = serde_json::from_str(&raw).ok()?;
    Some(DaemonState {
        port: u16::try_from(value.get("port")?.as_u64()?).ok()?,
        token: value.get("token")?.as_str()?.to_owned(),
    })
}

fn write_state(root: &Path, port: u16, token: &str) -> std::io::Result<PathBuf> {
    let path = state_path(root).ok_or_else(|| {
        std::io::Error::other("no cache directory and no FOCR_RESIDENT_DIR; cannot go resident")
    })?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let body = json!({
        "port": port,
        "token": token,
        "pid": std::process::id(),
        "version": env!("CARGO_PKG_VERSION"),
        "model_root": root.to_string_lossy(),
    })
    .to_string();
    // Write-then-rename so a client never reads a half-written file. The
    // staging file is born 0600 on unix — the token is inside, so there must
    // be no umask window in which another user can read it.
    let staging = path.with_extension("json.tmp");
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&staging)?;
        file.write_all(body.as_bytes())?;
    }
    #[cfg(not(unix))]
    fs::write(&staging, &body)?;
    fs::rename(&staging, &path)?;
    Ok(path)
}

/// 128 bits of `RandomState` entropy (seeded from the OS) as the session
/// token. The real gate is the 0600 state file; the token binds a socket
/// connection to that file.
fn fresh_token() -> String {
    let mut token = String::with_capacity(32);
    for _ in 0..2 {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u128(std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_nanos()));
        hasher.write_u32(std::process::id());
        token.push_str(&format!("{:016x}", hasher.finish()));
    }
    token
}

/// The artifact identity the daemon pins at hydration: a re-pull or re-convert
/// must not be served from a stale resident model. Full nanosecond mtime, not
/// whole seconds — a re-convert landing within the same second at the same
/// byte length would otherwise stamp identical and be served stale.
fn artifact_stamp(root: &Path) -> (u64, u64) {
    let Ok(meta) = fs::metadata(root) else {
        return (0, 0);
    };
    let mtime = meta
        .modified()
        .ok()
        .and_then(|time| time.duration_since(SystemTime::UNIX_EPOCH).ok())
        .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX));
    (mtime, meta.len())
}

/// Estimate the on-disk artifact footprint of `root` in bytes for byte-capped
/// multi-model daemon residency accounting. Returns `0` for non-existent
/// virtual paths (used by unit tests with synthetic backends).
#[must_use]
pub fn artifact_size_bytes(root: &Path) -> u64 {
    let Ok(meta) = fs::metadata(root) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    if meta.is_dir() {
        let Ok(entries) = fs::read_dir(root) else {
            return 0;
        };
        let mut total = 0u64;
        for entry in entries.flatten() {
            if let Ok(m) = entry.metadata()
                && m.is_file()
            {
                total = total.saturating_add(m.len());
            }
        }
        return total;
    }
    0
}

fn env_fingerprint() -> Value {
    // BTreeMap for a deterministic key order (std::env::vars() order is
    // unspecified); Value equality is content-based either way, but the wire
    // bytes staying stable keeps diffs in FOCR_RESIDENT_LOG readable.
    let mut map = std::collections::BTreeMap::new();
    for (key, value) in std::env::vars() {
        if key.starts_with("FOCR_") && !ENV_FINGERPRINT_EXEMPT.contains(&key.as_str()) {
            map.insert(key, Value::String(value));
        }
    }
    Value::Object(map.into_iter().collect())
}

// ------------------------------------------------------------------------ client

/// A daemon's successful reply: the document plus how its decode ended
/// (U2-X2) and which model ran (U2-E1), so a resident run reports the same
/// `finish_reason`, `warnings[]`, `model_id` and exit code an inline one
/// would.
pub struct ResidentReply {
    /// The recognized document.
    pub document: RecognizedDocument,
    /// The daemon's decode report, with the client's own admission warnings
    /// (bd-u77k) and no `ids`; `None` when its model recorded none.
    pub report: Option<DecodeReport>,
    /// `None` when the reply names no model this binary registers.
    pub model: Option<ModelIdentity>,
    /// A TrOMR run's staves and musical-sanity warnings; `None` for every
    /// other run.
    pub music: Option<MusicPageMeta>,
    /// A OneChart run's number head and verdict; `None` for every other run.
    pub chart: Option<ChartPageMeta>,
    /// Per-request model, fallback, effective deadline, and stage timing visibility.
    pub visibility: Option<RequestVisibility>,
    /// Opt-in uncalibrated raw greedy logit-margin summary (`--include-raw-token-margins`).
    /// Always `None` unless the caller explicitly opted in.
    pub raw_token_margins: Option<RawTokenMarginSummary>,
}

fn chart_to_wire(meta: &ChartPageMeta) -> Value {
    json!({
        "pred_locs": meta.pred_locs,
        "reliable_distance": meta.reliable_distance,
        "reliable": meta.reliable,
    })
}

/// `None` when any part cannot be read: a half-read head is worse than falling
/// back to an inline run.
fn chart_from_wire(value: &Value) -> Option<ChartPageMeta> {
    let pred_locs = value
        .get("pred_locs")?
        .as_array()?
        .iter()
        .map(|slot| slot.as_f64().map(|v| v as f32))
        .collect::<Option<Vec<f32>>>()?;
    let reliable_distance = match value.get("reliable_distance")? {
        Value::Null => None,
        distance => Some(distance.as_f64()?),
    };
    let reliable = match value.get("reliable")? {
        Value::Null => None,
        verdict => Some(verdict.as_bool()?),
    };
    Some(ChartPageMeta {
        pred_locs,
        reliable_distance,
        reliable,
    })
}

fn bbox_to_wire(bbox: StaffBBox) -> Value {
    json!([bbox.0, bbox.1, bbox.2, bbox.3])
}

fn bbox_from_wire(value: &Value) -> Option<StaffBBox> {
    let edges = value.as_array()?;
    let edge = |index: usize| -> Option<usize> {
        edges
            .get(index)?
            .as_u64()
            .and_then(|e| usize::try_from(e).ok())
    };
    Some((edge(0)?, edge(1)?, edge(2)?, edge(3)?))
}

fn music_to_wire(meta: &MusicPageMeta) -> Value {
    let staves: Vec<Value> = meta
        .staves
        .iter()
        .map(|staff| {
            json!({
                "index": staff.index,
                "bbox": bbox_to_wire(staff.bbox),
                "semantic": staff.semantic,
            })
        })
        .collect();
    let skips: Vec<Value> = meta
        .skips
        .iter()
        .map(|skip| {
            json!({ "index": skip.index, "bbox": bbox_to_wire(skip.bbox), "reason": skip.reason })
        })
        .collect();
    let warnings: Vec<Value> = meta
        .warnings
        .iter()
        .map(|warning| {
            json!({
                "kind": warning.kind,
                "part": warning.part,
                "measure": warning.measure,
                "detail": warning.detail,
            })
        })
        .collect();
    json!({ "staves": staves, "skips": skips, "warnings": warnings })
}

/// The metadata [`music_to_wire`] wrote, or `None` for anything else: the
/// client then reads the page itself rather than report part of what it found.
fn music_from_wire(value: &Value) -> Option<MusicPageMeta> {
    let uint = |item: &Value, key: &str| -> Option<usize> {
        item.get(key)?
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
    };
    let text =
        |item: &Value, key: &str| -> Option<String> { item.get(key)?.as_str().map(str::to_owned) };
    let list = |key: &str| value.get(key).and_then(Value::as_array);
    let staves = list("staves")?
        .iter()
        .map(|staff| {
            Some(MusicStaffResult {
                index: uint(staff, "index")?,
                bbox: bbox_from_wire(staff.get("bbox")?)?,
                // Older daemons did not preserve the native stream. Falling
                // back inline is the only way to return the complete result.
                semantic: text(staff, "semantic")?,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let skips = list("skips")?
        .iter()
        .map(|skip| {
            Some(StaffSkip {
                index: uint(skip, "index")?,
                bbox: bbox_from_wire(skip.get("bbox")?)?,
                reason: text(skip, "reason")?,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let warnings = list("warnings")?
        .iter()
        .map(|warning| {
            Some(MusicWarning {
                kind: crate::native_engine::tromr::music_warning_kind(
                    warning.get("kind")?.as_str()?,
                )?,
                part: uint(warning, "part")?,
                measure: uint(warning, "measure")?,
                detail: text(warning, "detail")?,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some(MusicPageMeta {
        staves,
        skips,
        warnings,
    })
}

/// The reply's `model_id`/`source_sha256` pair, its id mapped back onto the
/// registry.
fn model_from_reply(reply: &Value) -> Option<ModelIdentity> {
    let arch = reply
        .get("model_id")
        .and_then(Value::as_str)
        .and_then(crate::native_engine::model_arch::arch_by_id)?;
    Some(ModelIdentity {
        model_id: arch.id(),
        source_sha256: reply
            .get("source_sha256")
            .and_then(Value::as_str)
            .map(str::to_owned),
    })
}

/// One recognition request as it crosses the wire: everything the daemon needs
/// to reproduce the exact recognition the client would have run inline.
pub struct ResidentRequest<'a> {
    /// The input image path (the client absolutizes it; the daemon's cwd is
    /// unrelated).
    pub image: &'a Path,
    /// The RESOLVED model artifact path (a concrete `.focrq` file or
    /// safetensors directory) — the daemon key. The client resolves before
    /// trying the wire so an unresolvable model takes the inline path's
    /// download-offer/exit-3 contract unchanged.
    pub model: PathBuf,
    /// Load-resolved decode overrides (part of the rehydration fingerprint).
    pub decode: DecodeOverrides,
    /// Load-resolved preprocess overrides (part of the rehydration fingerprint).
    pub preprocess: PreprocessOverrides,
    /// GOT-OCR2 `--format` mode (forward-read; set per request in the daemon).
    pub format: bool,
    /// GOT-OCR2 square pad, from the task (forward-read; set per request).
    pub square_pad: bool,
    /// GOT-OCR2 `--box` / `--color` region (forward-read; set per request).
    pub region: Option<Region>,
    /// SmolVLM2 `--task describe` question (forward-read; set per request).
    pub question: Option<&'a str>,
    /// Opt-in uncalibrated raw greedy logit-margin telemetry (`--include-raw-token-margins`).
    pub include_raw_token_margins: bool,
    /// Told each stage the daemon enters for this request.
    pub on_stage: Option<OnStage<'a>>,
}

/// Told a stage's name and budget.
pub type OnStage<'a> = &'a dyn Fn(&str, Option<Duration>);

fn options_value(request: &ResidentRequest<'_>) -> Value {
    let mut val = json!({
        "decode": {
            "max_length": request.decode.max_length,
            "temperature": request.decode.temperature,
            "no_repeat_ngram": request.decode.no_repeat_ngram,
            "ngram_window": request.decode.ngram_window,
            "max_page_tokens": request.decode.max_page_tokens,
        },
        "preprocess": {
            "base_size": request.preprocess.base_size,
            "image_size": request.preprocess.image_size,
            "gundam": request.preprocess.gundam,
        },
        "format": request.format,
        "square_pad": request.square_pad,
        "region": region_to_wire(request.region),
        "question": request.question,
    });
    if request.include_raw_token_margins {
        val["include_raw_token_margins"] = Value::Bool(true);
    }
    val
}

/// A region as `{"box": [x1, y1, x2, y2]}`, `{"point": [x, y]}`,
/// `{"color": "red"}`, or null.
fn region_to_wire(region: Option<Region>) -> Value {
    match region {
        None => Value::Null,
        Some(Region::Box(coords)) => json!({ "box": coords }),
        Some(Region::Point(coords)) => json!({ "point": coords }),
        Some(Region::Color(color)) => json!({ "color": color.name() }),
    }
}

fn region_from_wire(value: Option<&Value>) -> Option<Region> {
    let value = value?;
    let coords = |key: &str| -> Option<Vec<f64>> {
        value
            .get(key)?
            .as_array()?
            .iter()
            .map(Value::as_f64)
            .collect()
    };
    if let Some(coords) = coords("box") {
        return coords.try_into().ok().map(Region::Box);
    }
    if let Some(coords) = coords("point") {
        return coords.try_into().ok().map(Region::Point);
    }
    FrameColor::from_name(value.get("color")?.as_str()?).map(Region::Color)
}

/// Try to recognize through a resident daemon, spawning one if none is
/// listening.
///
/// `Ok(None)` means "no resident path available, run inline" and is always
/// safe; a daemon spawned in the background (if any) serves the NEXT
/// invocation warm. `Ok(Some)` is a completed recognition; `Err` is a genuine
/// recognition error from the daemon, carrying the same exit-code class the
/// inline path would have produced.
///
/// # Errors
/// Recognition errors reported by the daemon (`kind: "ocr"`), plus
/// [`FocrError::Cancelled`] when cooperative shutdown fires while waiting for
/// the reply (matching the inline decode loop's Ctrl+C contract); every
/// transport-shaped failure is `Ok(None)`. A model this process's
/// environment does not admit (U2-A7) is `Ok(None)` before any connect or
/// spawn, and the inline load refuses it.
///
/// A run the daemon answers prints what the inline load would have printed
/// at admission (its `ignored_lever` warnings and the experimental note) once
/// the answer arrives, so a fallback never prints them twice.
pub fn try_recognize(request: &ResidentRequest<'_>) -> FocrResult<Option<ResidentReply>> {
    let Some(admission) = crate::native_engine::resident_admission(&request.model) else {
        return Ok(None);
    };
    let outcome = match connect(&request.model) {
        Some(stream) => roundtrip(stream, request),
        None => Ok(None),
    };
    if !matches!(outcome, Ok(None)) {
        admission.announce();
    }
    Ok(outcome?.map(|mut reply| {
        if let Some(report) = &mut reply.report {
            report.admission_warnings = admission.warnings;
        }
        reply
    }))
}

/// Why one connect attempt did not produce a stream — the state-file removal
/// decision needs the kind.
enum ConnectFailure {
    /// No state file exists; nothing to retry against and nothing to clear.
    NoState,
    /// The kernel actively refused: nothing is listening on the recorded port,
    /// so the state file is provably stale and safe to clear.
    Refused,
    /// A timeout or any other error: the daemon may be alive but mid-request
    /// (a forward is minutes long); deleting its state file would orphan a
    /// healthy multi-gigabyte process.
    Other,
}

fn connect(root: &Path) -> Option<TcpStream> {
    // No resolvable state directory (no cache root, no FOCR_RESIDENT_DIR):
    // a spawned daemon would fail its state write immediately, and the poll
    // below would then burn the full spawn wait (30 s) on EVERY run. Bail to
    // the inline path up front instead.
    state_path(root)?;
    let mut last = ConnectFailure::NoState;
    for attempt in 0..3 {
        if attempt > 0 {
            std::thread::sleep(Duration::from_millis(300));
        }
        match connect_once(root) {
            Ok(stream) => return Some(stream),
            Err(ConnectFailure::NoState) => {
                last = ConnectFailure::NoState;
                break;
            }
            Err(failure) => last = failure,
        }
    }
    match last {
        // Provably nothing listening: clear the stale state, spawn fresh.
        ConnectFailure::Refused => {
            if let Some(path) = state_path(root)
                && path.exists()
            {
                let _ = fs::remove_file(&path);
            }
        }
        ConnectFailure::NoState => {}
        // Possibly a live daemon on a loaded machine, or with its accept queue
        // full. Removing its state here would orphan it — never again findable,
        // idling gigabytes until its timer — while a duplicate spawned beside
        // it. Fall back inline and leave the daemon to answer the next run.
        ConnectFailure::Other => return None,
    }
    spawn_daemon(root)?;
    let deadline = Instant::now() + spawn_wait();
    while Instant::now() < deadline {
        if let Ok(stream) = connect_once(root) {
            return Some(stream);
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    None
}

fn connect_once(root: &Path) -> Result<TcpStream, ConnectFailure> {
    let state = read_state(root).ok_or(ConnectFailure::NoState)?;
    let stream = TcpStream::connect_timeout(
        &(Ipv4Addr::LOCALHOST, state.port).into(),
        Duration::from_millis(1000),
    )
    .map_err(|error| {
        if error.kind() == std::io::ErrorKind::ConnectionRefused {
            ConnectFailure::Refused
        } else {
            ConnectFailure::Other
        }
    })?;
    // A SHORT per-syscall timeout, looped in `roundtrip` up to the overall
    // client timeout: the reply wait spans a minutes-long forward, and a
    // single long blocking read would make the client deaf to Ctrl+C (the
    // inline path polls the cooperative-shutdown flag every decode step; the
    // resident wait must match that responsiveness).
    stream
        .set_read_timeout(Some(Duration::from_millis(500)))
        .map_err(|_| ConnectFailure::Other)?;
    stream.set_nodelay(true).ok();
    Ok(stream)
}

fn spawn_daemon(root: &Path) -> Option<()> {
    let exe = std::env::current_exe().ok()?;
    let mut command = Command::new(exe); // ubs:ignore — this binary's own path, never input
    command
        .arg("resident-daemon")
        .arg("--model-root")
        .arg(root)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    // Field diagnostics: the daemon's stderr is discarded by default;
    // FOCR_RESIDENT_LOG routes it to a file instead, which is how a silent
    // failure to serve gets a voice.
    if let Ok(log) = std::env::var("FOCR_RESIDENT_LOG")
        && let Ok(file) = fs::OpenOptions::new().create(true).append(true).open(&log)
        && let Ok(err) = file.try_clone()
    {
        command.stdout(file).stderr(err);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // DETACHED_PROCESS | CREATE_NO_WINDOW: outlive the console, show nothing.
        command.creation_flags(0x0000_0008 | 0x0800_0000);
    }
    command.spawn().ok().map(|_child| ())
}

fn roundtrip(
    mut stream: TcpStream,
    request: &ResidentRequest<'_>,
) -> FocrResult<Option<ResidentReply>> {
    let Some(state) = read_state(&request.model) else {
        return Ok(None);
    };
    let image = std::path::absolute(request.image).unwrap_or_else(|_| request.image.to_path_buf());
    let header = json!({
        "protocol": PROTOCOL,
        "op": "ocr",
        "token": state.token,
        "version": env!("CARGO_PKG_VERSION"),
        "model_root": request.model.to_string_lossy(),
        "image": image.to_string_lossy(),
        "options": options_value(request),
        "env": env_fingerprint(),
    });
    if stream
        .write_all(format!("{header}\n").as_bytes())
        .and_then(|()| stream.flush())
        .is_err()
    {
        return Ok(None);
    }

    let waits = (CLIENT_ACK_WAIT, client_reply_wait());
    let on_stage = |name: &str, budget: Option<Duration>| {
        if let Some(on_stage) = request.on_stage {
            on_stage(name, budget);
        }
    };
    let Some(line) = read_reply(&mut stream, waits, crate::cancel_checkpoint, on_stage)? else {
        return Ok(None);
    };
    let reply = reply_from_wire(&line);
    if crate::shutdown_requested() {
        return answer_after_cancel(reply);
    }
    reply
}

/// What a run cancelled while it waited makes of the daemon's answer
/// (bd-toeb). A page whose decode the same Ctrl+C stopped stands: the run
/// writes it and exits 6, as inline. Any other answer, a page the daemon
/// finished first or one that cannot be read, ends the run cancelled.
fn answer_after_cancel(
    reply: FocrResult<Option<ResidentReply>>,
) -> FocrResult<Option<ResidentReply>> {
    match reply {
        Ok(Some(reply))
            if reply.report.as_ref().is_some_and(|report| {
                report.run_finish_reason() == crate::native_engine::FinishReason::Cancelled
            }) =>
        {
            Ok(Some(reply))
        }
        _ => Err(FocrError::Cancelled),
    }
}

/// What the daemon's reply `line` means for this run; see [`try_recognize`].
fn reply_from_wire(line: &[u8]) -> FocrResult<Option<ResidentReply>> {
    let Ok(reply) = serde_json::from_slice::<Value>(line) else {
        return Ok(None);
    };
    if reply.get("ok").and_then(Value::as_bool) == Some(true) {
        let markdown = reply
            .get("markdown")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        // A reply without it comes from a daemon that predates `--raw`, which
        // an inline run can still answer.
        let Some(raw) = reply.get("raw").and_then(Value::as_str) else {
            return Ok(None);
        };
        let layout = reply
            .get("layout")
            .and_then(Value::as_array)
            .map(|spans| spans.iter().filter_map(LayoutSpan::from_json).collect())
            .unwrap_or_default();
        // A report that cannot be read is worse than an inline run: its
        // warnings and exit code would be lost.
        let report = match reply.get("report") {
            None | Some(Value::Null) => None,
            Some(wire) => match DecodeReport::deserialize(wire) {
                Ok(report) => Some(report),
                Err(_) => return Ok(None),
            },
        };
        let model = model_from_reply(&reply);
        let music = match reply.get("music").map(music_from_wire) {
            None => None,
            Some(Some(music)) => Some(music),
            Some(None) => return Ok(None),
        };
        if model
            .as_ref()
            .is_some_and(|model| model.model_id == "tromr")
            && music.is_none()
        {
            return Ok(None);
        }
        let chart = match reply.get("chart").map(chart_from_wire) {
            None => None,
            Some(Some(chart)) => Some(chart),
            Some(None) => return Ok(None),
        };
        let visibility = match reply.get("visibility") {
            None | Some(Value::Null) => None,
            Some(wire) => match RequestVisibility::deserialize(wire) {
                Ok(v) => Some(v),
                Err(_) => return Ok(None),
            },
        };
        let raw_token_margins = match reply.get("raw_token_margins") {
            None | Some(Value::Null) => None,
            Some(wire) => match RawTokenMarginSummary::deserialize(wire) {
                Ok(m) => Some(m),
                Err(_) => return Ok(None),
            },
        };
        return Ok(Some(ResidentReply {
            document: RecognizedDocument {
                markdown,
                raw: raw.to_owned(),
                layout,
            },
            report,
            model,
            music,
            chart,
            visibility,
            raw_token_margins,
        }));
    }
    // A recognition error is real and final; anything transport-shaped means
    // fallback.
    match reply.get("kind").and_then(Value::as_str) {
        Some("ocr") => {
            let code = reply
                .get("exit_code")
                .and_then(Value::as_i64)
                .and_then(|c| i32::try_from(c).ok())
                .unwrap_or(crate::error::EXIT_GENERIC);
            let message = reply
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("resident recognition failed")
                .to_owned();
            Err(wire_error(code, message))
        }
        _ => Ok(None),
    }
}

/// The daemon's reply line, or `None` to run inline: it did not acknowledge
/// within `ack_wait`, the reply took past `reply_wait`, or the transport failed.
///
/// A daemon that refuses a request answers with the refusal alone, so any first
/// line but the acknowledgement or a stage is the reply, and `on_stage` hears
/// each stage on the way to it, which also moves the deadline
/// ([`ReplyWait::after_stage`]). The reply is one JSON line; the cap refuses a
/// corrupt daemon before it sizes an allocation in this process. The socket's
/// per-syscall timeout is short (see `connect_once`), so this loop can poll
/// `checkpoint` between reads. Ctrl+C there gives the daemon, which the same
/// signal reaches, [`CANCEL_GRACE`] to answer with what it has; the caller
/// judges that answer ([`answer_after_cancel`]). A cancelled wait that ends
/// without one is [`FocrError::Cancelled`], exit 6 as inline, never `None`:
/// a run the user stopped must not start again inline.
fn read_reply(
    stream: &mut TcpStream,
    (ack_wait, reply_wait): (Duration, ReplyWait),
    checkpoint: impl Fn() -> FocrResult<()>,
    on_stage: impl Fn(&str, Option<Duration>),
) -> FocrResult<Option<Vec<u8>>> {
    let started = Instant::now();
    let mut deadline = Some(reply_wait.first(started));
    let mut acknowledged = false;
    let mut cancelled = false;
    let mut buffer: Vec<u8> = Vec::new();
    let mut chunk = [0_u8; 65536];
    loop {
        if !cancelled {
            match checkpoint() {
                Ok(()) => {}
                // Half-closing tells the daemon its client stopped waiting,
                // which stops its decode whatever process group the signal
                // reached ([`stop_when_client_leaves`]); its answer can still
                // come back on the other half.
                Err(FocrError::Cancelled) => {
                    cancelled = true;
                    deadline = Some(Instant::now() + CANCEL_GRACE);
                    let _ = stream.shutdown(std::net::Shutdown::Write);
                }
                Err(error) => return Err(error),
            }
        }
        let no_reply = || {
            if cancelled {
                Err(FocrError::Cancelled)
            } else {
                Ok(None)
            }
        };
        if let Some(end) = buffer.iter().position(|&byte| byte == b'\n') {
            let mut line: Vec<u8> = buffer.drain(..=end).collect();
            line.pop();
            if !acknowledged && is_acknowledgement(&line) {
                acknowledged = true;
                continue;
            }
            if let Some((name, budget)) = stage_from_wire(&line) {
                if !cancelled {
                    deadline = reply_wait.after_stage(started, Instant::now(), budget, deadline);
                    on_stage(&name, budget);
                }
                continue;
            }
            return Ok(Some(line));
        }
        if buffer.len() >= MAX_REPLY_BYTES {
            return no_reply();
        }
        let now = Instant::now();
        if deadline.is_some_and(|deadline| now >= deadline)
            || (!acknowledged && !cancelled && now.duration_since(started) >= ack_wait)
        {
            return no_reply();
        }
        match stream.read(&mut chunk) {
            Ok(0) => return no_reply(),
            Ok(count) => buffer.extend_from_slice(&chunk[..count]),
            // A per-syscall timeout is the expected idle tick while the
            // daemon's forward runs; anything else is transport-shaped.
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(_) => return no_reply(),
        }
    }
}

fn is_acknowledgement(line: &[u8]) -> bool {
    serde_json::from_slice::<Value>(line)
        .is_ok_and(|reply| reply.get("kind").and_then(Value::as_str) == Some(ACK_KIND))
}

/// A stage line's name and budget; `None` for any other line.
fn stage_from_wire(line: &[u8]) -> Option<(String, Option<Duration>)> {
    let line = serde_json::from_slice::<Value>(line).ok()?;
    if line.get("kind")?.as_str()? != STAGE_KIND {
        return None;
    }
    let budget = line.get("budget_ms").and_then(Value::as_u64);
    Some((
        line.get("name")?.as_str()?.to_owned(),
        budget.map(Duration::from_millis),
    ))
}

/// The text [`wire_error`] rebuilds `error` from. A variant it rebuilds writes
/// its own prefix back, so that variant crosses as its message alone.
fn wire_message(error: &FocrError) -> String {
    match error {
        FocrError::Usage(message)
        | FocrError::ModelNotFound(message)
        | FocrError::InputDecode(message)
        | FocrError::Timeout(message)
        | FocrError::FormatMismatch(message) => message.clone(),
        other => other.to_string(),
    }
}

fn wire_error(exit_code: i32, message: String) -> FocrError {
    match exit_code {
        EXIT_USAGE => FocrError::Usage(message),
        EXIT_MODEL_NOT_FOUND => FocrError::ModelNotFound(message),
        EXIT_INPUT_DECODE => FocrError::InputDecode(message),
        EXIT_TIMEOUT => FocrError::Timeout(message),
        EXIT_CANCELLED => FocrError::Cancelled,
        EXIT_FORMAT_MISMATCH => FocrError::FormatMismatch(message),
        _ => FocrError::Other(anyhow::anyhow!(message)),
    }
}

// ------------------------------------------------------------------------ daemon

/// The daemon's hydrated engine plus the identity it was hydrated under.
struct ResidentEngine {
    engine: OcrEngine,
    /// Canonical JSON of the load-resolved options the engine was built with.
    fingerprint: String,
    /// `(mtime_nanos, len)` of the model artifact at hydration.
    stamp: (u64, u64),
}

/// Answer every connection at once and hand it to the serial worker, whatever
/// the worker is doing, so a client can tell a busy daemon from a dead one.
fn accept_connections(
    listener: &TcpListener,
    queue: &std::sync::mpsc::SyncSender<(TcpStream, Instant)>,
) {
    let acknowledgement = format!("{}\n", json!({ "ok": true, "kind": ACK_KIND }));
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else {
            return;
        };
        let accepted_at = Instant::now();
        let _ = stream.write_all(acknowledgement.as_bytes());
        if queue.send((stream, accepted_at)).is_err() {
            return;
        }
    }
}

/// Run the resident daemon until the idle period passes without a request.
///
/// Binds first and hydrates lazily on the first request, so the process is
/// connectable within milliseconds of spawning and a daemon that never gets a
/// request costs no model memory before its idle exit.
///
/// # Errors
/// Fails only on bind/state-file setup problems; per-request failures are
/// reported to that request's client and never end the daemon.
pub fn run_daemon(model_root: &Path) -> FocrResult<()> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .map_err(|error| FocrError::Other(anyhow::anyhow!("resident daemon bind: {error}")))?;
    let port = listener
        .local_addr()
        .map_err(|error| FocrError::Other(anyhow::anyhow!("resident daemon addr: {error}")))?
        .port();
    let token = fresh_token();
    let state_file = write_state(model_root, port, &token)
        .map_err(|error| FocrError::Other(anyhow::anyhow!("resident state write: {error}")))?;
    let (queue, connections) = std::sync::mpsc::sync_channel(ACCEPT_QUEUE);
    std::thread::Builder::new()
        .name("focr-resident-accept".into())
        .spawn(move || accept_connections(&listener, &queue))
        .map_err(|error| FocrError::Other(anyhow::anyhow!("resident acceptor: {error}")))?;
    eprintln!(
        "focr resident daemon serving {} on 127.0.0.1:{port}",
        model_root.display()
    );

    let idle = idle_period();
    let mut resident: Option<ResidentEngine> = None;
    let mut deadline = Instant::now() + idle;

    loop {
        match connections.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok((stream, accepted_at)) => {
                let queue_us = u64::try_from(accepted_at.elapsed().as_micros()).unwrap_or(u64::MAX);
                // Un-poison the cooperative-shutdown flag before serving. On
                // Unix the daemon shares its spawner's process group, so a
                // Ctrl+C during a resident-served run delivers SIGINT here
                // too: the in-flight forward correctly aborts Cancelled, but
                // the process-global flag would otherwise stay set and make
                // every LATER request fail Cancelled instantly — a poisoned
                // daemon squatting on gigabytes. The abort-the-current-run
                // semantics are preserved (the flag is only cleared between
                // requests); a second Ctrl+C still hard-exits.
                crate::reset_shutdown();
                // Serve strictly serially; a second client queues here, already
                // acknowledged. Panic-isolated: this process exists to hold a
                // hydrated multi-gigabyte model across many calls, so one
                // malformed request must not cost every later caller that
                // work. `AssertUnwindSafe` is sound for `resident` because it
                // is only ever replaced wholesale (`Some(...)` after the
                // engine is fully built), never mutated in place.
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    handle_connection_with_queue(
                        stream,
                        model_root,
                        &token,
                        port,
                        &mut resident,
                        queue_us,
                    );
                }));
                if outcome.is_err() {
                    eprintln!(
                        "focr resident daemon: request panicked; connection dropped, model kept"
                    );
                }
                deadline = Instant::now() + idle;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                eprintln!("focr resident daemon idle exit");
                remove_state_if_ours(&state_file, port);
                return Ok(());
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                remove_state_if_ours(&state_file, port);
                return Ok(());
            }
        }
    }
}

/// Removes the state file only when it still describes THIS daemon.
///
/// Two cold-start invocations racing both spawn a daemon; both write the same
/// state path and the second write wins, orphaning the first. The orphan
/// serves nobody and idle-exits later — and an unconditional remove at that
/// exit would delete the SUCCESSOR's state file, making the healthy daemon
/// undiscoverable and spawning a third copy of the model. A retiring daemon
/// therefore checks that the file still names its own port.
fn remove_state_if_ours(state_file: &Path, port: u16) {
    let ours = fs::read_to_string(state_file)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|value| value.get("port")?.as_u64())
        .is_some_and(|recorded| recorded == u64::from(port));
    if ours {
        let _ = fs::remove_file(state_file);
    }
}

fn decode_overrides_from_wire(options: &Value) -> DecodeOverrides {
    let decode = options.get("decode").cloned().unwrap_or(Value::Null);
    let usize_of = |key: &str| {
        decode
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
    };
    DecodeOverrides {
        max_length: usize_of("max_length"),
        temperature: decode
            .get("temperature")
            .and_then(Value::as_f64)
            .map(|t| t as f32),
        no_repeat_ngram: usize_of("no_repeat_ngram"),
        ngram_window: usize_of("ngram_window"),
        max_page_tokens: usize_of("max_page_tokens"),
    }
}

fn preprocess_overrides_from_wire(options: &Value) -> PreprocessOverrides {
    let preprocess = options.get("preprocess").cloned().unwrap_or(Value::Null);
    let usize_of = |key: &str| {
        preprocess
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
    };
    PreprocessOverrides {
        base_size: usize_of("base_size"),
        image_size: usize_of("image_size"),
        gundam: preprocess.get("gundam").and_then(Value::as_bool),
    }
}

/// The load-resolved slice of the wire options — the rehydration fingerprint.
/// Forward-read options (`format`, `question`) are set per request instead.
fn load_fingerprint(options: &Value) -> String {
    json!({
        "decode": options.get("decode").cloned().unwrap_or(Value::Null),
        "preprocess": options.get("preprocess").cloned().unwrap_or(Value::Null),
    })
    .to_string()
}

/// Call `stop` once the client at the far end of `stream` hangs up or
/// half-closes, unless `done` comes first. A client sends nothing after its
/// request, so a read that ends the stream or fails is the client leaving; a
/// read that only times out is the [`CLIENT_WATCH_TICK`] on which `done` is
/// checked.
fn stop_when_client_leaves(stream: &TcpStream, done: &AtomicBool, stop: impl Fn()) {
    let _ = stream.set_read_timeout(Some(CLIENT_WATCH_TICK));
    let mut reader = stream;
    let mut byte = [0_u8; 1];
    while !done.load(Ordering::Acquire) {
        let gone = match reader.read(&mut byte) {
            Ok(count) => count == 0,
            Err(error) => !matches!(
                error.kind(),
                std::io::ErrorKind::WouldBlock
                    | std::io::ErrorKind::TimedOut
                    | std::io::ErrorKind::Interrupted
            ),
        };
        if gone {
            if !done.load(Ordering::Acquire) {
                stop();
            }
            return;
        }
    }
}

#[cfg(test)]
fn handle_connection(
    stream: TcpStream,
    model_root: &Path,
    token: &str,
    port: u16,
    resident: &mut Option<ResidentEngine>,
) {
    handle_connection_with_queue(stream, model_root, token, port, resident, 0);
}

fn handle_connection_with_queue(
    stream: TcpStream,
    model_root: &Path,
    token: &str,
    port: u16,
    resident: &mut Option<ResidentEngine>,
    queue_us: u64,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    // A write timeout is the daemon's survival: replies are written inline in
    // the accept loop, so one client that stops reading would otherwise park
    // this thread in `write_all` forever.
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_nodelay(true);

    // BOUNDED read, in bytes AND in time. The byte cap stops a pre-auth OOM;
    // the wall-clock deadline stops a byte-trickling peer from wedging the
    // single-threaded accept loop (the 10 s read timeout above is per SYSCALL).
    const REQUEST_DEADLINE: Duration = Duration::from_secs(30);
    let mut stream = stream;
    let deadline = Instant::now() + REQUEST_DEADLINE;
    let mut buffer: Vec<u8> = Vec::new();
    let mut chunk = [0_u8; 4096];
    let newline = loop {
        if Instant::now() >= deadline {
            return;
        }
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(count) => {
                buffer.extend_from_slice(&chunk[..count]);
                if let Some(position) = buffer.iter().position(|&byte| byte == b'\n') {
                    break position;
                }
                if buffer.len() >= MAX_REQUEST_BYTES {
                    let reply =
                        json!({ "ok": false, "kind": "request", "message": "request too large" });
                    let _ = stream.write_all(format!("{reply}\n").as_bytes());
                    return;
                }
            }
            Err(_) => return,
        }
    };
    let Ok(request) = serde_json::from_slice::<Value>(&buffer[..newline]) else {
        return;
    };

    let refuse = |stream: &mut TcpStream, kind: &str, message: &str| {
        let reply = json!({ "ok": false, "kind": kind, "message": message });
        let _ = stream.write_all(format!("{reply}\n").as_bytes());
    };

    // Token first: an unauthenticated peer learns nothing but "no".
    // Constant-time compare (XOR-fold) so a loopback peer cannot walk the
    // token off an early-exit comparison.
    let token_matches = |candidate: &str| {
        let (a, b) = (candidate.as_bytes(), token.as_bytes());
        if a.len() != b.len() {
            return false;
        }
        a.iter().zip(b).fold(0_u8, |acc, (x, y)| acc | (x ^ y)) == 0
    };
    if !request
        .get("token")
        .and_then(Value::as_str)
        .is_some_and(token_matches)
    {
        refuse(&mut stream, "auth", "bad token");
        return;
    }
    let proto = request.get("protocol").and_then(Value::as_u64);
    if !matches!(proto, Some(PROTOCOL | 8))
        || request.get("version").and_then(Value::as_str) != Some(env!("CARGO_PKG_VERSION"))
    {
        // A different binary version must not be served by this process; the
        // client falls back inline and this daemon retires so the next spawn
        // matches. Ownership-checked: the state file may already belong to a
        // successor daemon.
        refuse(&mut stream, "version", "resident daemon version mismatch");
        if let Some(state) = state_path(model_root) {
            remove_state_if_ours(&state, port);
        }
        std::process::exit(0);
    }

    // The client says which model it thinks it is talking to; a daemon keyed
    // by a colliding or stale state file must refuse rather than recognize
    // with the wrong model. Compared canonically.
    if let Some(wire_root) = request.get("model_root").and_then(Value::as_str) {
        let wire_canonical =
            fs::canonicalize(wire_root).unwrap_or_else(|_| PathBuf::from(wire_root));
        let own_canonical =
            fs::canonicalize(model_root).unwrap_or_else(|_| model_root.to_path_buf());
        if wire_canonical != own_canonical {
            refuse(
                &mut stream,
                "request",
                "resident daemon serves a different model",
            );
            return;
        }
    }

    // The daemon inherits its spawner's environment; a client whose
    // inference-steering env differs must run inline instead (env cannot be
    // re-applied to a live process at arbitrary points).
    if request.get("env").cloned().unwrap_or_else(|| json!({})) != env_fingerprint() {
        refuse(
            &mut stream,
            "env",
            "inference environment differs from the resident daemon's",
        );
        return;
    }

    // A re-pulled or re-converted artifact invalidates the resident weights.
    let stamp_now = artifact_stamp(model_root);
    if let Some(engine) = resident.as_ref()
        && engine.stamp != stamp_now
    {
        refuse(&mut stream, "stale", "model artifact changed since load");
        if let Some(state) = state_path(model_root) {
            remove_state_if_ours(&state, port);
        }
        std::process::exit(0);
    }

    let options = request.get("options").cloned().unwrap_or_else(|| json!({}));
    let fingerprint = load_fingerprint(&options);

    // Decode/preprocess overrides are resolved at MODEL LOAD, so a request
    // with different load-resolved options cannot be served by the current
    // hydration: drop it and rehydrate under the new fingerprint. (Alternating
    // fingerprints thrash the load; identical repeat runs — the whole point of
    // residency — hit the warm path.)
    if resident
        .as_ref()
        .is_some_and(|engine| engine.fingerprint != fingerprint)
    {
        *resident = None;
    }

    // Forward-read globals are (re)set on every request; load-resolved globals
    // must be in place BEFORE the engine hydrates.
    crate::native_engine::set_decode_overrides(decode_overrides_from_wire(&options));
    crate::native_engine::set_preprocess_overrides(preprocess_overrides_from_wire(&options));
    crate::native_engine::force_got_format(
        options
            .get("format")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    );
    crate::native_engine::force_got_square_pad(
        options
            .get("square_pad")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    );
    crate::native_engine::set_got_region(region_from_wire(options.get("region")));
    crate::native_engine::set_smolvlm2_question(
        options
            .get("question")
            .and_then(Value::as_str)
            .map(str::to_owned),
    );
    let include_raw_token_margins = options
        .get("include_raw_token_margins")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    crate::native_engine::set_include_raw_token_margins(include_raw_token_margins);

    let warm_model_hit = resident.is_some();
    if resident.is_none() {
        match OcrEngine::new() {
            Ok(engine) => {
                *resident = Some(ResidentEngine {
                    engine,
                    fingerprint,
                    stamp: stamp_now,
                });
            }
            Err(error) => {
                // Engine START failure (runtime build, pool install) is a
                // property of this daemon process, not of the request or the
                // model — refuse transport-shaped so the client falls back to
                // its own inline engine rather than surfacing a fatal error.
                // Model-load and recognition failures surface later, inside
                // `recognize_with_layout_model`, as real `kind:"ocr"` errors.
                refuse(
                    &mut stream,
                    "engine",
                    &format!("resident engine start failed: {error}"),
                );
                return;
            }
        }
    }
    let Some(engine) = resident.as_ref() else {
        return;
    };

    let image = PathBuf::from(request.get("image").and_then(Value::as_str).unwrap_or(""));
    if image.as_os_str().is_empty() {
        refuse(&mut stream, "request", "missing image path");
        return;
    }

    // The client shows these as its run's stages. A line that cannot be
    // written costs the client that line.
    if let Ok(client) = stream.try_clone() {
        engine
            .engine
            .set_stage_sink(Some(Box::new(move |name, budget| {
                let mut line = json!({ "kind": STAGE_KIND, "name": name });
                if let Some(budget) = budget {
                    line["budget_ms"] =
                        u64::try_from(budget.as_millis()).unwrap_or(u64::MAX).into();
                }
                let _ = (&client).write_all(format!("{line}\n").as_bytes());
            })));
    }
    // The warm model keeps a run's report and page metadata until they are
    // taken, so each request takes them, whatever its outcome: what one left
    // behind would join the next one's reply.
    let take_run_meta = || {
        (
            engine.engine.take_last_decode_report(),
            engine.engine.take_music_page_meta(),
            engine.engine.take_chart_page_meta(),
            engine.engine.take_last_raw_token_margins(),
        )
    };
    drop(take_run_meta());
    // A client that leaves mid-request stopped waiting: Ctrl+C reached it,
    // and it half-closed to wait for the page so far, or it was killed, or
    // its reply wait ran out and it is running the page inline. A decode left
    // running would take every core from that inline run and from the next
    // request, so the client leaving stops it the way Ctrl+C does (bd-toeb).
    // The watcher is joined before the reply, so it can never reach the next
    // request, which clears the flag anyway.
    let done = AtomicBool::new(false);
    let watch = stream.try_clone().ok();
    let forward_started = Instant::now();
    let outcome = std::thread::scope(|scope| {
        if let Some(watch) = &watch {
            scope.spawn(|| stop_when_client_leaves(watch, &done, crate::request_shutdown));
        }
        let outcome = engine
            .engine
            .recognize_with_layout_model(model_root, &image);
        done.store(true, Ordering::Release);
        // Wakes the watcher's read now rather than at its next tick.
        if let Some(watch) = &watch {
            let _ = watch.shutdown(std::net::Shutdown::Read);
        }
        outcome
    });
    let inference_us = u64::try_from(forward_started.elapsed().as_micros()).unwrap_or(u64::MAX);
    engine.engine.set_stage_sink(None);
    let (report, music, chart, raw_token_margins) = take_run_meta();
    crate::native_engine::set_include_raw_token_margins(false);
    match outcome {
        Ok(document) => {
            let layout: Vec<Value> = document.layout.iter().map(LayoutSpan::to_json).collect();
            let model_identity = engine.engine.loaded_model_identity();
            let selected_model = model_identity.as_ref().map_or_else(
                || model_root.to_string_lossy().into_owned(),
                |m| m.model_id.to_owned(),
            );
            let effective_deadline_ms = crate::forward_stage_budget()
                .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
            let peak_rss = crate::native_engine::memory::peak_rss_bytes();
            let visibility = RequestVisibility {
                selected_model: selected_model.clone(),
                fallback: FallbackDecision {
                    fallback_used: false,
                    requested_model: selected_model.clone(),
                    executed_model: selected_model,
                    quality_changing: false,
                    caller_consented: false,
                    reason: None,
                },
                effective_deadline_ms,
                stage_timings: StageTimings {
                    queue_us,
                    decode_us: 0,
                    layout_us: 0,
                    preprocess_us: 0,
                    inference_us,
                    page_assembly_us: 0,
                    total_us: queue_us.saturating_add(inference_us),
                },
                warm_model_hit,
                page_cache_hit: false,
                resident_bytes_after: peak_rss.unwrap_or(0),
                peak_resident_bytes: peak_rss.unwrap_or(0),
                process_peak_rss_bytes: peak_rss,
            };
            let mut reply = json!({
                "ok": true,
                "markdown": document.markdown,
                "raw": document.raw,
                "layout": layout,
                "report": report,
                "visibility": visibility,
            });
            if let Some(music) = music {
                reply["music"] = music_to_wire(&music);
            }
            if let Some(chart) = chart {
                reply["chart"] = chart_to_wire(&chart);
            }
            if let Some(model) = model_identity {
                model.merge_into(&mut reply);
            }
            if include_raw_token_margins && let Some(margins) = raw_token_margins {
                reply["raw_min_logit_margin_milli"] = margins.raw_min_logit_margin_milli.into();
                reply["raw_mean_logit_margin_milli"] = margins.raw_mean_logit_margin_milli.into();
                reply["raw_token_margins"] = json!(margins);
            }
            let _ = stream.write_all(format!("{reply}\n").as_bytes());
            let _ = stream.flush();
        }
        Err(error) => {
            let reply = json!({
                "ok": false,
                "kind": "ocr",
                "exit_code": error.exit_code(),
                "message": wire_message(&error),
            });
            let _ = stream.write_all(format!("{reply}\n").as_bytes());
        }
    }
}

// ------------------------------------------------ multi-model LRU + Unix socket (PROTOCOL = 9)

/// Startup configuration for [`run_daemon_with_config`].
#[derive(Debug, Clone)]
pub struct ResidentDaemonConfig {
    /// Default model artifact root (required in loopback TCP mode; optional in
    /// multi-model `--unix-socket` mode where each request carries `model_root`).
    pub default_model_root: Option<PathBuf>,
    /// Optional Unix domain socket path (`0600` permissions) for sandboxes
    /// without loopback TCP.
    pub unix_socket: Option<PathBuf>,
    /// Maximum number of hydrated models held simultaneously in the daemon's
    /// bounded LRU cache (defaults to `1`, e.g. `3` for `got-ocr2` + `onechart`
    /// + `smolvlm2`).
    pub max_resident_models: usize,
    /// Optional hard ceiling on total resident model bytes held simultaneously
    /// in the Unix-socket daemon LRU cache (`None` = count-only cap).
    pub max_resident_bytes: Option<u64>,
}

/// Run the resident daemon according to `config`.
///
/// When `config.unix_socket` is `Some`, binds a `0600` Unix domain socket
/// serving `PROTOCOL = 9` multi-model LRU requests (`"op": "ocr"` and
/// `"op": "ocr_regions_batch"`). Otherwise runs the classic loopback TCP daemon
/// against `config.default_model_root`.
///
/// # Errors
/// Fails on invalid configuration, bind errors, or state-file setup errors.
pub fn run_daemon_with_config(config: ResidentDaemonConfig) -> FocrResult<()> {
    if config.max_resident_models == 0 {
        return Err(FocrError::Usage(
            "--max-resident-models must be at least 1".into(),
        ));
    }
    if config.max_resident_bytes == Some(0) {
        return Err(FocrError::Usage(
            "--max-resident-bytes must be at least 1".into(),
        ));
    }
    #[cfg(unix)]
    if let Some(socket_path) = config.unix_socket {
        let shutdown = Arc::new(AtomicBool::new(false));
        let backend = Arc::new(LiveOcrBackend);
        let _ = serve_unix_socket_with_limits(
            &socket_path,
            config.default_model_root.as_deref(),
            config.max_resident_models,
            config.max_resident_bytes,
            idle_period(),
            shutdown,
            backend,
        )?;
        return Ok(());
    }
    #[cfg(not(unix))]
    if config.unix_socket.is_some() {
        return Err(FocrError::Usage(
            "--unix-socket is only supported on Unix platforms".into(),
        ));
    }
    let model_root = config.default_model_root.ok_or_else(|| {
        FocrError::Usage("--model-root is required when --unix-socket is not provided".into())
    })?;
    run_daemon(&model_root)
}

/// Pure-Rust RFC 4648 standard Base64 encoder for in-memory PNG/JPEG transport
/// over `PROTOCOL = 9`.
#[must_use]
pub fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for &[a, b, c] in chunks {
        let n = (u32::from(a) << 16) | (u32::from(b) << 8) | u32::from(c);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
    }
    match rem {
        [a] => {
            let n = u32::from(*a) << 16;
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push('=');
            out.push('=');
        }
        [a, b] => {
            let n = (u32::from(*a) << 16) | (u32::from(*b) << 8);
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// Pure-Rust RFC 4648 standard Base64 decoder (ignores ASCII whitespace).
///
/// # Errors
/// Returns [`FocrError::InputDecode`] on malformed characters or length.
pub fn decode_base64(input: &str) -> FocrResult<Vec<u8>> {
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(4) {
        return Err(FocrError::InputDecode(
            "invalid base64 payload length".into(),
        ));
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    let (quads, _) = clean.as_chunks::<4>();
    for (idx, &[c0, c1, c2, c3]) in quads.iter().enumerate() {
        let is_last = idx + 1 == quads.len();
        let v0 = val(c0).ok_or_else(|| FocrError::InputDecode("invalid base64 byte".into()))?;
        let v1 = val(c1).ok_or_else(|| FocrError::InputDecode("invalid base64 byte".into()))?;
        if c2 == b'=' && c3 == b'=' && is_last {
            out.push((v0 << 2) | (v1 >> 4));
        } else if c3 == b'=' && is_last {
            let v2 = val(c2).ok_or_else(|| FocrError::InputDecode("invalid base64 byte".into()))?;
            out.push((v0 << 2) | (v1 >> 4));
            out.push((v1 << 4) | (v2 >> 2));
        } else {
            let v2 = val(c2).ok_or_else(|| FocrError::InputDecode("invalid base64 byte".into()))?;
            let v3 = val(c3).ok_or_else(|| FocrError::InputDecode("invalid base64 byte".into()))?;
            out.push((v0 << 2) | (v1 >> 4));
            out.push((v1 << 4) | (v2 >> 2));
            out.push((v2 << 6) | v3);
        }
    }
    Ok(out)
}

/// Crop a validated `[x1, y1, x2, y2]` pixel region from `img` in memory.
///
/// # Errors
/// Returns [`FocrError::Usage`] if `x1 >= x2`, `y1 >= y2`, or the box exceeds
/// the decoded image bounds.
pub fn crop_region_image(
    img: &image::DynamicImage,
    bbox: [u32; 4],
) -> FocrResult<image::DynamicImage> {
    use image::GenericImageView;
    let (w, h) = img.dimensions();
    let [x1, y1, x2, y2] = bbox;
    if x1 >= x2 || y1 >= y2 || x2 > w || y2 > h {
        return Err(FocrError::Usage(format!(
            "invalid region bbox [{x1}, {y1}, {x2}, {y2}] for {w}x{h} image"
        )));
    }
    Ok(img.crop_imm(x1, y1, x2 - x1, y2 - y1))
}

/// Cache accounting snapshot for [`ResidentModelCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResidentCacheStats {
    pub loads: u64,
    pub warm_hits: u64,
    pub evictions: u64,
    pub refusals: u64,
    pub resident_count: usize,
    pub max_resident_models: usize,
    pub resident_bytes: u64,
    pub peak_resident_bytes: u64,
    pub max_resident_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ResidentModelKey {
    canonical_model_root: PathBuf,
    fingerprint: String,
}

struct CachedModelEntry<H> {
    handle: H,
    stamp: (u64, u64),
    bytes: u64,
    last_used_seq: u64,
}

/// Bounded LRU cache of hydrated resident model handles shared by one daemon
/// process (enforcing `--max-resident-models N` and optional `--max-resident-bytes B`).
pub struct ResidentModelCache<H> {
    max_models: usize,
    max_bytes: Option<u64>,
    seq: u64,
    entries: BTreeMap<ResidentModelKey, CachedModelEntry<H>>,
    loads: u64,
    warm_hits: u64,
    evictions: u64,
    refusals: u64,
    peak_resident_bytes: u64,
}

impl<H> ResidentModelCache<H> {
    /// Construct a bounded LRU cache holding at most `max_models.max(1)` models.
    #[must_use]
    pub fn new(max_models: usize) -> Self {
        Self::with_limits(max_models, None)
    }

    /// Construct a bounded LRU cache enforcing both a model count ceiling
    /// (`max_models.max(1)`) and an optional resident byte ceiling (`max_bytes`).
    #[must_use]
    pub fn with_limits(max_models: usize, max_bytes: Option<u64>) -> Self {
        Self {
            max_models: max_models.max(1),
            max_bytes: max_bytes.map(|cap| cap.max(1)),
            seq: 0,
            entries: BTreeMap::new(),
            loads: 0,
            warm_hits: 0,
            evictions: 0,
            refusals: 0,
            peak_resident_bytes: 0,
        }
    }

    /// Total tracked resident bytes across all currently cached handles.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.entries
            .values()
            .map(|entry| entry.bytes)
            .fold(0u64, u64::saturating_add)
    }

    /// Snapshot of cumulative loads, warm hits, evictions, refusals, and residency.
    #[must_use]
    pub fn stats(&self) -> ResidentCacheStats {
        ResidentCacheStats {
            loads: self.loads,
            warm_hits: self.warm_hits,
            evictions: self.evictions,
            refusals: self.refusals,
            resident_count: self.entries.len(),
            max_resident_models: self.max_models,
            resident_bytes: self.resident_bytes(),
            peak_resident_bytes: self.peak_resident_bytes,
            max_resident_bytes: self.max_bytes,
        }
    }

    /// Retrieve an already-hydrated handle for `(model_root, fingerprint)` if
    /// its artifact stamp still matches, or hydrate via `loader` (evicting the
    /// least-recently-used handles to respect model count and byte caps).
    ///
    /// Returns `(&H, warm_hit)`.
    ///
    /// # Errors
    /// Propagates errors from `loader`, or returns [`FocrError::Timeout`] if a
    /// single model's estimated bytes exceed `max_resident_bytes`.
    pub fn get_or_load(
        &mut self,
        model_root: &Path,
        fingerprint: &str,
        loader: impl FnOnce(&Path) -> FocrResult<H>,
    ) -> FocrResult<(&H, bool)> {
        let estimated_bytes = artifact_size_bytes(model_root);
        self.get_or_load_with_bytes(model_root, fingerprint, estimated_bytes, loader)
    }

    /// Byte-accounted twin of [`Self::get_or_load`]: refuses immediately without
    /// evicting warm handles if `estimated_bytes` alone exceeds `max_bytes`, and
    /// otherwise evicts LRU entries before hydrating the incoming handle.
    ///
    /// # Errors
    /// Returns [`FocrError::Timeout`] on byte-cap refusal or propagates `loader` errors.
    pub fn get_or_load_with_bytes(
        &mut self,
        model_root: &Path,
        fingerprint: &str,
        estimated_bytes: u64,
        loader: impl FnOnce(&Path) -> FocrResult<H>,
    ) -> FocrResult<(&H, bool)> {
        let canonical_model_root =
            fs::canonicalize(model_root).unwrap_or_else(|_| model_root.to_path_buf());
        let stamp = artifact_stamp(&canonical_model_root);
        let key = ResidentModelKey {
            canonical_model_root: canonical_model_root.clone(),
            fingerprint: fingerprint.to_owned(),
        };

        let stale = self
            .entries
            .get(&key)
            .is_some_and(|entry| entry.stamp != stamp);
        if stale {
            self.entries.remove(&key);
            self.evictions = self.evictions.saturating_add(1);
        }

        if self.entries.contains_key(&key) {
            self.seq = self.seq.saturating_add(1);
            self.warm_hits = self.warm_hits.saturating_add(1);
            let entry = self
                .entries
                .get_mut(&key)
                .expect("checked contains_key above");
            entry.last_used_seq = self.seq;
            return Ok((&entry.handle, true));
        }

        if let Some(cap) = self.max_bytes
            && estimated_bytes > cap
        {
            self.refusals = self.refusals.saturating_add(1);
            return Err(FocrError::Timeout(format!(
                "resident daemon residency budget exceeded: model {} requires {} bytes > max_resident_bytes {} bytes",
                canonical_model_root.display(),
                estimated_bytes,
                cap
            )));
        }

        while self.entries.len() >= self.max_models
            || self
                .max_bytes
                .is_some_and(|cap| self.resident_bytes().saturating_add(estimated_bytes) > cap)
        {
            let victim = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used_seq)
                .map(|(k, _)| k.clone());
            let Some(victim) = victim else {
                break;
            };
            self.entries.remove(&victim);
            self.evictions = self.evictions.saturating_add(1);
        }

        let handle = loader(&canonical_model_root)?;
        self.seq = self.seq.saturating_add(1);
        self.loads = self.loads.saturating_add(1);
        self.entries.insert(
            key.clone(),
            CachedModelEntry {
                handle,
                stamp,
                bytes: estimated_bytes,
                last_used_seq: self.seq,
            },
        );
        let now_bytes = self.resident_bytes();
        if now_bytes > self.peak_resident_bytes {
            self.peak_resident_bytes = now_bytes;
        }
        let entry = self.entries.get(&key).expect("just inserted");
        Ok((&entry.handle, false))
    }
}

/// Pluggable execution backend for the multi-model Unix-socket daemon.
pub trait ResidentWorkerBackend: Send + Sync {
    type Handle: Send;

    /// Hydrate one model handle for `model_root`.
    ///
    /// # Errors
    /// Propagates engine/model load errors.
    fn hydrate(&self, model_root: &Path) -> FocrResult<Self::Handle>;

    /// Recognize one decoded image with `handle`.
    ///
    /// # Errors
    /// Propagates inference errors.
    fn recognize_image(
        &self,
        handle: &Self::Handle,
        model_root: &Path,
        img: image::DynamicImage,
    ) -> FocrResult<RecognizedDocument>;

    /// Recognize a batch of pre-cropped in-memory regions with `handle`.
    ///
    /// # Errors
    /// Propagates batched inference errors.
    fn recognize_regions_batch(
        &self,
        handle: &Self::Handle,
        model_root: &Path,
        crops: Vec<image::DynamicImage>,
    ) -> FocrResult<Vec<RecognizedDocument>>;

    /// Stable model identifier for wire responses.
    fn model_id(&self, handle: &Self::Handle, model_root: &Path) -> String;

    /// Estimated resident memory footprint (bytes) for byte-capped LRU admission.
    fn estimate_resident_bytes(&self, model_root: &Path) -> u64 {
        artifact_size_bytes(model_root)
    }

    /// Optional opt-in raw token margin summary for the last single-image call.
    fn take_last_raw_token_margins(&self, _handle: &Self::Handle) -> Option<RawTokenMarginSummary> {
        None
    }

    /// Optional opt-in per-region raw token margin summaries for the last batch call.
    fn take_batch_raw_token_margins(
        &self,
        _handle: &Self::Handle,
    ) -> Vec<Option<RawTokenMarginSummary>> {
        Vec::new()
    }
}

/// Live production backend backed by [`OcrEngine`] (sharing one global kernel
/// pool across all cached resident models and routing dense region batches
/// through `got::recognize_batch` / `smolvlm2::recognize_batch` / `onechart::recognize_batch`).
pub struct LiveOcrBackend;

impl ResidentWorkerBackend for LiveOcrBackend {
    type Handle = OcrEngine;

    fn hydrate(&self, _model_root: &Path) -> FocrResult<Self::Handle> {
        OcrEngine::new()
    }

    fn recognize_image(
        &self,
        handle: &Self::Handle,
        model_root: &Path,
        img: image::DynamicImage,
    ) -> FocrResult<RecognizedDocument> {
        let mut docs = handle.recognize_images_batch_with_model(model_root, vec![img])?;
        docs.pop()
            .ok_or_else(|| FocrError::Other(anyhow::anyhow!("empty single-image batch result")))
    }

    fn recognize_regions_batch(
        &self,
        handle: &Self::Handle,
        model_root: &Path,
        crops: Vec<image::DynamicImage>,
    ) -> FocrResult<Vec<RecognizedDocument>> {
        handle.recognize_images_batch_with_model(model_root, crops)
    }

    fn model_id(&self, handle: &Self::Handle, model_root: &Path) -> String {
        handle.loaded_model_identity().map_or_else(
            || model_root.to_string_lossy().into_owned(),
            |m| m.model_id.to_owned(),
        )
    }

    fn take_last_raw_token_margins(&self, handle: &Self::Handle) -> Option<RawTokenMarginSummary> {
        handle.take_last_raw_token_margins()
    }

    fn take_batch_raw_token_margins(
        &self,
        handle: &Self::Handle,
    ) -> Vec<Option<RawTokenMarginSummary>> {
        handle.take_batch_raw_token_margins()
    }
}

/// One region result returned by `"op": "ocr_regions_batch"`.
#[derive(Debug, Clone)]
pub struct RegionBatchItem {
    pub index: usize,
    pub bbox: [u32; 4],
    pub document: RecognizedDocument,
    pub raw_token_margins: Option<RawTokenMarginSummary>,
}

/// Structured client reply for `"op": "ocr_regions_batch"`.
#[derive(Debug, Clone)]
pub struct RegionBatchReply {
    pub model_id: String,
    pub warm_model_hit: bool,
    pub resident_models: usize,
    pub resident_bytes: u64,
    pub peak_resident_bytes: u64,
    pub cache_loads: u64,
    pub cache_warm_hits: u64,
    pub cache_evictions: u64,
    pub cache_refusals: u64,
    pub regions: Vec<RegionBatchItem>,
}

/// Structured client reply for single-image Unix-socket `"op": "ocr"`.
#[derive(Debug, Clone)]
pub struct UnixOcrReply {
    pub document: RecognizedDocument,
    pub model_id: String,
    pub warm_model_hit: bool,
    pub resident_models: usize,
    pub resident_bytes: u64,
    pub peak_resident_bytes: u64,
    pub cache_loads: u64,
    pub cache_warm_hits: u64,
    pub cache_evictions: u64,
    pub cache_refusals: u64,
    pub raw_token_margins: Option<RawTokenMarginSummary>,
}

#[cfg(unix)]
fn parse_regions_wire(value: Option<&Value>) -> FocrResult<Vec<[u32; 4]>> {
    let arr = value
        .and_then(Value::as_array)
        .ok_or_else(|| FocrError::Usage("ocr_regions_batch requires a `regions` array".into()))?;
    if arr.is_empty() {
        return Err(FocrError::Usage(
            "ocr_regions_batch `regions` array must not be empty".into(),
        ));
    }
    let mut regions = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let coords = item.as_array().ok_or_else(|| {
            FocrError::Usage(format!(
                "region[{idx}] must be a 4-element [x1,y1,x2,y2] array"
            ))
        })?;
        if coords.len() != 4 {
            return Err(FocrError::Usage(format!(
                "region[{idx}] must have 4 coordinates, got {}",
                coords.len()
            )));
        }
        let mut bbox = [0u32; 4];
        for (slot, val) in bbox.iter_mut().zip(coords.iter()) {
            let v = val.as_u64().ok_or_else(|| {
                FocrError::Usage(format!(
                    "region[{idx}] coordinate must be a non-negative integer"
                ))
            })?;
            *slot = u32::try_from(v).map_err(|_| {
                FocrError::Usage(format!("region[{idx}] coordinate exceeds u32: {v}"))
            })?;
        }
        regions.push(bbox);
    }
    Ok(regions)
}

#[cfg(unix)]
fn load_request_image(request: &Value) -> FocrResult<image::DynamicImage> {
    if let Some(b64) = request.get("image_b64").and_then(Value::as_str) {
        let raw = decode_base64(b64)?;
        return crate::preprocess::decode_bytes(&raw);
    }
    if let Some(path) = request.get("image").and_then(Value::as_str)
        && !path.is_empty()
    {
        return crate::preprocess::decode_path(Path::new(path));
    }
    Err(FocrError::Usage(
        "request requires either `image_b64` or `image` path".into(),
    ))
}

#[cfg(unix)]
fn handle_unix_connection<B: ResidentWorkerBackend>(
    mut stream: std::os::unix::net::UnixStream,
    default_model_root: Option<&Path>,
    cache: &mut ResidentModelCache<B::Handle>,
    backend: &B,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));

    let mut buffer = Vec::new();
    let mut chunk = [0_u8; 8192];
    let newline = loop {
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(count) => {
                buffer.extend_from_slice(&chunk[..count]);
                if let Some(pos) = buffer.iter().position(|&b| b == b'\n') {
                    break pos;
                }
                if buffer.len() >= MAX_UNIX_REQUEST_BYTES {
                    let reply = json!({
                        "ok": false,
                        "kind": "request",
                        "message": "unix request exceeds 32 MiB limit",
                    });
                    let _ = stream.write_all(format!("{reply}\n").as_bytes());
                    return;
                }
            }
            Err(_) => return,
        }
    };
    let Ok(request) = serde_json::from_slice::<Value>(&buffer[..newline]) else {
        let reply = json!({ "ok": false, "kind": "request", "message": "malformed json" });
        let _ = stream.write_all(format!("{reply}\n").as_bytes());
        return;
    };

    let write_ocr_err = |stream: &mut std::os::unix::net::UnixStream, error: &FocrError| {
        let reply = json!({
            "ok": false,
            "kind": "ocr",
            "exit_code": error.exit_code(),
            "message": wire_message(error),
        });
        let _ = stream.write_all(format!("{reply}\n").as_bytes());
        let _ = stream.flush();
    };

    let proto = request.get("protocol").and_then(Value::as_u64);
    if !matches!(proto, Some(PROTOCOL | 8))
        || request.get("version").and_then(Value::as_str) != Some(env!("CARGO_PKG_VERSION"))
    {
        let reply =
            json!({ "ok": false, "kind": "version", "message": "protocol or version mismatch" });
        let _ = stream.write_all(format!("{reply}\n").as_bytes());
        return;
    }

    let model_root = if let Some(model_root_str) = request.get("model_root").and_then(Value::as_str)
        && !model_root_str.is_empty()
    {
        PathBuf::from(model_root_str)
    } else if let Some(default_root) = default_model_root {
        default_root.to_path_buf()
    } else {
        let reply = json!({ "ok": false, "kind": "request", "message": "missing model_root" });
        let _ = stream.write_all(format!("{reply}\n").as_bytes());
        return;
    };
    let options = request.get("options").cloned().unwrap_or_else(|| json!({}));
    let fingerprint = load_fingerprint(&options);

    crate::native_engine::set_decode_overrides(decode_overrides_from_wire(&options));
    crate::native_engine::set_preprocess_overrides(preprocess_overrides_from_wire(&options));
    crate::native_engine::force_got_format(
        options
            .get("format")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    );
    crate::native_engine::force_got_square_pad(
        options
            .get("square_pad")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    );
    crate::native_engine::set_got_region(region_from_wire(options.get("region")));
    crate::native_engine::set_smolvlm2_question(
        options
            .get("question")
            .and_then(Value::as_str)
            .map(str::to_owned),
    );
    let include_raw_token_margins = options
        .get("include_raw_token_margins")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    crate::native_engine::set_include_raw_token_margins(include_raw_token_margins);

    let img = match load_request_image(&request) {
        Ok(img) => img,
        Err(err) => {
            crate::native_engine::set_include_raw_token_margins(false);
            write_ocr_err(&mut stream, &err);
            return;
        }
    };

    let op = request.get("op").and_then(Value::as_str).unwrap_or("ocr");

    match op {
        "ocr" => {
            let estimated_bytes = backend.estimate_resident_bytes(&model_root);
            let outcome = cache
                .get_or_load_with_bytes(&model_root, &fingerprint, estimated_bytes, |root| {
                    backend.hydrate(root)
                })
                .and_then(|(handle, warm_hit)| {
                    let doc = backend.recognize_image(handle, &model_root, img)?;
                    let model_id = backend.model_id(handle, &model_root);
                    let margins = include_raw_token_margins
                        .then(|| backend.take_last_raw_token_margins(handle))
                        .flatten();
                    Ok((doc, model_id, warm_hit, margins))
                });
            crate::native_engine::set_include_raw_token_margins(false);
            let stats = cache.stats();
            match outcome {
                Ok((doc, model_id, warm_hit, margins)) => {
                    let layout: Vec<Value> = doc.layout.iter().map(LayoutSpan::to_json).collect();
                    let mut reply = json!({
                        "ok": true,
                        "protocol": PROTOCOL,
                        "op": "ocr",
                        "model_id": model_id,
                        "model_root": model_root.to_string_lossy(),
                        "warm_model_hit": warm_hit,
                        "resident_models": stats.resident_count,
                        "cache_stats": {
                            "loads": stats.loads,
                            "warm_hits": stats.warm_hits,
                            "evictions": stats.evictions,
                            "refusals": stats.refusals,
                            "max_resident_models": stats.max_resident_models,
                            "resident_bytes": stats.resident_bytes,
                            "peak_resident_bytes": stats.peak_resident_bytes,
                            "max_resident_bytes": stats.max_resident_bytes,
                        },
                        "markdown": doc.markdown,
                        "raw": doc.raw,
                        "layout": layout,
                    });
                    if let Some(m) = margins {
                        reply["raw_min_logit_margin_milli"] = m.raw_min_logit_margin_milli.into();
                        reply["raw_mean_logit_margin_milli"] = m.raw_mean_logit_margin_milli.into();
                        reply["raw_token_margins"] = json!(m);
                    }
                    let _ = stream.write_all(format!("{reply}\n").as_bytes());
                    let _ = stream.flush();
                }
                Err(err) => write_ocr_err(&mut stream, &err),
            }
        }
        "ocr_regions_batch" => {
            let bboxes = match parse_regions_wire(request.get("regions")) {
                Ok(b) => b,
                Err(err) => {
                    crate::native_engine::set_include_raw_token_margins(false);
                    write_ocr_err(&mut stream, &err);
                    return;
                }
            };
            let mut crops = Vec::with_capacity(bboxes.len());
            for &bbox in &bboxes {
                match crop_region_image(&img, bbox) {
                    Ok(crop) => crops.push(crop),
                    Err(err) => {
                        crate::native_engine::set_include_raw_token_margins(false);
                        write_ocr_err(&mut stream, &err);
                        return;
                    }
                }
            }
            let estimated_bytes = backend.estimate_resident_bytes(&model_root);
            let outcome = cache
                .get_or_load_with_bytes(&model_root, &fingerprint, estimated_bytes, |root| {
                    backend.hydrate(root)
                })
                .and_then(|(handle, warm_hit)| {
                    let docs = backend.recognize_regions_batch(handle, &model_root, crops)?;
                    let model_id = backend.model_id(handle, &model_root);
                    let batch_margins = if include_raw_token_margins {
                        backend.take_batch_raw_token_margins(handle)
                    } else {
                        Vec::new()
                    };
                    Ok((docs, model_id, warm_hit, batch_margins))
                });
            crate::native_engine::set_include_raw_token_margins(false);
            let stats = cache.stats();
            match outcome {
                Ok((docs, model_id, warm_hit, batch_margins)) => {
                    let regions_json: Vec<Value> = docs
                        .into_iter()
                        .zip(bboxes)
                        .enumerate()
                        .map(|(index, (doc, bbox))| {
                            let layout: Vec<Value> =
                                doc.layout.iter().map(LayoutSpan::to_json).collect();
                            let mut entry = json!({
                                "index": index,
                                "bbox": bbox,
                                "markdown": doc.markdown,
                                "raw": doc.raw,
                                "layout": layout,
                            });
                            if let Some(Some(m)) = batch_margins.get(index) {
                                entry["raw_min_logit_margin_milli"] =
                                    m.raw_min_logit_margin_milli.into();
                                entry["raw_mean_logit_margin_milli"] =
                                    m.raw_mean_logit_margin_milli.into();
                                entry["raw_token_margins"] = json!(m);
                            }
                            entry
                        })
                        .collect();
                    let reply = json!({
                        "ok": true,
                        "protocol": PROTOCOL,
                        "op": "ocr_regions_batch",
                        "model_id": model_id,
                        "model_root": model_root.to_string_lossy(),
                        "warm_model_hit": warm_hit,
                        "resident_models": stats.resident_count,
                        "cache_stats": {
                            "loads": stats.loads,
                            "warm_hits": stats.warm_hits,
                            "evictions": stats.evictions,
                            "refusals": stats.refusals,
                            "max_resident_models": stats.max_resident_models,
                            "resident_bytes": stats.resident_bytes,
                            "peak_resident_bytes": stats.peak_resident_bytes,
                            "max_resident_bytes": stats.max_resident_bytes,
                        },
                        "regions": regions_json,
                    });
                    let _ = stream.write_all(format!("{reply}\n").as_bytes());
                    let _ = stream.flush();
                }
                Err(err) => write_ocr_err(&mut stream, &err),
            }
        }
        other => {
            let reply = json!({
                "ok": false,
                "kind": "request",
                "message": format!("unsupported op: {other}"),
            });
            let _ = stream.write_all(format!("{reply}\n").as_bytes());
        }
    }
}

/// Bind a `0600` Unix domain socket at `socket_path` and serve `PROTOCOL = 9`
/// multi-model LRU requests (`"op": "ocr"` and `"op": "ocr_regions_batch"`)
/// until `idle` elapses without a request or `shutdown` becomes `true`.
///
/// # Errors
/// Returns bind or socket-permission errors.
#[cfg(unix)]
pub fn serve_unix_socket_with_backend<B: ResidentWorkerBackend>(
    socket_path: &Path,
    default_model_root: Option<&Path>,
    max_resident_models: usize,
    idle: Duration,
    shutdown: Arc<AtomicBool>,
    backend: Arc<B>,
) -> FocrResult<ResidentCacheStats> {
    serve_unix_socket_with_limits(
        socket_path,
        default_model_root,
        max_resident_models,
        None,
        idle,
        shutdown,
        backend,
    )
}

/// Bind a `0600` Unix domain socket at `socket_path` and serve `PROTOCOL = 9`
/// multi-model LRU requests enforcing BOTH `max_resident_models` and optional
/// `max_resident_bytes` until `idle` elapses or `shutdown` becomes `true`.
///
/// # Errors
/// Returns bind or socket-permission errors.
#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
pub fn serve_unix_socket_with_limits<B: ResidentWorkerBackend>(
    socket_path: &Path,
    default_model_root: Option<&Path>,
    max_resident_models: usize,
    max_resident_bytes: Option<u64>,
    idle: Duration,
    shutdown: Arc<AtomicBool>,
    backend: Arc<B>,
) -> FocrResult<ResidentCacheStats> {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixListener;

    if let Some(parent) = socket_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| FocrError::Other(anyhow::anyhow!("unix socket dir: {e}")))?;
    }
    let listener = UnixListener::bind(socket_path)
        .map_err(|e| FocrError::Other(anyhow::anyhow!("unix socket bind: {e}")))?;
    fs::set_permissions(socket_path, fs::Permissions::from_mode(0o600))
        .map_err(|e| FocrError::Other(anyhow::anyhow!("unix socket chmod 0600: {e}")))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| FocrError::Other(anyhow::anyhow!("unix socket nonblocking: {e}")))?;

    let mut cache: ResidentModelCache<B::Handle> =
        ResidentModelCache::with_limits(max_resident_models, max_resident_bytes);
    let mut deadline = Instant::now() + idle;

    loop {
        if shutdown.load(Ordering::Acquire) || Instant::now() >= deadline {
            return Ok(cache.stats());
        }
        match listener.accept() {
            Ok((stream, _addr)) => {
                crate::reset_shutdown();
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    handle_unix_connection(
                        stream,
                        default_model_root,
                        &mut cache,
                        backend.as_ref(),
                    );
                }));
                if outcome.is_err() {
                    eprintln!(
                        "focr resident unix daemon: request panicked; connection dropped, cache kept"
                    );
                }
                deadline = Instant::now() + idle;
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(err) => {
                return Err(FocrError::Other(anyhow::anyhow!(
                    "unix socket accept error: {err}"
                )));
            }
        }
    }
}

#[cfg(unix)]
fn unix_roundtrip(socket_path: &Path, request: &Value) -> FocrResult<Value> {
    use std::os::unix::net::UnixStream;
    let mut stream = UnixStream::connect(socket_path)
        .map_err(|e| FocrError::Other(anyhow::anyhow!("unix connect: {e}")))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .map_err(|e| FocrError::Other(anyhow::anyhow!("unix read timeout: {e}")))?;
    stream
        .write_all(format!("{request}\n").as_bytes())
        .and_then(|()| stream.flush())
        .map_err(|e| FocrError::Other(anyhow::anyhow!("unix write: {e}")))?;

    let mut line = Vec::new();
    let mut buf = [0_u8; 8192];
    loop {
        let count = stream
            .read(&mut buf)
            .map_err(|e| FocrError::Other(anyhow::anyhow!("unix read: {e}")))?;
        if count == 0 {
            break;
        }
        line.extend_from_slice(&buf[..count]);
        if let Some(pos) = line.iter().position(|&b| b == b'\n') {
            line.truncate(pos);
            break;
        }
        if line.len() >= MAX_REPLY_BYTES {
            return Err(FocrError::Other(anyhow::anyhow!(
                "unix daemon reply exceeded {MAX_REPLY_BYTES} bytes"
            )));
        }
    }
    let reply: Value = serde_json::from_slice(&line)
        .map_err(|e| FocrError::Other(anyhow::anyhow!("unix reply json: {e}")))?;
    if reply.get("ok").and_then(Value::as_bool) != Some(true) {
        let code = reply
            .get("exit_code")
            .and_then(Value::as_i64)
            .and_then(|c| i32::try_from(c).ok())
            .unwrap_or(crate::error::EXIT_GENERIC);
        let msg = reply
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("unix resident daemon error")
            .to_owned();
        return Err(wire_error(code, msg));
    }
    Ok(reply)
}

/// Send a single-image `"op": "ocr"` request with inline image bytes over a
/// `0600` Unix domain socket (`PROTOCOL = 9`).
///
/// # Errors
/// Propagates socket or OCR errors.
#[cfg(unix)]
pub fn try_recognize_unix(
    socket_path: &Path,
    model_root: &Path,
    image_bytes: &[u8],
    options: Value,
) -> FocrResult<UnixOcrReply> {
    let request = json!({
        "protocol": PROTOCOL,
        "op": "ocr",
        "version": env!("CARGO_PKG_VERSION"),
        "model_root": model_root.to_string_lossy(),
        "image_b64": encode_base64(image_bytes),
        "options": options,
    });
    let reply = unix_roundtrip(socket_path, &request)?;
    let layout = reply
        .get("layout")
        .and_then(Value::as_array)
        .map(|spans| spans.iter().filter_map(LayoutSpan::from_json).collect())
        .unwrap_or_default();
    let stats = reply.get("cache_stats").cloned().unwrap_or(Value::Null);
    Ok(UnixOcrReply {
        document: RecognizedDocument {
            markdown: reply
                .get("markdown")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            raw: reply
                .get("raw")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            layout,
        },
        model_id: reply
            .get("model_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        warm_model_hit: reply
            .get("warm_model_hit")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        resident_models: reply
            .get("resident_models")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0),
        resident_bytes: stats
            .get("resident_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        peak_resident_bytes: stats
            .get("peak_resident_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_loads: stats.get("loads").and_then(Value::as_u64).unwrap_or(0),
        cache_warm_hits: stats.get("warm_hits").and_then(Value::as_u64).unwrap_or(0),
        cache_evictions: stats.get("evictions").and_then(Value::as_u64).unwrap_or(0),
        cache_refusals: stats.get("refusals").and_then(Value::as_u64).unwrap_or(0),
        raw_token_margins: reply
            .get("raw_token_margins")
            .and_then(|v| RawTokenMarginSummary::deserialize(v).ok()),
    })
}

/// Send an `"op": "ocr_regions_batch"` request with inline image bytes and
/// pixel bounding boxes `[[x1, y1, x2, y2], ...]` over a `0600` Unix domain
/// socket (`PROTOCOL = 9`).
///
/// # Errors
/// Propagates socket, region-validation, or OCR errors.
#[cfg(unix)]
pub fn try_recognize_regions_batch_unix(
    socket_path: &Path,
    model_root: &Path,
    image_bytes: &[u8],
    regions: &[[u32; 4]],
    options: Value,
) -> FocrResult<RegionBatchReply> {
    let request = json!({
        "protocol": PROTOCOL,
        "op": "ocr_regions_batch",
        "version": env!("CARGO_PKG_VERSION"),
        "model_root": model_root.to_string_lossy(),
        "image_b64": encode_base64(image_bytes),
        "regions": regions,
        "options": options,
    });
    let reply = unix_roundtrip(socket_path, &request)?;
    let stats = reply.get("cache_stats").cloned().unwrap_or(Value::Null);
    let items = reply
        .get("regions")
        .and_then(Value::as_array)
        .ok_or_else(|| FocrError::Other(anyhow::anyhow!("missing regions array in batch reply")))?;
    let mut parsed_regions = Vec::with_capacity(items.len());
    for (fallback_idx, item) in items.iter().enumerate() {
        let index = item
            .get("index")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(fallback_idx);
        let bbox_arr = item.get("bbox").and_then(Value::as_array);
        let bbox = match bbox_arr {
            Some(arr) if arr.len() == 4 => [
                arr[0]
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(0),
                arr[1]
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(0),
                arr[2]
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(0),
                arr[3]
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(0),
            ],
            _ => [0, 0, 0, 0],
        };
        let layout = item
            .get("layout")
            .and_then(Value::as_array)
            .map(|spans| spans.iter().filter_map(LayoutSpan::from_json).collect())
            .unwrap_or_default();
        let raw_token_margins = item
            .get("raw_token_margins")
            .and_then(|v| RawTokenMarginSummary::deserialize(v).ok());
        parsed_regions.push(RegionBatchItem {
            index,
            bbox,
            document: RecognizedDocument {
                markdown: item
                    .get("markdown")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                raw: item
                    .get("raw")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                layout,
            },
            raw_token_margins,
        });
    }
    Ok(RegionBatchReply {
        model_id: reply
            .get("model_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        warm_model_hit: reply
            .get("warm_model_hit")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        resident_models: reply
            .get("resident_models")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0),
        resident_bytes: stats
            .get("resident_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        peak_resident_bytes: stats
            .get("peak_resident_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_loads: stats.get("loads").and_then(Value::as_u64).unwrap_or(0),
        cache_warm_hits: stats.get("warm_hits").and_then(Value::as_u64).unwrap_or(0),
        cache_evictions: stats.get("evictions").and_then(Value::as_u64).unwrap_or(0),
        cache_refusals: stats.get("refusals").and_then(Value::as_u64).unwrap_or(0),
        regions: parsed_regions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_digest_distinguishes_roots_and_is_stable() {
        let a = root_digest(Path::new("/tmp/model-a.focrq"));
        let b = root_digest(Path::new("/tmp/model-b.focrq"));
        assert_ne!(a, b);
        assert_eq!(a, root_digest(Path::new("/tmp/model-a.focrq")));
    }

    #[test]
    fn tokens_are_distinct_and_hex() {
        let one = fresh_token();
        let two = fresh_token();
        assert_eq!(one.len(), 32);
        assert!(one.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(one, two, "two RandomState-seeded tokens collided");
    }

    const ACK: &[u8] = b"{\"ok\":true,\"kind\":\"accepted\"}\n";
    const LONG: Duration = Duration::from_secs(30);
    const SHORT: Duration = Duration::from_millis(500);
    const LONG_WAIT: ReplyWait = ReplyWait::Fixed(LONG);
    /// How long a test's daemon outlives the wait it tests.
    const HOLD: Duration = Duration::from_secs(8);

    /// The test's read, with no cancel flag: another test sets the global one.
    fn read(stream: &mut TcpStream, waits: (Duration, ReplyWait)) -> Option<Vec<u8>> {
        read_reply(stream, waits, || Ok(()), |_, _| {}).unwrap()
    }

    /// A client's socket to a thread playing the daemon.
    fn client_of(daemon: impl FnOnce(TcpStream) + Send + 'static) -> TcpStream {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        // Detached: a test's daemon may outlive the wait under test (`HOLD`),
        // and joining it would only add that time to the test.
        // ubs:ignore[rust.resource-lifecycle.thread_join]
        std::thread::spawn(move || daemon(listener.accept().unwrap().0));
        let stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_millis(10)))
            .unwrap();
        stream
    }

    #[test]
    fn a_silent_daemon_is_given_up_on_at_the_ack_wait() {
        let mut stream = client_of(|stream| {
            std::thread::sleep(HOLD);
            drop(stream);
        });
        let started = Instant::now();
        assert_eq!(read(&mut stream, (SHORT, LONG_WAIT)), None);
        assert!(started.elapsed() < HOLD);
    }

    /// bd-toeb: Ctrl+C gives the daemon [`CANCEL_GRACE`] to answer, a stage
    /// it enters meanwhile does not stretch that, and a wait that ends without
    /// an answer is cancelled, never `None`: the run must not start inline.
    #[test]
    fn a_cancelled_wait_without_an_answer_ends_cancelled() {
        let mut stream = client_of(|mut stream| {
            stream.write_all(ACK).unwrap();
            stream
                .write_all(b"{\"budget_ms\":600000,\"kind\":\"stage\",\"name\":\"forward\"}\n")
                .unwrap();
            std::thread::sleep(HOLD);
        });
        let started = Instant::now();
        let out = read_reply(
            &mut stream,
            (LONG, ReplyWait::Staged(SHORT)),
            || Err(FocrError::Cancelled),
            |_, _| {},
        );
        let waited = started.elapsed();
        assert!(matches!(out, Err(FocrError::Cancelled)), "{out:?}");
        assert!(waited >= CANCEL_GRACE && waited < HOLD, "{waited:?}");
    }

    #[test]
    fn a_daemon_that_hangs_up_on_a_cancelled_wait_leaves_it_cancelled() {
        let mut stream = client_of(|mut stream| stream.write_all(ACK).unwrap());
        let started = Instant::now();
        let out = read_reply(
            &mut stream,
            (LONG, LONG_WAIT),
            || Err(FocrError::Cancelled),
            |_, _| {},
        );
        assert!(matches!(out, Err(FocrError::Cancelled)), "{out:?}");
        assert!(started.elapsed() < CANCEL_GRACE);
    }

    /// A cancelled client half-closes, which is what stops the daemon's
    /// decode, and reads the answer that produces; a stage after the cancel
    /// does not reach the client.
    #[test]
    fn a_cancelled_wait_reads_the_answer_its_cancel_produced() {
        let mut stream = client_of(|mut stream| {
            stream.write_all(ACK).unwrap();
            // The stand-in answers only once its client has half-closed.
            stream.set_read_timeout(Some(HOLD)).unwrap();
            assert_eq!(stream.read(&mut [0_u8; 1]).unwrap(), 0);
            stream
                .write_all(b"{\"kind\":\"stage\",\"name\":\"forward\"}\n")
                .unwrap();
            stream
                .write_all(b"{\"ok\":true,\"raw\":\"so far\"}\n")
                .unwrap();
            std::thread::sleep(HOLD);
        });
        let heard = std::cell::RefCell::new(Vec::new());
        let reply = read_reply(
            &mut stream,
            (LONG, LONG_WAIT),
            || Err(FocrError::Cancelled),
            |name, _| heard.borrow_mut().push(name.to_owned()),
        );
        assert_eq!(reply.unwrap().unwrap(), b"{\"ok\":true,\"raw\":\"so far\"}");
        assert!(heard.into_inner().is_empty());
    }

    /// bd-toeb: after Ctrl+C, only an answer that reports the cancel stands,
    /// and the run then writes its page and exits 6 as inline.
    #[test]
    fn only_a_cancelled_answer_stands_after_a_cancel() {
        use crate::native_engine::{FinishReason, PageFinish, decode_warnings, partial_output};
        let served = |report: DecodeReport| {
            let reply = json!({ "ok": true, "markdown": "m", "raw": "so far", "report": report });
            reply_from_wire(reply.to_string().as_bytes())
        };
        let mut cancelled = DecodeReport {
            finish_reason: FinishReason::Cancelled,
            ..budget_report()
        };
        if let Some(document) = &mut cancelled.document {
            document.page_finish = vec![PageFinish::Cancelled];
        }
        let kept = answer_after_cancel(served(cancelled))
            .unwrap()
            .expect("the page so far");
        assert_eq!(kept.document.raw, "so far");
        let report = kept.report.expect("its report");
        let model = ModelIdentity {
            model_id: "unlimited-ocr-2",
            source_sha256: None,
        };
        let exit =
            partial_output(&report, &decode_warnings(&report), &model).map(|e| e.exit_code());
        assert_eq!(exit, Some(EXIT_CANCELLED));

        let finished = DecodeReport {
            finish_reason: FinishReason::Stop,
            length_stops: 0,
            ..budget_report()
        };
        for (case, reply) in [
            ("a page the daemon finished", served(finished)),
            ("a page its budget stopped", served(budget_report())),
            ("no answer", Ok(None)),
            (
                "a daemon error",
                Err(FocrError::Other(anyhow::anyhow!("x"))),
            ),
        ] {
            let out = answer_after_cancel(reply);
            assert!(matches!(out, Err(FocrError::Cancelled)), "{case}");
        }
    }

    /// The daemon end of a loopback connection, and its client.
    fn connection() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        (listener.accept().unwrap().0, client)
    }

    /// bd-toeb: a client that hangs up mid-request stops the daemon's run.
    #[test]
    fn a_client_that_hangs_up_stops_the_request() {
        let (daemon, client) = connection();
        let (done, stopped) = (AtomicBool::new(false), AtomicBool::new(false));
        let stopped_early = std::thread::scope(|scope| {
            let watcher = scope.spawn(|| {
                stop_when_client_leaves(&daemon, &done, || stopped.store(true, Ordering::Release));
            });
            std::thread::sleep(3 * CLIENT_WATCH_TICK);
            let early = stopped.load(Ordering::Acquire);
            drop(client);
            watcher.join().unwrap();
            early
        });
        assert!(!stopped_early, "stopped while its client still waited");
        assert!(stopped.load(Ordering::Acquire));
    }

    /// A run that ended is never stopped by its client leaving after it.
    #[test]
    fn a_finished_request_is_not_stopped_by_its_client_leaving() {
        let (daemon, client) = connection();
        let (done, stopped) = (AtomicBool::new(false), AtomicBool::new(false));
        std::thread::scope(|scope| {
            let watcher = scope.spawn(|| {
                stop_when_client_leaves(&daemon, &done, || stopped.store(true, Ordering::Release));
            });
            done.store(true, Ordering::Release);
            let _ = daemon.shutdown(std::net::Shutdown::Read);
            watcher.join().unwrap();
        });
        drop(client);
        assert!(!stopped.load(Ordering::Acquire));
    }

    #[test]
    fn stages_reach_the_client_on_the_way_to_the_reply() {
        let mut stream = client_of(|mut stream| {
            stream.write_all(ACK).unwrap();
            stream
                .write_all(b"{\"kind\":\"stage\",\"name\":\"load\"}\n")
                .unwrap();
            stream
                .write_all(b"{\"budget_ms\":600000,\"kind\":\"stage\",\"name\":\"forward\"}\n")
                .unwrap();
            stream.write_all(b"{\"ok\":true,\"raw\":\"r\"}\n").unwrap();
        });
        let heard = std::cell::RefCell::new(Vec::new());
        let reply = read_reply(
            &mut stream,
            (LONG, LONG_WAIT),
            || Ok(()),
            |name, budget| heard.borrow_mut().push((name.to_owned(), budget)),
        )
        .unwrap()
        .unwrap();
        assert_eq!(reply, b"{\"ok\":true,\"raw\":\"r\"}");
        assert_eq!(
            heard.into_inner(),
            [
                ("load".to_owned(), None),
                ("forward".to_owned(), Some(Duration::from_secs(600))),
            ]
        );
    }

    fn sample_music() -> MusicPageMeta {
        MusicPageMeta {
            staves: vec![
                MusicStaffResult {
                    index: 0,
                    bbox: (1, 2, 3, 4),
                    semantic: "clef-G2+keySignature-DM+note-F4#_quarter|note-A4_quarter+nonote_quarter+barline".into(),
                },
                MusicStaffResult {
                    index: 2,
                    bbox: (5, 6, 7, 8),
                    semantic: "clef-F4+note-C3N_half+barline".into(),
                },
            ],
            skips: vec![StaffSkip {
                index: 1,
                bbox: (9, 10, 11, 12),
                reason: "width guard".into(),
            }],
            warnings: vec![
                MusicWarning {
                    kind: "overfull_bar",
                    part: 1,
                    measure: 3,
                    detail: "5/4 in 4/4".into(),
                },
                MusicWarning {
                    kind: "key_mismatch",
                    part: 2,
                    measure: 0,
                    detail: "G against D".into(),
                },
            ],
        }
    }

    #[test]
    fn music_metadata_crosses_the_wire_whole() {
        let wire = music_to_wire(&sample_music());
        let back = music_from_wire(&wire).expect("the wire shape parses");
        assert_eq!(music_to_wire(&back), wire);
        assert_eq!(back.staves, sample_music().staves);
        assert_eq!(back.staves[1].index, 2);
        assert_eq!(
            back.staves[0].semantic.as_bytes(),
            sample_music().staves[0].semantic.as_bytes()
        );
        assert_eq!(back.skips[0].reason, "width guard");
        assert_eq!(back.warnings[1].kind, "key_mismatch");
    }

    #[test]
    fn music_metadata_that_cannot_be_read_is_not_half_reported() {
        let wire = music_to_wire(&sample_music());
        for (pointer, broken) in [
            ("/staves/0/bbox", json!([1, 2, 3])),
            ("/staves/0/semantic", json!(7)),
            ("/staves/1/semantic", Value::Null),
            ("/skips/0/reason", json!(7)),
            ("/warnings/0/kind", json!("no_such_warning")),
            ("/warnings/1/part", json!(-1)),
        ] {
            let mut bad = wire.clone();
            *bad.pointer_mut(pointer).expect(pointer) = broken;
            assert!(music_from_wire(&bad).is_none(), "{pointer}");
        }
        let mut legacy = wire;
        legacy["staves"][0]
            .as_object_mut()
            .expect("staff object")
            .remove("semantic");
        assert!(music_from_wire(&legacy).is_none());
        assert!(music_from_wire(&json!({ "staves": [] })).is_none());
    }

    #[test]
    fn a_chart_head_crosses_the_wire_whole_or_not_at_all() {
        let meta = ChartPageMeta {
            pred_locs: vec![0.25, 1.0],
            reliable_distance: Some(0.5),
            reliable: Some(false),
        };
        assert_eq!(chart_from_wire(&chart_to_wire(&meta)), Some(meta.clone()));
        let unverifiable = ChartPageMeta {
            reliable_distance: None,
            reliable: None,
            ..meta
        };
        assert_eq!(
            chart_from_wire(&chart_to_wire(&unverifiable)),
            Some(unverifiable.clone())
        );
        let wire = chart_to_wire(&unverifiable);
        for (key, broken) in [
            ("pred_locs", json!(["x"])),
            ("reliable_distance", json!("far")),
            ("reliable", json!(1)),
        ] {
            let mut bad = wire.clone();
            bad[key] = broken;
            assert!(chart_from_wire(&bad).is_none(), "{key}");
        }
        let reply = json!({ "ok": true, "markdown": "m", "raw": "r", "chart": { "reliable": 1 } });
        let served = reply_from_wire(reply.to_string().as_bytes()).unwrap();
        assert!(served.is_none(), "an unreadable head falls back inline");
    }

    #[test]
    fn a_served_run_reports_music_it_can_read_and_otherwise_runs_inline() {
        let served = |music: Value| {
            let reply = json!({
                "ok": true, "model_id": "tromr", "markdown": "m", "raw": "r", "music": music,
            });
            reply_from_wire(reply.to_string().as_bytes()).unwrap()
        };
        let reply = served(music_to_wire(&sample_music())).expect("a whole reply");
        assert_eq!(reply.document.markdown, "m");
        assert_eq!(reply.document.raw, "r");
        assert_eq!(reply.music.expect("music").staves.len(), 2);
        assert!(served(json!({ "staves": 1 })).is_none());

        let mut malformed = music_to_wire(&sample_music());
        malformed["staves"][0]["semantic"] = json!(["note-C4_quarter"]);
        assert!(
            served(malformed).is_none(),
            "semantic tokens must be a string"
        );

        let mut legacy = music_to_wire(&sample_music());
        legacy["staves"][1]
            .as_object_mut()
            .expect("staff object")
            .remove("semantic");
        assert!(served(legacy).is_none(), "missing semantics runs inline");

        let missing = json!({
            "ok": true, "model_id": "tromr", "markdown": "m", "raw": "r",
        });
        assert!(
            reply_from_wire(missing.to_string().as_bytes())
                .unwrap()
                .is_none(),
            "a TrOMR reply without all music metadata runs inline"
        );

        let plain = json!({ "ok": true, "markdown": "m", "raw": "r" });
        let reply = reply_from_wire(plain.to_string().as_bytes()).unwrap();
        assert!(reply.expect("a whole reply").music.is_none());
    }

    #[test]
    fn a_served_error_reads_as_the_inline_one_does() {
        let errors = [
            FocrError::Usage("bad flag".into()),
            FocrError::ModelNotFound("gone".into()),
            FocrError::InputDecode("not an image".into()),
            FocrError::Timeout("forward stage exceeded 1ms budget".into()),
            FocrError::FormatMismatch("newer format".into()),
            FocrError::Cancelled,
            FocrError::Other(anyhow::anyhow!("broke")),
        ];
        for error in errors {
            let served = wire_error(error.exit_code(), wire_message(&error));
            assert_eq!(served.to_string(), error.to_string());
            assert_eq!(served.exit_code(), error.exit_code());
        }
    }

    #[test]
    fn an_acknowledged_request_may_outlast_the_ack_wait() {
        let mut stream = client_of(|mut stream| {
            stream.write_all(ACK).unwrap();
            std::thread::sleep(SHORT * 2);
            stream.write_all(b"{\"ok\":true}\n").unwrap();
        });
        let reply = read(&mut stream, (SHORT, LONG_WAIT));
        assert_eq!(reply.as_deref(), Some(&b"{\"ok\":true}"[..]));
    }

    #[test]
    fn an_acknowledged_request_is_still_bounded_by_the_reply_wait() {
        for wait in [ReplyWait::Fixed(SHORT * 2), ReplyWait::Staged(SHORT * 2)] {
            let mut stream = client_of(|mut stream| {
                stream.write_all(ACK).unwrap();
                std::thread::sleep(HOLD);
                drop(stream);
            });
            let started = Instant::now();
            assert_eq!(read(&mut stream, (SHORT, wait)), None, "{wait:?}");
            assert!(started.elapsed() < HOLD, "{wait:?}");
        }
    }

    #[test]
    fn an_acknowledgement_and_a_reply_in_one_read_are_both_taken() {
        let mut stream = client_of(|mut stream| {
            stream
                .write_all(&[ACK, b"{\"ok\":true}\n"].concat())
                .unwrap();
            std::thread::sleep(HOLD);
        });
        let reply = read(&mut stream, (SHORT, LONG_WAIT));
        assert_eq!(reply.as_deref(), Some(&b"{\"ok\":true}"[..]));
    }

    #[test]
    fn a_refusal_needs_no_acknowledgement() {
        let refusal = b"{\"ok\":false,\"kind\":\"version\"}\n";
        let mut stream = client_of(move |mut stream| {
            stream.write_all(refusal).unwrap();
            std::thread::sleep(HOLD);
        });
        let reply = read(&mut stream, (SHORT, LONG_WAIT));
        assert_eq!(reply.as_deref(), Some(&refusal[..refusal.len() - 1]));
    }

    /// Nothing receives from the queue here, as when the worker is mid-page,
    /// and a client is still answered.
    #[test]
    fn a_busy_worker_does_not_delay_the_acknowledgement() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (queue, _connections) = std::sync::mpsc::sync_channel(ACCEPT_QUEUE);
        // Detached: the acceptor loops for the life of its listener, as in
        // the daemon, so there is nothing to join.
        // ubs:ignore[rust.resource-lifecycle.thread_join]
        std::thread::spawn(move || accept_connections(&listener, &queue));
        for _ in 0..2 {
            let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
            stream.set_read_timeout(Some(LONG)).unwrap();
            let mut line = vec![0_u8; ACK.len()];
            stream.read_exact(&mut line).unwrap();
            assert!(is_acknowledgement(line.trim_ascii_end()), "{line:?}");
        }
    }

    #[test]
    fn wire_errors_keep_their_exit_class() {
        let cases: &[(i32, i32)] = &[
            (EXIT_USAGE, EXIT_USAGE),
            (EXIT_MODEL_NOT_FOUND, EXIT_MODEL_NOT_FOUND),
            (EXIT_INPUT_DECODE, EXIT_INPUT_DECODE),
            (EXIT_TIMEOUT, EXIT_TIMEOUT),
            (EXIT_CANCELLED, EXIT_CANCELLED),
            (EXIT_FORMAT_MISMATCH, EXIT_FORMAT_MISMATCH),
            (crate::error::EXIT_GENERIC, crate::error::EXIT_GENERIC),
            (99, crate::error::EXIT_GENERIC),
        ];
        for &(wire, expected) in cases {
            assert_eq!(wire_error(wire, "x".into()).exit_code(), expected);
        }
    }

    #[test]
    fn options_round_trip_through_the_wire_shape() {
        let request = ResidentRequest {
            image: Path::new("/tmp/x.png"),
            model: PathBuf::from("/tmp/m.focrq"),
            decode: DecodeOverrides {
                max_length: Some(4096),
                temperature: Some(0.5),
                no_repeat_ngram: None,
                ngram_window: Some(512),
                max_page_tokens: Some(0),
            },
            preprocess: PreprocessOverrides {
                base_size: Some(1024),
                image_size: None,
                gundam: Some(true),
            },
            format: true,
            square_pad: true,
            region: Some(Region::Box([10.0, 20.5, 300.0, 400.0])),
            question: Some("what?"),
            include_raw_token_margins: false,
            on_stage: None,
        };
        let wire = options_value(&request);
        assert_eq!(wire["square_pad"], true);
        assert_eq!(
            region_from_wire(wire.get("region")),
            Some(Region::Box([10.0, 20.5, 300.0, 400.0]))
        );
        for region in [
            None,
            Some(Region::Point([3.0, 4.0])),
            Some(Region::Color(FrameColor::Green)),
        ] {
            let wire = json!({ "region": region_to_wire(region) });
            assert_eq!(region_from_wire(wire.get("region")), region, "{region:?}");
        }
        let decode = decode_overrides_from_wire(&wire);
        assert_eq!(decode.max_length, Some(4096));
        assert_eq!(decode.temperature, Some(0.5));
        assert_eq!(decode.no_repeat_ngram, None);
        assert_eq!(decode.ngram_window, Some(512));
        assert_eq!(decode.max_page_tokens, Some(0));
        let preprocess = preprocess_overrides_from_wire(&wire);
        assert_eq!(preprocess.base_size, Some(1024));
        assert_eq!(preprocess.image_size, None);
        assert_eq!(preprocess.gundam, Some(true));
        assert_eq!(wire.get("format").and_then(Value::as_bool), Some(true));
        assert_eq!(wire.get("question").and_then(Value::as_str), Some("what?"));
    }

    #[test]
    fn load_fingerprint_ignores_forward_read_options() {
        let base = json!({
            "decode": {"max_length": 100},
            "preprocess": {"gundam": null},
            "format": false,
            "question": null,
        });
        let mut format_flipped = base.clone();
        format_flipped["format"] = json!(true);
        assert_eq!(load_fingerprint(&base), load_fingerprint(&format_flipped));
        let mut decode_changed = base.clone();
        decode_changed["decode"]["max_length"] = json!(200);
        assert_ne!(load_fingerprint(&base), load_fingerprint(&decode_changed));
    }

    /// The daemon protocol refuses a bad token and answers nothing else.
    #[test]
    fn daemon_refuses_bad_token() {
        use std::io::{BufRead, BufReader};

        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut resident = None;
            handle_connection(
                stream,
                Path::new("/nonexistent/model.focrq"),
                "right-token",
                0,
                &mut resident,
            );
        });
        let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
        let request = json!({
            "protocol": PROTOCOL,
            "op": "ocr",
            "token": "wrong-token",
            "version": env!("CARGO_PKG_VERSION"),
            "model_root": "/nonexistent/model.focrq",
            "image": "/tmp/x.png",
            "options": {},
            "env": {},
        });
        stream.write_all(format!("{request}\n").as_bytes()).unwrap();
        let mut reply = String::new();
        BufReader::new(&mut stream).read_line(&mut reply).unwrap();
        let value: Value = serde_json::from_str(&reply).unwrap();
        assert_eq!(value.get("ok").and_then(Value::as_bool), Some(false));
        assert_eq!(value.get("kind").and_then(Value::as_str), Some("auth"));
        handle.join().unwrap();
    }

    /// An env-fingerprint mismatch refuses (client runs inline) rather than
    /// serving with the wrong inference environment.
    #[test]
    fn daemon_refuses_mismatched_env_fingerprint() {
        use std::io::{BufRead, BufReader};

        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut resident = None;
            handle_connection(
                stream,
                Path::new("/nonexistent/model.focrq"),
                "tok",
                0,
                &mut resident,
            );
        });
        let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
        let request = json!({
            "protocol": PROTOCOL,
            "op": "ocr",
            "token": "tok",
            "version": env!("CARGO_PKG_VERSION"),
            "model_root": "/nonexistent/model.focrq",
            "image": "/tmp/x.png",
            "options": {},
            "env": {"FOCR_DECODE_INT8": "1", "__focr_test_unlikely": "x"},
        });
        stream.write_all(format!("{request}\n").as_bytes()).unwrap();
        let mut reply = String::new();
        BufReader::new(&mut stream).read_line(&mut reply).unwrap();
        let value: Value = serde_json::from_str(&reply).unwrap();
        assert_eq!(value.get("ok").and_then(Value::as_bool), Some(false));
        assert_eq!(value.get("kind").and_then(Value::as_str), Some("env"));
        handle.join().unwrap();
    }

    /// An Unlimited-OCR-2 page stopped at its stage budget, as its decode
    /// reports it.
    fn budget_report() -> DecodeReport {
        use crate::native_engine::{DocumentStats, FinishReason, PageBodies, PageFinish};
        DecodeReport {
            ids: vec![7, 8, 9],
            finish_reason: FinishReason::Budget,
            cap: None,
            pages: Some(PageBodies {
                expected: 1,
                bodies: 1,
            }),
            max_length: 8192,
            max_positions: 32768,
            decodes: 1,
            length_stops: 1,
            runaway_stops: 0,
            document: Some(DocumentStats {
                page_finish: vec![PageFinish::Budget],
                page_tokens: vec![3],
                leading_text: true,
                ..DocumentStats::default()
            }),
            admission_warnings: Vec::new(),
        }
    }

    /// bd-u77k: a served page reports what its inline run would, its
    /// `finish_reason`, its warnings and its partial-output exit; only the
    /// ids stay in the daemon.
    #[test]
    fn a_decode_report_crosses_the_wire_with_all_the_run_reports() {
        use crate::native_engine::{FinishReason, decode_warnings, partial_output};
        let inline = budget_report();
        let reply = json!({ "ok": true, "markdown": "m", "raw": "r", "report": inline });
        let served = reply_from_wire(reply.to_string().as_bytes())
            .unwrap()
            .expect("a whole reply");
        let report = served.report.expect("the report");
        assert_eq!(
            report,
            DecodeReport {
                ids: Vec::new(),
                ..budget_report()
            }
        );
        assert_eq!(report.run_finish_reason(), FinishReason::Budget);
        assert_eq!(decode_warnings(&report), decode_warnings(&inline));
        let model = ModelIdentity {
            model_id: "unlimited-ocr-2",
            source_sha256: None,
        };
        let exit = |report: &DecodeReport| {
            partial_output(report, &decode_warnings(report), &model).map(|e| e.exit_code())
        };
        assert_eq!(exit(&report), Some(5));
    }

    #[test]
    fn a_report_that_cannot_be_read_runs_inline() {
        let served = |report: Value| {
            let reply = json!({ "ok": true, "markdown": "m", "raw": "r", "report": report });
            reply_from_wire(reply.to_string().as_bytes()).unwrap()
        };
        let none = served(Value::Null).expect("a reply without a report");
        assert!(none.report.is_none());
        let mut wire = serde_json::to_value(budget_report()).unwrap();
        wire["finish_reason"] = json!("sideways");
        assert!(served(wire).is_none());
        assert!(
            served(json!({ "finish_reason": "stop" })).is_none(),
            "half a report"
        );
    }

    #[test]
    fn the_default_wait_lasts_as_long_as_the_daemon_stage_can() {
        let started = Instant::now();
        let now = started + Duration::from_secs(5);
        let floor = DEFAULT_CLIENT_READ_TIMEOUT;
        let first = Some(started + floor);
        assert_eq!(
            ReplyWait::Fixed(floor).after_stage(started, now, None, first),
            first,
            "a fixed wait ignores the daemon's stages"
        );
        let staged = ReplyWait::Staged(floor);
        assert_eq!(
            staged.after_stage(started, now, Some(Duration::from_secs(1)), first),
            first,
            "a short stage keeps the floor"
        );
        let budget = Duration::from_secs(750);
        let bound = budget + crate::native_engine::document_budget_grace(budget) + REPLY_SLACK;
        assert_eq!(
            staged.after_stage(started, now, Some(budget), first),
            Some(now + bound)
        );
        assert_eq!(
            staged.after_stage(started, now, None, first),
            None,
            "a stage without a budget has no deadline, as inline"
        );
        assert!(
            staged
                .after_stage(started, now, Some(Duration::MAX), first)
                .is_some(),
            "an absurd budget is clamped, not an overflow panic"
        );
    }

    /// The default wait outlasts its floor while the daemon's stage may still
    /// run; a fixed wait gives up at its own.
    #[test]
    fn a_stage_holds_the_default_wait_past_its_floor() {
        const BUDGETED: &[u8] = b"{\"budget_ms\":100,\"kind\":\"stage\",\"name\":\"forward\"}\n";
        const UNBUDGETED: &[u8] = b"{\"kind\":\"stage\",\"name\":\"forward\"}\n";
        const REPLY: &[u8] = b"{\"ok\":true,\"raw\":\"r\"}\n";
        let daemon = |stage: &'static [u8]| {
            move |mut stream: TcpStream| {
                stream.write_all(ACK).unwrap();
                stream.write_all(stage).unwrap();
                std::thread::sleep(SHORT * 3);
                // A client that gave up has closed its end.
                let _ = stream.write_all(REPLY);
            }
        };
        for stage in [BUDGETED, UNBUDGETED] {
            let mut stream = client_of(daemon(stage));
            let reply = read(&mut stream, (LONG, ReplyWait::Staged(SHORT)));
            assert_eq!(reply.as_deref(), Some(&REPLY[..REPLY.len() - 1]));
        }
        let mut stream = client_of(daemon(BUDGETED));
        assert_eq!(read(&mut stream, (LONG, ReplyWait::Fixed(SHORT))), None);
    }

    #[test]
    fn request_visibility_crosses_the_wire_and_rejects_malformed_payloads() {
        let vis = RequestVisibility {
            selected_model: "got-ocr2".into(),
            fallback: FallbackDecision {
                fallback_used: true,
                requested_model: "unlimited-ocr".into(),
                executed_model: "got-ocr2".into(),
                quality_changing: true,
                caller_consented: true,
                reason: Some("caller consented under tight cap".into()),
            },
            effective_deadline_ms: 45_000,
            stage_timings: StageTimings {
                queue_us: 120,
                decode_us: 800,
                layout_us: 1_200,
                preprocess_us: 3_400,
                inference_us: 9_100,
                page_assembly_us: 250,
                total_us: 14_870,
            },
            warm_model_hit: true,
            page_cache_hit: false,
            resident_bytes_after: 512 * 1024 * 1024,
            peak_resident_bytes: 512 * 1024 * 1024,
            process_peak_rss_bytes: Some(700 * 1024 * 1024),
        };
        let wire = json!({
            "ok": true,
            "markdown": "hello",
            "raw": "hello",
            "visibility": vis,
        });
        let parsed = reply_from_wire(wire.to_string().as_bytes())
            .unwrap()
            .expect("valid visibility parses");
        assert_eq!(parsed.visibility, Some(vis));

        let bad = json!({
            "ok": true,
            "markdown": "hello",
            "raw": "hello",
            "visibility": { "selected_model": 123 },
        });
        assert!(
            reply_from_wire(bad.to_string().as_bytes())
                .unwrap()
                .is_none(),
            "malformed visibility must fall back safely rather than half-report"
        );
    }
}
