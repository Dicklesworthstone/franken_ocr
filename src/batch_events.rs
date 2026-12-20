//! The `focr ocr-batch --progress-events` stream (bd-mgd3): one JSON object per
//! line, to a file or stderr, so a long batch can be watched while `--json`
//! stdout stays the one final object.
//!
//! Every line reports something that already happened; nothing is estimated
//! during a decode. Lines are written from the run's single driver, so the
//! stream adds no concurrent work.
//!
//! - `batch_start` names the resolved thread budget, model and backend.
//! - `image_complete` and `image_error` report one image of an independent
//!   batch, as it ends.
//! - `page_complete` and `page_skipped` report one page of a `--multi-page`
//!   document. Those pages are one cross-page pass, not independent images,
//!   and `batch_start` says so. Completed page bodies carry their raw text
//!   and, when the model can map them to source pages, their markdown and
//!   layout. A body that stopped early carries its `finish` in that result.
//! - `window_complete` reports a decode window after its pages and checkpoint.
//! - `batch_cancelled` names what a Ctrl+C interrupted.
//! - `batch_end` is the last line of a started run, with its outcome.
//!
//! `pages_per_hour` is the pages done so far over the wall time since
//! `batch_start`, which includes the model load. `eta_ms` is `null` until one
//! item has ended, then the mean wall time of the items ended so far times the
//! items left ([`PageEta`]); the first item carries the load, so it starts high
//! and falls. A failed image counts toward the estimate, not toward the rate.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use serde_json::{Map, Value, json};

use crate::error::{FocrError, FocrResult};
use crate::page_source::PageItem;
use crate::progress::{self, PageEta};
use crate::{DocumentEvent, PageFinish};

/// The stream's own version, independent of the robot schema's.
pub const BATCH_EVENTS_SCHEMA_VERSION: u32 = 1;

/// The destination that means stderr.
pub const STDERR_DESTINATION: &str = "-";

/// Every event, in the order a run can emit them.
pub const BATCH_EVENT_KINDS: &[&str] = &[
    "batch_start",
    "image_complete",
    "image_error",
    "page_complete",
    "page_skipped",
    "window_complete",
    "batch_cancelled",
    "batch_end",
];

const PROGRESS_FIELDS: [&str; 7] = [
    "total",
    "cumulative_ms",
    "ok_images",
    "failed_images",
    "pages_per_hour",
    "eta_ms",
    "elapsed_ms",
];

/// How a batch reads its inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchMode {
    /// Each image parsed on its own.
    Images,
    /// One `--multi-page` document.
    Document,
}

/// The resolved run `batch_start` reports.
#[derive(Clone, Copy, Debug)]
pub struct BatchRun<'a> {
    pub mode: BatchMode,
    pub total: usize,
    pub threads: usize,
    pub model_path: &'a Path,
    /// The id the model's header names, when it resolves.
    pub model_id: Option<&'a str>,
    pub backend: &'a str,
    pub decode_mode: &'a str,
}

/// The `ocr-batch --progress-events` contract for `focr robot schema`.
#[must_use]
pub fn schema() -> Value {
    let fields = |extra: &[&str]| {
        let mut required = vec!["schema_version", "event"];
        required.extend_from_slice(extra);
        json!({"required": required, "optional": []})
    };
    let item = |extra: &[&str]| {
        let mut required: Vec<&str> = extra.to_vec();
        required.extend_from_slice(&PROGRESS_FIELDS);
        fields(&required)
    };
    let mut page = item(&["ordinal", "source_page", "image", "window"]);
    page["optional"] = json!(["text", "result", "model_id"]);
    let image_item = |extra: &[&str]| {
        let mut event = item(extra);
        event["optional"] = json!(["result"]);
        event
    };
    let mut cancelled = fields(&[
        "image",
        "total",
        "cumulative_ms",
        "ok_images",
        "failed_images",
    ]);
    cancelled["optional"] = json!(["ordinal", "result"]);
    let mut end = fields(&[
        "outcome",
        "exit_code",
        "error",
        "total",
        "cumulative_ms",
        "ok_images",
        "failed_images",
        "pages_per_hour",
    ]);
    end["optional"] = json!([
        "finish_reason",
        "pages_out",
        "warnings",
        "model_id",
        "source_sha256",
        "checkpoint",
        "resumed_from",
    ]);
    json!({
        "schema_version": BATCH_EVENTS_SCHEMA_VERSION,
        "flag": "focr ocr-batch --progress-events <PATH>",
        "stderr_destination": STDERR_DESTINATION,
        "events": BATCH_EVENT_KINDS,
        "event_fields": {
            "batch_start": fields(&[
                "mode", "independent_images", "total", "threads", "model_path", "model_id",
                "backend", "decode_mode",
            ]),
            "image_complete": image_item(&["ordinal", "image"]),
            "image_error": image_item(&["ordinal", "image", "error", "exit_code"]),
            "page_complete": page,
            "page_skipped": item(&["source_page", "image", "error"]),
            "window_complete": item(&[
                "index", "pages", "lookahead", "reused", "fallback_reason",
                "prefill_tokens", "generated_tokens", "kv_bytes_peak", "rss_bytes_peak",
                "finish_reason",
            ]),
            "batch_cancelled": cancelled,
            "batch_end": end,
        },
        "outcomes": ["completed", "cancelled", "failed"],
        "image_results": "When an independent image produced text, result is its final JSON row, including markdown, finish reason and warnings when available. TrOMR rows include ordered staves with exact semantics for recognized staves and reasons for skipped ones. A partial cancellation retains that row on batch_cancelled.",
        "estimates": "pages_per_hour is pages done over the wall time since batch_start, \
                      including the model load. eta_ms is null until one item has ended, \
                      then the mean wall time of the items ended so far times the items left.",
        "document_results": "page_complete.text is the raw decoded body. When its source \
                             is known, result is the page's markdown, layout, dimensions, \
                             source page, token count and finish. A body whose result.finish \
                             identifies a cap or interruption counts toward failed_images, \
                             with its text retained. Unmapped v1 bodies count toward \
                             ok_images, including a truncated final body; use the final \
                             finish_reason, warnings, or cancellation event to judge the run. \
                             window_complete.pages is a zero-based half-open run-page range.",
    })
}

enum Destination {
    Stderr,
    Writer(Box<dyn Write + Send>),
}

/// The running counts each line reports.
#[derive(Debug, Default)]
struct Tally {
    total: usize,
    ok: usize,
    failed: usize,
    last_ms: u64,
    eta: PageEta,
}

impl Tally {
    /// Count one item that ended at `now_ms`, returning its wall time.
    fn ended(&mut self, ok: bool, now_ms: u64) -> u64 {
        if ok {
            self.ok += 1;
        } else {
            self.failed += 1;
        }
        let elapsed = now_ms.saturating_sub(self.last_ms);
        self.last_ms = now_ms;
        self.eta.add_window(1, elapsed);
        elapsed
    }

    fn pages_per_hour(&self, now_ms: u64) -> Option<f64> {
        (now_ms > 0).then(|| self.ok as f64 * 3_600_000.0 / now_ms as f64)
    }

    fn counts(&self, event: &mut Map<String, Value>, now_ms: u64) {
        event.insert("total".into(), self.total.into());
        event.insert("cumulative_ms".into(), now_ms.into());
        event.insert("ok_images".into(), self.ok.into());
        event.insert("failed_images".into(), self.failed.into());
    }

    /// The fields of an item that took `elapsed_ms`.
    fn progress(&self, event: &mut Map<String, Value>, now_ms: u64, elapsed_ms: u64) {
        self.counts(event, now_ms);
        let left = self.total.saturating_sub(self.ok + self.failed);
        event.insert("elapsed_ms".into(), elapsed_ms.into());
        event.insert("pages_per_hour".into(), self.pages_per_hour(now_ms).into());
        event.insert("eta_ms".into(), self.eta.remaining_ms(left).into());
    }
}

struct Stream {
    out: Destination,
    now_ms: Box<dyn Fn() -> u64 + Send>,
    tally: Tally,
    started: bool,
    cancel_reported: bool,
    write_failed: bool,
}

impl Stream {
    /// Write one line. The stream is observability: a destination that fails
    /// is reported once and dropped, and the batch goes on.
    fn write(&mut self, event: &str, fields: Map<String, Value>) {
        if self.write_failed {
            return;
        }
        let mut line = Map::new();
        line.insert("schema_version".into(), BATCH_EVENTS_SCHEMA_VERSION.into());
        line.insert("event".into(), event.into());
        line.extend(fields);
        let line = Value::Object(line).to_string();
        let written = match &mut self.out {
            Destination::Stderr => {
                progress::stderr_message(format_args!("{line}"));
                Ok(())
            }
            Destination::Writer(out) => writeln!(out, "{line}").and_then(|()| out.flush()),
        };
        if let Err(err) = written {
            self.write_failed = true;
            progress::stderr_message(format_args!(
                "[focr] warning: --progress-events stopped: {err}"
            ));
        }
    }

    fn cancelled(&mut self, image: Option<&Path>, result: Option<(usize, &Value)>) {
        let now = (self.now_ms)();
        let mut fields = Map::new();
        fields.insert(
            "image".into(),
            image.map(|path| path.display().to_string()).into(),
        );
        self.tally.counts(&mut fields, now);
        if let Some((ordinal, result)) = result {
            fields.insert("ordinal".into(), ordinal.into());
            fields.insert("result".into(), result.clone());
        }
        self.cancel_reported = true;
        self.write("batch_cancelled", fields);
    }
}

/// The batch's stream; clones share it, so a document's sinks can write to it.
#[derive(Clone)]
pub struct BatchEvents {
    stream: Arc<Mutex<Stream>>,
}

impl std::fmt::Debug for BatchEvents {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchEvents").finish_non_exhaustive()
    }
}

impl BatchEvents {
    /// Open `destination`, truncating a file there, or stderr for `-`.
    ///
    /// # Errors
    ///
    /// [`FocrError::Usage`] when the file cannot be created, before any work.
    pub fn open(destination: &Path) -> FocrResult<Self> {
        Self::open_protected(destination, &[])
    }

    /// Refuse aliases of input/model files and other outputs before truncating
    /// the event log. Keep exclusive writer access for the stream's lifetime,
    /// while allowing readers to follow the active run's progress.
    pub(crate) fn open_protected(destination: &Path, protected: &[PathBuf]) -> FocrResult<Self> {
        let out = if destination == Path::new(STDERR_DESTINATION) {
            Destination::Stderr
        } else {
            let failed = |err: &dyn std::fmt::Display| {
                FocrError::Usage(format!(
                    "--progress-events cannot write {}: {err}",
                    destination.display()
                ))
            };
            let check = || {
                if let Some(other) = protected
                    .iter()
                    .find(|other| crate::page_results::same_file(destination, other))
                {
                    return Err(failed(&format!(
                        "destination aliases {}; choose a separate event file",
                        other.display()
                    )));
                }
                if destination.metadata().is_ok_and(|meta| !meta.is_file()) {
                    return Err(failed(&"destination must be a regular file"));
                }
                Ok(())
            };
            check()?;
            let mut options = OpenOptions::new();
            options.create(true).write(true).truncate(false);
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt as _;
                // A Windows byte-range lock would also block progress readers.
                // Share reads, but deny other writers and replacement/deletion.
                const FILE_SHARE_READ: u32 = 0x0000_0001;
                options.share_mode(FILE_SHARE_READ);
            }
            let file = options.open(destination).map_err(|err| failed(&err))?;
            #[cfg(not(windows))]
            crate::dist::try_lock_settled(&file).map_err(|err| failed(&err))?;
            check()?;
            if !file.metadata().map_err(|err| failed(&err))?.is_file() {
                return Err(failed(&"destination must be a regular file"));
            }
            file.set_len(0).map_err(|err| failed(&err))?;
            Destination::Writer(Box::new(file))
        };
        Ok(Self::new(out, None))
    }

    fn new(out: Destination, clock: Option<Box<dyn Fn() -> u64 + Send>>) -> Self {
        let now_ms = clock.unwrap_or_else(|| {
            let started = Instant::now();
            Box::new(move || u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX))
        });
        Self {
            stream: Arc::new(Mutex::new(Stream {
                out,
                now_ms,
                tally: Tally::default(),
                started: false,
                cancel_reported: false,
                write_failed: false,
            })),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Stream> {
        self.stream.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Report the resolved run, before the first item.
    pub fn start(&self, run: &BatchRun<'_>) {
        let mut stream = self.lock();
        stream.tally.total = run.total;
        stream.started = true;
        let Value::Object(fields) = json!({
            "mode": match run.mode {
                BatchMode::Images => "images",
                BatchMode::Document => "document",
            },
            "independent_images": run.mode == BatchMode::Images,
            "total": run.total,
            "threads": run.threads,
            "model_path": run.model_path.display().to_string(),
            "model_id": run.model_id,
            "backend": run.backend,
            "decode_mode": run.decode_mode,
        }) else {
            unreachable!("an object literal")
        };
        stream.write("batch_start", fields);
    }

    /// Report image `ordinal` (1-based) of an independent batch, with its
    /// failure if it had one: a page that stopped early has text and a failure.
    /// A cancelled image did not end, so it is `batch_cancelled`, not an error.
    pub fn image_ended(&self, ordinal: usize, image: &Path, failure: Option<&FocrError>) {
        self.image_result(ordinal, image, failure, None);
    }

    pub(crate) fn image_result(
        &self,
        ordinal: usize,
        image: &Path,
        failure: Option<&FocrError>,
        result: Option<&Value>,
    ) {
        let mut stream = self.lock();
        if failure.is_some_and(|err| err.exit_code() == crate::error::EXIT_CANCELLED) {
            stream.cancelled(Some(image), result.map(|row| (ordinal, row)));
            return;
        }
        let now = (stream.now_ms)();
        let elapsed = stream.tally.ended(failure.is_none(), now);
        let mut fields = Map::new();
        fields.insert("ordinal".into(), ordinal.into());
        fields.insert("image".into(), image.display().to_string().into());
        if let Some(result) = result {
            fields.insert("result".into(), result.clone());
        }
        stream.tally.progress(&mut fields, now, elapsed);
        let event = match failure {
            None => "image_complete",
            Some(err) => {
                fields.insert("error".into(), err.to_string().into());
                fields.insert("exit_code".into(), err.exit_code().into());
                "image_error"
            }
        };
        stream.write(event, fields);
    }

    /// The sink that reports a `--multi-page` document's pages as they close.
    /// `images` are the batch's inputs, in the document's order.
    pub fn document_sink(&self, images: Vec<PathBuf>) -> crate::DocumentSink {
        let events = self.clone();
        Box::new(move |event: &DocumentEvent<'_>| {
            match event {
                DocumentEvent::Page(streamed) => {
                    let page = streamed.page;
                    let source_page = page.map(|page| page.source_page);
                    let image = source_page
                        .and_then(|n| n.checked_sub(1))
                        .and_then(|index| images.get(index));
                    let complete = page.and_then(|page| page.finish).is_none_or(|finish| {
                        matches!(finish, PageFinish::Marker | PageFinish::Eos)
                    });
                    let mut stream = events.lock();
                    let now = (stream.now_ms)();
                    let elapsed = stream.tally.ended(complete, now);
                    let mut fields = Map::new();
                    fields.insert("ordinal".into(), streamed.index.into());
                    fields.insert("source_page".into(), source_page.into());
                    fields.insert(
                        "image".into(),
                        image.map(|path| path.display().to_string()).into(),
                    );
                    fields.insert("window".into(), page.and_then(|page| page.window).into());
                    fields.insert("text".into(), streamed.body.into());
                    if let Some(page) = page {
                        fields.insert("result".into(), page.to_json());
                        fields.insert("model_id".into(), page.model_id.into());
                    }
                    stream.tally.progress(&mut fields, now, elapsed);
                    stream.write("page_complete", fields);
                }
                DocumentEvent::Window(window) => events.window_ended(window),
            }
            // Progress events are optional observability. Their established
            // best-effort write policy is distinct from durable page delivery.
            Ok(())
        })
    }

    /// A window is bookkeeping for pages already emitted; it must not count
    /// them again or advance the item timer. Its time includes vision and
    /// prefill, as the robot `window` event's does.
    fn window_ended(&self, window: &crate::native_engine::window::WindowStats) {
        let mut stream = self.lock();
        let now = (stream.now_ms)();
        let mut fields = Map::new();
        fields.insert("index".into(), window.index.into());
        fields.insert(
            "pages".into(),
            json!([window.pages.start, window.pages.end]),
        );
        fields.insert("lookahead".into(), u8::from(window.lookahead).into());
        fields.insert("reused".into(), window.reused.into());
        fields.insert(
            "fallback_reason".into(),
            window.fallback_reason.map(|reason| reason.as_str()).into(),
        );
        fields.insert("prefill_tokens".into(), window.prefill_tokens.into());
        fields.insert("generated_tokens".into(), window.generated_tokens.into());
        fields.insert("kv_bytes_peak".into(), window.kv_bytes_peak.into());
        fields.insert("rss_bytes_peak".into(), window.rss_bytes_peak.into());
        fields.insert("finish_reason".into(), window.finish.as_str().into());
        stream.tally.progress(&mut fields, now, window.elapsed_ms);
        stream.write("window_complete", fields);
    }

    /// The sink that reports a `--multi-page` input that did not decode.
    pub fn page_read_sink(&self, images: Vec<PathBuf>) -> crate::DocumentItemSink {
        let events = self.clone();
        Box::new(move |item: &PageItem| {
            let Err(err) = &item.raster else {
                return Ok(());
            };
            // The document driver stops on these errors; it does not skip
            // this page. Leave the terminal event to report that stop without
            // inventing a failed input or advancing the completion estimate.
            if crate::page_source::is_fatal_to_document(err) {
                return Ok(());
            }
            let image = item
                .source_page
                .checked_sub(1)
                .and_then(|index| images.get(index));
            let mut stream = events.lock();
            let now = (stream.now_ms)();
            let elapsed = stream.tally.ended(false, now);
            let mut fields = Map::new();
            fields.insert("source_page".into(), item.source_page.into());
            fields.insert(
                "image".into(),
                image.map(|path| path.display().to_string()).into(),
            );
            fields.insert("error".into(), err.to_string().into());
            stream.tally.progress(&mut fields, now, elapsed);
            stream.write("page_skipped", fields);
            Ok(())
        })
    }

    /// Report the run's end. A run stopped before `batch_start` writes nothing:
    /// its refusal is on stderr and in its exit code.
    pub fn end(&self, outcome: &FocrResult<()>) {
        let mut stream = self.lock();
        if !stream.started {
            return;
        }
        let cancelled = matches!(outcome, Err(FocrError::Cancelled))
            || matches!(outcome, Err(FocrError::Partial(partial)) if partial.cancelled());
        if cancelled && !stream.cancel_reported {
            stream.cancelled(None, None);
        }
        let now = (stream.now_ms)();
        let (name, exit_code, error) = match outcome {
            Ok(()) => ("completed", 0, None),
            Err(err) if cancelled => ("cancelled", err.exit_code(), None),
            Err(err) => ("failed", err.exit_code(), Some(err.to_string())),
        };
        let mut fields = Map::new();
        fields.insert("outcome".into(), name.into());
        fields.insert("exit_code".into(), exit_code.into());
        fields.insert("error".into(), error.into());
        if let Err(FocrError::Partial(partial)) = outcome {
            fields.insert("finish_reason".into(), partial.finish_reason.into());
            fields.insert("pages_out".into(), partial.pages_out.into());
            fields.insert("warnings".into(), partial.warnings.clone().into());
            fields.insert("model_id".into(), partial.model_id.into());
            fields.insert("source_sha256".into(), partial.source_sha256.clone().into());
            if let Some(path) = &partial.checkpoint {
                fields.insert("checkpoint".into(), path.clone().into());
            }
            if let Some(page) = partial.resumed_from {
                fields.insert("resumed_from".into(), page.into());
            }
        }
        stream.tally.counts(&mut fields, now);
        fields.insert(
            "pages_per_hour".into(),
            stream.tally.pages_per_hour(now).into(),
        );
        stream.write("batch_end", fields);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    #[derive(Clone, Default)]
    struct Lines(Arc<Mutex<Vec<u8>>>);

    impl Write for Lines {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    struct Failing;

    impl Write for Failing {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("disk full"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    struct Harness {
        events: BatchEvents,
        lines: Lines,
        clock: Arc<AtomicU64>,
    }

    impl Harness {
        fn new() -> Self {
            let lines = Lines::default();
            let clock = Arc::new(AtomicU64::new(0));
            let reader = Arc::clone(&clock);
            let events = BatchEvents::new(
                Destination::Writer(Box::new(lines.clone())),
                Some(Box::new(move || reader.load(Ordering::SeqCst))),
            );
            Self {
                events,
                lines,
                clock,
            }
        }

        fn at(&self, ms: u64) {
            self.clock.store(ms, Ordering::SeqCst);
        }

        fn start(&self, mode: BatchMode, total: usize) {
            self.events.start(&BatchRun {
                mode,
                total,
                threads: 12,
                model_path: Path::new("/models/unlimited-ocr.int8.focrq"),
                model_id: Some("unlimited-ocr"),
                backend: "neon",
                decode_mode: "conservative_recipe",
            });
        }

        fn lines(&self) -> Vec<Value> {
            let bytes = self.lines.0.lock().unwrap();
            String::from_utf8_lossy(&bytes)
                .lines()
                .map(|line| serde_json::from_str(line).expect("one object per line"))
                .collect()
        }
    }

    /// Every required field is present, and no undeclared field is emitted.
    fn assert_matches_schema(lines: &[Value]) {
        let schema = schema();
        for line in lines {
            let event = line["event"].as_str().expect("event");
            let contract = &schema["event_fields"][event];
            let required: Vec<&str> = contract["required"]
                .as_array()
                .unwrap_or_else(|| panic!("{event} undeclared"))
                .iter()
                .map(|field| field.as_str().expect("field"))
                .collect();
            let optional: Vec<&str> = contract["optional"]
                .as_array()
                .expect("optional fields")
                .iter()
                .map(|field| field.as_str().expect("field"))
                .collect();
            for field in &required {
                assert!(line.get(*field).is_some(), "missing {field}: {line}");
            }
            for key in line.as_object().expect("object").keys() {
                assert!(
                    required.contains(&key.as_str()) || optional.contains(&key.as_str()),
                    "undeclared {key}: {line}"
                );
            }
            assert_eq!(line["schema_version"], BATCH_EVENTS_SCHEMA_VERSION);
        }
    }

    fn kinds(lines: &[Value]) -> Vec<&str> {
        lines.iter().map(|l| l["event"].as_str().unwrap()).collect()
    }

    fn document_page(
        run_index: usize,
        source_page: usize,
        finish: PageFinish,
    ) -> crate::PageResult {
        crate::PageResult {
            run_index,
            source_page,
            half: None,
            window: Some(0),
            text: "# 中文 title\nBody.".into(),
            raw: "<|ref|>title<|/ref|>中文 title".into(),
            size: (100, 200),
            layout: vec![crate::LayoutSpan {
                label: "title".into(),
                boxes: vec![[1, 2, 30, 40]],
                boxes_norm_1000: vec![[10, 10, 300, 200]],
                level: Some(1),
                text: Some("中文 title".into()),
            }],
            figures: Vec::new(),
            tokens: Some(19),
            finish: Some(finish),
            elapsed_ms: Some(5_000),
            model_id: "unlimited-ocr-2",
        }
    }

    fn partial_error(finish_reason: &'static str, pages_out: usize) -> FocrError {
        FocrError::Partial(Box::new(crate::error::PartialOutput {
            finish_reason,
            pages_out,
            warnings: Vec::new(),
            model_id: "unlimited-ocr-2",
            source_sha256: Some("abcd".into()),
            message: format!("the document stopped early ({finish_reason})"),
            checkpoint: None,
            resumed_from: None,
        }))
    }

    #[test]
    fn document_pages_keep_text_and_layout_before_a_later_window_fails() {
        use crate::native_engine::{FinishReason, window::WindowStats};

        let run = Harness::new();
        run.start(BatchMode::Document, 3);
        let images = vec!["a.png".into(), "bad.png".into(), "c.png".into()];
        let mut pages = run.events.document_sink(images.clone());
        let mut reads = run.events.page_read_sink(images);
        let first = document_page(1, 1, PageFinish::Marker);
        run.at(20_000);
        pages(&DocumentEvent::Page(crate::StreamedPage {
            index: 1,
            body: &first.raw,
            page: Some(&first),
        }))
        .unwrap();

        // The body is already available while the window is still decoding.
        let lines = run.lines();
        assert_eq!(kinds(&lines), ["batch_start", "page_complete"]);
        assert_eq!(lines[1]["text"], first.raw);
        assert_eq!(lines[1]["result"]["text"], first.text);
        assert_eq!(
            lines[1]["result"]["layout"][0]["boxes"],
            json!([[1, 2, 30, 40]])
        );
        assert_eq!(lines[1]["result"]["width"], 100);
        assert_eq!(lines[1]["model_id"], "unlimited-ocr-2");

        run.at(20_500);
        reads(&PageItem {
            index: 1,
            source_page: 2,
            half: None,
            raster: Err(FocrError::InputDecode("broken image".into())),
            walk: crate::page_source::WalkCursor {
                next: 2,
                held: false,
            },
        })
        .unwrap();
        run.at(30_000);
        let last = document_page(2, 3, PageFinish::Length);
        pages(&DocumentEvent::Page(crate::StreamedPage {
            index: 2,
            body: &last.raw,
            page: Some(&last),
        }))
        .unwrap();
        let window = WindowStats {
            index: 0,
            pages: 0..2,
            lookahead: false,
            reused: false,
            fallback_reason: None,
            straddle: false,
            prefill_tokens: 550,
            copied_rows: 0,
            forced_tokens: 0,
            generated_tokens: 38,
            finish: FinishReason::Length,
            kv_bytes_peak: 1_024,
            rss_bytes_peak: Some(2_048),
            retire_fallbacks: 0,
            elapsed_ms: 30_000,
        };
        pages(&DocumentEvent::Window(&window)).unwrap();
        run.events.end(&Err(partial_error("length", 2)));

        let lines = run.lines();
        assert_matches_schema(&lines);
        assert_eq!(
            kinds(&lines),
            [
                "batch_start",
                "page_complete",
                "page_skipped",
                "page_complete",
                "window_complete",
                "batch_end",
            ]
        );
        assert_eq!(lines[3]["ordinal"], 2);
        assert_eq!(lines[3]["source_page"], 3);
        assert_eq!(lines[3]["image"], "c.png");
        assert_eq!(lines[3]["result"]["finish"], "length");
        assert_eq!(lines[4]["pages"], json!([0, 2]));
        assert_eq!(lines[4]["finish_reason"], "length");
        // Window telemetry has the robot window's meanings and does not
        // count those page bodies a second time.
        let robot = crate::robot::window_event(&window, Some(0));
        for (field, expected) in robot.as_object().expect("robot event") {
            if field != "event" && field != "schema_version" {
                assert_eq!(&lines[4][field], expected, "{field}");
            }
        }
        assert_eq!(lines[4]["ok_images"], 1);
        assert_eq!(lines[4]["failed_images"], 2);
        assert_eq!(lines[5]["outcome"], "failed");
        assert_eq!(lines[5]["exit_code"], 5);
        assert_eq!(lines[5]["finish_reason"], "length");
        assert_eq!(lines[5]["pages_out"], 2);
        assert_eq!(lines[5]["model_id"], "unlimited-ocr-2");
    }

    #[test]
    fn an_unmapped_v1_body_streams_without_inventing_a_source_page() {
        let run = Harness::new();
        run.start(BatchMode::Document, 3);
        let mut sink =
            run.events
                .document_sink(vec!["a.png".into(), "b.png".into(), "c.png".into()]);
        sink(&DocumentEvent::Page(crate::StreamedPage {
            index: 1,
            body: "A merged body from multiple source pages.",
            page: None,
        }))
        .unwrap();
        let lines = run.lines();
        assert_matches_schema(&lines);
        assert_eq!(
            lines[1]["text"],
            "A merged body from multiple source pages."
        );
        assert_eq!(lines[1]["source_page"], Value::Null);
        assert_eq!(lines[1]["image"], Value::Null);
        assert!(lines[1].get("result").is_none());
    }

    #[test]
    fn partial_cancellation_preserves_the_page_and_reports_cancellation() {
        let run = Harness::new();
        run.start(BatchMode::Document, 2);
        let mut sink = run
            .events
            .document_sink(vec!["a.png".into(), "b.png".into()]);
        let page = document_page(1, 1, PageFinish::Cancelled);
        run.at(15_000);
        sink(&DocumentEvent::Page(crate::StreamedPage {
            index: 1,
            body: &page.raw,
            page: Some(&page),
        }))
        .unwrap();
        run.events.end(&Err(partial_error("cancelled", 1)));

        let lines = run.lines();
        assert_matches_schema(&lines);
        assert_eq!(
            kinds(&lines),
            [
                "batch_start",
                "page_complete",
                "batch_cancelled",
                "batch_end"
            ]
        );
        assert_eq!(lines[1]["result"]["text"], page.text);
        assert_eq!(lines[1]["result"]["finish"], "cancelled");
        assert_eq!(lines[3]["outcome"], "cancelled");
        assert_eq!(lines[3]["exit_code"], 6);
        assert_eq!(lines[3]["error"], Value::Null);
        assert_eq!(lines[3]["pages_out"], 1);
        assert_eq!(lines[3]["ok_images"], 0);
        assert_eq!(lines[3]["failed_images"], 1);
    }

    #[test]
    fn a_batch_reports_each_image_with_a_measured_rate_and_estimate() {
        let run = Harness::new();
        run.start(BatchMode::Images, 3);
        run.at(40_000);
        run.events.image_ended(1, Path::new("a.png"), None);
        run.at(60_000);
        run.events.image_ended(2, Path::new("b.png"), None);
        run.at(80_000);
        run.events.image_ended(3, Path::new("c.png"), None);
        run.events.end(&Ok(()));

        let lines = run.lines();
        assert_matches_schema(&lines);
        assert_eq!(
            kinds(&lines),
            [
                "batch_start",
                "image_complete",
                "image_complete",
                "image_complete",
                "batch_end"
            ]
        );
        assert_eq!(lines[0]["mode"], "images");
        assert_eq!(lines[0]["independent_images"], true);
        assert_eq!(lines[0]["threads"], 12);
        assert_eq!(lines[0]["model_id"], "unlimited-ocr");
        assert_eq!(lines[0]["backend"], "neon");

        assert_eq!(lines[1]["ordinal"], 1);
        assert_eq!(lines[1]["image"], "a.png");
        assert_eq!(lines[1]["elapsed_ms"], 40_000);
        // 40 s a page so far, with 2 left.
        assert_eq!(lines[1]["eta_ms"], 80_000);
        assert_eq!(lines[1]["pages_per_hour"], 90.0);
        // 30 s a page so far, with 1 left.
        assert_eq!(lines[2]["elapsed_ms"], 20_000);
        assert_eq!(lines[2]["eta_ms"], 30_000);
        assert_eq!(lines[3]["eta_ms"], 0);
        assert_eq!(lines[3]["cumulative_ms"], 80_000);

        assert_eq!(lines[4]["outcome"], "completed");
        assert_eq!(lines[4]["exit_code"], 0);
        assert_eq!(lines[4]["ok_images"], 3);
        assert_eq!(lines[4]["pages_per_hour"], 135.0);
    }

    #[test]
    fn a_failed_image_counts_toward_the_estimate_but_not_the_rate() {
        let run = Harness::new();
        run.start(BatchMode::Images, 2);
        run.at(10_000);
        let failed = FocrError::InputDecode("not an image".into());
        run.events
            .image_ended(1, Path::new("bad.png"), Some(&failed));
        run.at(40_000);
        run.events.image_ended(2, Path::new("good.png"), None);
        run.events.end(&Ok(()));

        let lines = run.lines();
        assert_matches_schema(&lines);
        assert_eq!(lines[1]["event"], "image_error");
        assert_eq!(lines[1]["error"], "input decode error: not an image");
        assert_eq!(
            lines[1]["exit_code"],
            FocrError::InputDecode(String::new()).exit_code()
        );
        assert_eq!(lines[1]["failed_images"], 1);
        assert_eq!(lines[1]["ok_images"], 0);
        assert_eq!(lines[1]["pages_per_hour"], 0.0);
        assert_eq!(lines[1]["eta_ms"], 10_000);
        // A failed image does not fail the run.
        assert_eq!(lines[3]["outcome"], "completed");
        assert_eq!(lines[3]["failed_images"], 1);
        assert_eq!(lines[3]["pages_per_hour"], 90.0);
    }

    #[test]
    fn a_cancelled_image_did_not_end() {
        let run = Harness::new();
        run.start(BatchMode::Images, 3);
        run.at(30_000);
        run.events.image_ended(1, Path::new("a.png"), None);
        run.at(35_000);
        run.events
            .image_ended(2, Path::new("b.png"), Some(&FocrError::Cancelled));
        run.events.end(&Err(FocrError::Cancelled));

        let lines = run.lines();
        assert_matches_schema(&lines);
        assert_eq!(
            kinds(&lines),
            [
                "batch_start",
                "image_complete",
                "batch_cancelled",
                "batch_end"
            ]
        );
        assert_eq!(lines[2]["image"], "b.png");
        assert_eq!(lines[2]["ok_images"], 1);
        assert_eq!(lines[2]["failed_images"], 0);
        assert_eq!(lines[3]["outcome"], "cancelled");
        assert_eq!(lines[3]["exit_code"], FocrError::Cancelled.exit_code());
        assert_eq!(lines[3]["error"], Value::Null);
    }

    #[test]
    fn a_document_cancelled_in_its_pass_reports_no_image() {
        let run = Harness::new();
        run.start(BatchMode::Document, 3);
        run.at(1_000);
        run.events.end(&Err(FocrError::Cancelled));

        let lines = run.lines();
        assert_matches_schema(&lines);
        assert_eq!(lines[0]["independent_images"], false);
        assert_eq!(
            kinds(&lines),
            ["batch_start", "batch_cancelled", "batch_end"]
        );
        assert_eq!(lines[1]["image"], Value::Null);
    }

    #[test]
    fn fatal_page_reads_do_not_become_skips_or_completed_work() {
        for error in [
            FocrError::Cancelled,
            FocrError::ModelNotFound("gone".into()),
            FocrError::FormatMismatch("invalid model".into()),
        ] {
            let run = Harness::new();
            run.start(BatchMode::Document, 2);
            let mut pages = run
                .events
                .document_sink(vec!["a.png".into(), "b.png".into()]);
            let first = document_page(1, 1, PageFinish::Eos);
            run.at(10_000);
            pages(&DocumentEvent::Page(crate::StreamedPage {
                index: 1,
                body: &first.raw,
                page: Some(&first),
            }))
            .unwrap();
            let mut reads = run
                .events
                .page_read_sink(vec!["a.png".into(), "b.png".into()]);
            let item = PageItem {
                index: 1,
                source_page: 2,
                half: None,
                raster: Err(error),
                walk: crate::page_source::WalkCursor {
                    next: 2,
                    held: false,
                },
            };
            run.at(12_000);
            reads(&item).unwrap();
            assert_eq!(kinds(&run.lines()), ["batch_start", "page_complete"]);
            run.events.end(&item.raster.map(|_| ()));
            let lines = run.lines();
            assert_matches_schema(&lines);
            let end = lines.last().unwrap();
            assert_eq!(end["ok_images"], 1);
            assert_eq!(end["failed_images"], 0);
            assert!(!kinds(&lines).contains(&"page_skipped"));
        }
    }

    #[test]
    fn a_failed_run_ends_with_its_error_and_exit_code() {
        let run = Harness::new();
        run.start(BatchMode::Document, 3);
        run.at(1_000);
        let failed = FocrError::Timeout("stage budget".into());
        let code = failed.exit_code();
        run.events.end(&Err(failed));

        let lines = run.lines();
        assert_matches_schema(&lines);
        assert_eq!(lines[1]["outcome"], "failed");
        assert_eq!(lines[1]["exit_code"], code);
        assert!(lines[1]["error"].as_str().unwrap().contains("stage budget"));
    }

    #[test]
    fn a_run_refused_before_it_started_writes_nothing() {
        let run = Harness::new();
        run.events.end(&Err(FocrError::Usage("refused".into())));
        assert!(run.lines().is_empty());
    }

    #[test]
    fn a_failing_destination_does_not_fail_the_batch() {
        let events = BatchEvents::new(Destination::Writer(Box::new(Failing)), Some(Box::new(|| 0)));
        events.start(&BatchRun {
            mode: BatchMode::Images,
            total: 1,
            threads: 1,
            model_path: Path::new("m"),
            model_id: None,
            backend: "scalar",
            decode_mode: "conservative_recipe",
        });
        assert!(events.lock().write_failed);
        // Later lines are dropped, not retried.
        events.image_ended(1, Path::new("a.png"), None);
        events.end(&Ok(()));
    }

    #[test]
    fn a_destination_that_cannot_be_created_is_a_usage_error() {
        let err = BatchEvents::open(Path::new("/nonexistent/dir/events.ndjson")).unwrap_err();
        assert!(matches!(err, FocrError::Usage(_)), "{err}");
        assert!(err.to_string().contains("--progress-events"), "{err}");
    }

    #[test]
    fn protected_destinations_are_unchanged_and_active_logs_cannot_be_truncated() {
        let dir = std::env::temp_dir().join(format!("focr-events-open-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("page.png");
        std::fs::write(&source, b"original image").unwrap();
        assert!(BatchEvents::open_protected(&source, std::slice::from_ref(&source)).is_err());
        assert_eq!(std::fs::read(&source).unwrap(), b"original image");

        let log = dir.join("events.ndjson");
        std::fs::write(&log, b"old progress").unwrap();
        let first = BatchEvents::open_protected(&log, &[source]).unwrap();
        assert_eq!(std::fs::metadata(&log).unwrap().len(), 0);
        first.start(&BatchRun {
            mode: BatchMode::Images,
            total: 2,
            threads: 1,
            model_path: Path::new("model.focrq"),
            model_id: None,
            backend: "scalar",
            decode_mode: "conservative_recipe",
        });
        let written = std::fs::read(&log).unwrap();
        assert!(BatchEvents::open(&log).is_err());
        assert_eq!(std::fs::read(&log).unwrap(), written);
        drop(first);
        let next = BatchEvents::open(&log).unwrap();
        assert_eq!(std::fs::metadata(&log).unwrap().len(), 0);
        drop(next);
    }

    #[test]
    fn the_schema_declares_every_event_kind() {
        let schema = schema();
        let declared = schema["event_fields"].as_object().expect("event_fields");
        for kind in BATCH_EVENT_KINDS {
            assert!(declared.contains_key(*kind), "{kind}");
        }
        assert_eq!(declared.len(), BATCH_EVENT_KINDS.len());
    }
}
