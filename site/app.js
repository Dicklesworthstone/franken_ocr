// Playground orchestration (main thread): UI state, worker protocol with
// request correlation + watchdogs, crash breadcrumbs, and result rendering.
// No frameworks, no bundler, no CDN — everything is same-origin.
import { MODELS, totalBytes } from "./model-manifest.js?v=@SITEV@";

const $ = (id) => document.getElementById(id);

// ── crash breadcrumbs ───────────────────────────────────────────────────────
// The worker posts {type:"stage"} BEFORE each dangerous step; committing it
// synchronously to localStorage means a jetsam/OOM kill still leaves evidence.
// On next boot, a breadcrumb naming a hydration stage suppresses auto-load.
const CRUMB_KEY = "focr-last-stage";
const lastCrumb = localStorage.getItem(CRUMB_KEY);

// ── worker plumbing ─────────────────────────────────────────────────────────
const worker = new Worker(`./engine-worker.js?v=@SITEV@`, { type: "module" });
let nextId = 1;
const pending = new Map(); // id -> {resolve, reject, timer}

// Watchdogs catch "never", not "slow" — generous ceilings per call type.
// recognize: hard archive pages measured at up to ~15 min in-tab (int4 wasm), so the ceiling is 30 min.
const CEILINGS_MS = { init: 60_000, load: 10 * 60_000, recognize: 30 * 60_000 };

class WorkerUnavailableError extends Error {}

function call(type, payload = {}, transfer = []) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    const ceiling = CEILINGS_MS[type] ?? 60_000;
    const timer = setTimeout(() => {
      pending.delete(id);
      reject(
        new WorkerUnavailableError(`${type}: no reply within ${ceiling / 1000}s (worker hung or killed)`),
      );
    }, ceiling);
    pending.set(id, { resolve, reject, timer });
    worker.postMessage({ id, type, ...payload }, transfer);
  });
}

worker.onmessage = ({ data }) => {
  if (data.type === "stage") {
    localStorage.setItem(CRUMB_KEY, data.stage);
    return;
  }
  if (data.type === "progress") {
    if (data.loadVersion === modelLoadVersion) onProgress(data);
    return;
  }
  if (data.type === "recognize-progress") {
    onRecognizeProgress(data);
    return;
  }
  const entry = pending.get(data.id);
  if (!entry) return;
  pending.delete(data.id);
  clearTimeout(entry.timer);
  if (data.type.endsWith(":err")) entry.reject(new Error(data.error));
  else entry.resolve(data);
};
worker.onerror = (event) => {
  const error = new WorkerUnavailableError(`Worker failed: ${event.message}`);
  for (const entry of pending.values()) {
    clearTimeout(entry.timer);
    entry.reject(error);
  }
  pending.clear();
  setStatus(error.message, "err");
};

// ── UI state ────────────────────────────────────────────────────────────────
// Baidu Unlimited-OCR is the default lane: it is the headline capability, and
// the <select> in index.html lists it first with `selected` to match.
let modelId = "unlimited-ocr";
let model = MODELS[modelId];
let engineReady = false;
let modelLoadVersion = 0;
let busy = false;
let currentImage = null; // {bytes: ArrayBuffer, url: objectURL, name}
let lastResult = null;
let input = null; // identity of the latest accepted input, including while it opens
let previewRequest = 0;

function setStatus(text, cls = "") {
  const el = $("status");
  el.textContent = text;
  el.className = `status ${cls}`;
}

function fmtMB(n) {
  return (n / 1048576).toFixed(1);
}

// rolling throughput window for rate + ETA
const rateWindow = [];
function onProgress({ loaded, total, fromCache }) {
  $("progress-wrap").hidden = false;
  $("progress-bar").style.width = `${(loaded / total) * 100}%`;
  if (fromCache) {
    $("progress-text").textContent = `reading cache · ${fmtMB(loaded)} / ${fmtMB(total)} MB`;
    return;
  }
  const now = performance.now();
  rateWindow.push([now, loaded]);
  while (rateWindow.length > 2 && now - rateWindow[0][0] > 5000) rateWindow.shift();
  let rate = 0;
  if (rateWindow.length > 1) {
    const [t0, b0] = rateWindow[0];
    rate = (loaded - b0) / ((now - t0) / 1000) || 0;
  }
  const eta = rate > 0 ? Math.ceil((total - loaded) / rate) : null;
  $("progress-text").textContent =
    `${fmtMB(loaded)} / ${fmtMB(total)} MB` +
    (rate > 0 ? ` · ${fmtMB(rate)} MB/s${eta !== null ? `, ~${eta}s left` : ""}` : "");
}

// ── live recognize progress ────────────────────────────────────────────────
//
// The same #progress-wrap/#progress-bar/#progress-text the download uses — the
// two never overlap in time (you cannot recognize before the model has loaded),
// and each one resets the elements when it starts.
//
// The bar is an ESTIMATE and says so: only the vision block count is a real
// denominator. Decode is the honest problem — the model stops at EOS, which is
// unknowable in advance — so token progress is mapped against a typical output
// length for the model and CAPPED at 99% until the result actually lands.
// Better a bar that finishes early than one that lies about being done.
const STAGE_WEIGHTS = { preprocess: 0.03, vision: 0.42, prefill: 0.05, decode: 0.5 };
// Typical emitted-token counts, measured on the sample pages. Undershooting is
// visible as a bar that sits at 99%; overshooting stalls it. Neither is a lie
// while the label says "estimated".
const EST_TOKENS = { "unlimited-ocr": 1600, tromr: 300, "got-ocr2": 700, smolvlm2: 300 };
const STAGE_LABELS = {
  preprocess: "Preparing the image",
  vision: "Vision encoder",
  prefill: "Reading the prompt",
  decode: "Reading the page",
  postprocess: "Assembling the result",
};

let recognizeProgress = null;

// Document-walk state. `documentIndex` is the page being read (null when the
// run is a single image), so the bar can show the DOCUMENT's progress rather
// than restarting from zero on every page.
let documentIndex = null;
let documentTotal = 0;
let documentDone = 0;
let pagesVisited = 0;
let cancelled = false;
let workerCanInterrupt = false;
let cancelWord = null; // shared with the worker for one Run, including all selected pages

function resetRecognizeProgress() {
  recognizeProgress = { staff: 0, staves: 1, done: 0, stage: null };
}

// Fraction (0..1) completed WITHIN one stage.
function withinStage(stage, current, total) {
  if (stage === "decode") {
    const est = EST_TOKENS[modelId] ?? 1600;
    // A determinate cap tighter than the estimate (TrOMR's 256-step ceiling)
    // is the better denominator — it cannot be exceeded.
    const denom = total > 0 ? Math.min(total, est) : est;
    return Math.min(current / denom, 1);
  }
  return total > 0 ? Math.min(current / total, 1) : 0;
}

// Fraction (0..1) of ONE staff's whole arc completed, from the stage weights.
function stageFraction(stage, current, total) {
  if (stage === "postprocess") return 1;
  let done = 0;
  for (const [name, weight] of Object.entries(STAGE_WEIGHTS)) {
    if (name === stage) break;
    done += weight;
  }
  return done + (STAGE_WEIGHTS[stage] ?? 0) * withinStage(stage, current, total);
}

function onRecognizeProgress({ stage, current, total }) {
  if (!recognizeProgress) resetRecognizeProgress();
  if (stage === "staff") {
    // TrOMR pages recognize staff by staff; each staff replays the whole
    // preprocess→vision→decode arc, so scope the estimate into its slot
    // instead of letting the bar march back to zero N times.
    recognizeProgress.staff = current;
    recognizeProgress.staves = Math.max(total, 1);
    recognizeProgress.stage = "staff";
    recognizeProgress.done = current / recognizeProgress.staves;
    paintRecognizeProgress(`Staff ${current + 1} of ${recognizeProgress.staves}`);
    return;
  }
  const { staff, staves } = recognizeProgress;
  const within = stageFraction(stage, current, total);
  // Monotonic: a stage arriving out of order must never rewind the bar.
  recognizeProgress.done = Math.max(recognizeProgress.done, (staff + within) / staves);
  recognizeProgress.stage = stage;

  const label = STAGE_LABELS[stage] ?? stage;
  let detail = label;
  if (stage === "vision" && total > 0) {
    detail = `${label} · block ${current}/${total}`;
  } else if (stage === "decode") {
    // The decode-LOCAL estimate, not the overall bar: "412 tokens (~34%)"
    // answers "how far through the reading am I".
    const pct = Math.round(withinStage(stage, current, total) * 100);
    detail = `${label} · ${current} token${current === 1 ? "" : "s"} (~${pct}%)`;
  } else if (stage === "prefill" && total > 0) {
    detail = `${label} · ${total} tokens`;
  } else if (stage === "preprocess") {
    detail = `${label}…`;
  }
  if (staves > 1) detail += ` · staff ${staff + 1}/${staves}`;
  paintRecognizeProgress(detail);
}

function paintRecognizeProgress(detail) {
  // On a document walk the headline number is the DOCUMENT's — pages already
  // finished plus how far into the current page we are. Without that second
  // term a 40-page run would sit frozen for minutes at a time, which reads as
  // a hang. Capped at 99: only the returned result may show a full bar.
  const page = recognizeProgress?.done ?? 0;
  const overall =
    documentIndex === null || documentTotal === 0 ? page : (pagesVisited + page) / documentTotal;
  const pct = Math.min(Math.round(overall * 100), 99);
  $("progress-wrap").hidden = false;
  $("progress-bar").style.width = `${pct}%`;
  const prefix =
    documentIndex === null
      ? ""
      : `Page ${pageLedger[documentIndex]?.page ?? documentIndex + 1} of ${currentPdf.pages} · ${documentDone} done · `;
  $("progress-text").textContent = `${prefix}${pct}% (estimated) · ${detail}`;
}

function hideRecognizeProgress() {
  recognizeProgress = null;
  // Clear the document context too. A run that ended early (a fatal page error)
  // would otherwise leave `documentIndex` pointing into the old ledger and
  // prefix the NEXT single-image run with "Page 7 of 40".
  documentIndex = null;
  $("progress-wrap").hidden = true;
  $("progress-bar").style.width = "0%";
  $("progress-text").textContent = "";
}

// ── model selection ─────────────────────────────────────────────────────────
// Per-lane specimens. Every one of these ships in site/assets, so the sample
// button never depends on the network beyond this origin.
const SAMPLES = {
  "unlimited-ocr": "sample-doc.png",
  tromr: "sample-staff.png",
  "got-ocr2": "sample-table.png",
  smolvlm2: "sample-photo.png",
};
// Short names for the result meta line. An unknown id falls back to itself.
const SHORT_NAMES = {
  "unlimited-ocr": "Unlimited-OCR",
  tromr: "TrOMR",
  "got-ocr2": "GOT-OCR2",
  smolvlm2: "SmolVLM2",
};
// MusicXML has no useful rendered view, so the toggle is hidden for it.
const isMusic = (id) => id === "tromr";

function refreshModelUi() {
  const mb = totalBytes(model) / 1048576;
  $("model-size").textContent = mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${mb.toFixed(0)} MB`;
  $("consent-text").textContent =
    `This downloads the ${$("model-size").textContent} ${model.label} model into your ` +
    `browser's cache. Interrupted downloads resume when you retry. Once verified, the model works offline.` +
    (model.desktopOnly
      ? " It needs several GB of memory to hydrate, so it is desktop-only and the download is large."
      : "") +
    " Continue?";
  // The question box belongs to one lane; showing it anywhere else would
  // promise something the other three models cannot do.
  $("question-wrap").hidden = modelId !== "smolvlm2";
}

$("model-select").addEventListener("change", (e) => {
  ++modelLoadVersion;
  ++restoreVersion;
  modelId = e.target.value;
  model = MODELS[modelId];
  $("progress-wrap").hidden = true;
  engineReady = false; // a different model must be loaded before running
  $("load-model").disabled = false;
  $("consent").hidden = true;
  refreshModelUi();
  setStatus(`Selected ${model.label}. Load the model to begin.`);
  refreshRunButton();
});

// ── boot ────────────────────────────────────────────────────────────────────
async function boot() {
  // A soft reload restores the <select>'s previous value, which would otherwise
  // disagree with `modelId`. The control on screen is the truth; adopt it.
  const restored = $("model-select").value;
  if (MODELS[restored]) {
    modelId = restored;
    model = MODELS[modelId];
  }
  refreshModelUi();
  if (lastCrumb && ["download", "stage-weights", "hydrate"].includes(lastCrumb)) {
    setStatus(
      `The last visit ended during "${lastCrumb}". If this keeps happening, use the reset page.`,
      "warn",
    );
    $("reset-hint").hidden = false;
  }
  try {
    const { info, sharedCancel } = await call("init");
    workerCanInterrupt = sharedCancel === true;
    $("route").textContent = `${info.detected_tier} / ${info.dense_route}`;
    setStatus("Engine ready. Load the model to begin.", "ok");
    $("load-model").disabled = false;
  } catch (err) {
    setStatus(`Engine failed to start: ${err.message}`, "err");
  }
}

// ── model loading (consent-gated) ───────────────────────────────────────────
$("load-model").addEventListener("click", () => {
  $("consent").hidden = false;
  $("load-model").disabled = true;
});
$("consent-no").addEventListener("click", () => {
  $("consent").hidden = true;
  $("load-model").disabled = false;
});
$("consent-yes").addEventListener("click", async () => {
  $("consent").hidden = true;
  // The worker serializes loads. A user can select a different model while an
  // earlier download is running, so only the latest request can enable OCR.
  const loadVersion = ++modelLoadVersion;
  engineReady = false;
  rateWindow.length = 0;
  refreshRunButton();
  setStatus("Downloading + verifying model…");
  try {
    const r = await call("load", { model: modelId, loadVersion });
    if (loadVersion !== modelLoadVersion) return;
    engineReady = true;
    $("progress-wrap").hidden = true;
    $("license").textContent = r.license;
    setStatus(`Model ready (${r.model_id}, int8 route: ${r.route}). Drop an image.`, "ok");
    $("drop").classList.add("armed");
    refreshRunButton();
  } catch (err) {
    if (loadVersion !== modelLoadVersion) return;
    $("progress-wrap").hidden = true;
    // wasm memory never shrinks, so an allocation failure usually means an
    // earlier model's pages are still held; a fresh tab starts clean.
    const oom = /memory allocation failed|cannot reserve/.test(err.message);
    setStatus(
      `Model load failed: ${err.message}` +
        (oom ? " Reload this tab and load the model first; the download is cached." : ""),
      "err",
    );
    $("load-model").disabled = false;
  }
});

$("clear-cache").addEventListener("click", async () => {
  const { clearModelCache } = await import(`./loader.js?v=@SITEV@`);
  await clearModelCache();
  localStorage.removeItem(CRUMB_KEY);
  setStatus("Model cache cleared.", "ok");
});

// ── image input: picker, drag-drop, paste, sample, PDF ─────────────────────
// A PDF keeps its bytes in the worker, where pages rasterize on demand through
// the same pure-Rust renderer the CLI uses, and the resulting PNG feeds the
// ordinary recognize path unchanged.
let currentPdf = null; // {name, pages}

async function acceptPdf(file, selection) {
  try {
    const bytes = await file.arrayBuffer();
    if (input !== selection) return;
    // The worker keeps the bytes for the whole document; nothing re-sends them
    // per page.
    const { info } = await call("pdf-open", { bytes }, [bytes]);
    if (input !== selection) return;
    currentPdf = { name: file.name, pages: info.pages, embeddedText: info.embeddedText === true, sha256: info.sha256 };
    $("pdf-count").textContent = String(info.pages);
    $("pdf-page").max = String(info.pages);
    $("pdf-page").value = "1";
    $("pdf-bar").hidden = false;
    // Render the first page BEFORE the summary, so the summary is what the
    // reader is left looking at rather than a transient "rendering…" line.
    const shown = await loadPdfPage(1);
    if (input !== selection) return;
    if (shown) {
      setStatus(`PDF opened: ${info.pages} page(s). Recognize reads the whole document.`, "ok");
    }
    refreshRunButton();
  } catch (err) {
    if (input !== selection) return;
    currentPdf = null;
    $("pdf-bar").hidden = true;
    setStatus(`PDF failed to open: ${err.message}`, "err");
  }
}

async function loadPdfPage(pageNo) {
  if (!currentPdf || busy) return false;
  const pdf = currentPdf;
  const request = ++previewRequest;
  const current = () => request === previewRequest && pdf === currentPdf && !busy;
  setStatus(`Rendering PDF page ${pageNo}…`);
  try {
    const { png } = await call("pdf-render-page", { page: pageNo });
    const blob = new Blob([png], { type: "image/png" });
    const bytes = await blob.arrayBuffer();
    if (!current()) return false;
    if (currentImage?.url) URL.revokeObjectURL(currentImage.url);
    const stem = pdf.name.replace(/\.pdf$/i, "");
    currentImage = {
      bytes,
      url: URL.createObjectURL(blob),
      name: `${stem}_p${pageNo}.png`,
    };
    showPreview();
    setStatus(`Page ${pageNo} of ${currentPdf.pages} shown.`, "ok");
    refreshRunButton();
    return true;
  } catch (err) {
    if (current()) {
      setStatus(`Page ${pageNo}: ${err.message}. Recognize can still read other pages.`, "warn");
    }
    return false;
  }
}

// ── page selection ─────────────────────────────────────────────────────────
// Same grammar as the CLI's `--pages`: a comma-separated list of 1-based pages
// and inclusive ranges. Empty means the whole document.
function selectedPages() {
  const total = currentPdf?.pages ?? 0;
  if (!total) return [];
  const spec = ($("pdf-range")?.value ?? "").trim();
  if (!spec) return Array.from({ length: total }, (_, i) => i + 1);

  // Out-of-range and malformed pages THROW rather than being dropped, matching
  // `pdf::select_pages` in the engine and the documented CLI behavior. Silently
  // ignoring "9" on a 3-page document leaves the reader believing page 9 was
  // read; the error names the real count instead.
  const bad = (what) => {
    throw new Error(
      `Pages "${spec}": ${what} (expected 1-based pages/ranges like "1,5-9"; ` +
        `this document has ${total} page(s))`,
    );
  };
  const one = (tok) => {
    const t = tok.trim();
    if (!/^\d+$/.test(t)) bad(`unparseable page "${t}"`);
    const n = Number(t);
    if (n === 0) bad("page 0 (pages are 1-based)");
    if (n > total) bad(`page ${n} is out of range`);
    return n;
  };
  const wanted = new Set();
  for (const part of spec.split(",")) {
    const piece = part.trim();
    if (!piece) bad("empty element");
    const dash = piece.indexOf("-");
    if (dash > 0) {
      const lo = one(piece.slice(0, dash));
      const hi = one(piece.slice(dash + 1));
      if (lo > hi) bad(`reversed range "${piece}"`);
      for (let p = lo; p <= hi; p++) wanted.add(p);
    } else {
      wanted.add(one(piece));
    }
  }
  return [...wanted].sort((a, b) => a - b);
}

/// Mirrors `pdf::is_fatal_to_document`: does this end the whole walk, or just
/// this page? The worker prefixes engine errors with the failing stage, and a
/// cancelled run is signalled by the `cancelled` flag rather than the message.
///
/// Kept to the same three classes the engine uses. A timeout is deliberately
/// NOT here — the stage budget is per-forward, so one slow page is a skip.
/// Matching on text is a weaker test than the engine's typed check, so it is
/// deliberately narrow: over-matching would abort a document for a page-level
/// problem, which is the more damaging direction to be wrong in.
function isFatalToDocument(message) {
  return /no model loaded|model (artifact )?(was )?not found|format or version mismatch|cancell?ed/i.test(
    message,
  );
}

// Exposed for site/harness/pdf-document.mjs so the page-range grammar is tested
// against THIS implementation rather than a copy of it that can drift.
window.__focrSelectedPages = selectedPages;

// ── per-page ledger ────────────────────────────────────────────────────────
// One row per page: what happened, and why if it did not. A page that cannot be
// rasterized is recorded and skipped — one JPEG-2000 page in a 300-page scan
// must not throw away the other 299.
let pageLedger = []; // [{page, state, chars, ms, reason, output}]

let restoreVersion = 0;
let documentRun = null; // bound to the open file, model, question and selected pages

function documentQuestion() {
  return modelId === "smolvlm2" ? $("question").value.trim() : "";
}

function canContinue() {
  if (!documentRun || documentRun.pdf !== currentPdf || documentRun.model !== modelId ||
      documentRun.question !== documentQuestion() || !pageLedger.some(row => row.state === "done") ||
      !pageLedger.some(row => row.state !== "done")) return false;
  try {
    const pages = selectedPages();
    return pages.length === pageLedger.length && pages.every((page, i) => page === pageLedger[i].page);
  } catch {
    return false;
  }
}

async function pdfIdentity(pdf) {
  if (!pdf.sha256) {
    const result = await call("pdf-identity");
    if (!/^[0-9a-f]{64}$/.test(result.sha256)) throw new Error("invalid PDF identity from worker");
    pdf.sha256 = result.sha256;
  }
  return pdf.sha256;
}

const PROGRESS_FORMAT = "franken_ocr.browser-pdf-progress.v1";

$("save-progress").addEventListener("click", async () => {
  if (busy || !canContinue()) return;
  const run = documentRun;
  const pdf = currentPdf;
  const selected = pageLedger.map(row => row.page);
  const completed = pageLedger.filter(row => row.state === "done")
    .map(({ page, output, ms }) => ({ page, output, ms }));
  try {
    const saved = {
      format: PROGRESS_FORMAT, model: run.model, weights: model.weights.sha256,
      decodeGuard: model.decodeGuard ?? 0, question: run.question, selected, completed,
      elapsed: run.elapsed, pdf: await pdfIdentity(pdf),
    };
    saveBlob(new Blob([JSON.stringify(saved)], { type: "application/json" }),
      pdf.name.replace(/\.pdf$/i, "") + ".focr-progress.json");
  } catch (error) {
    setStatus(`Could not save progress: ${error.message}`, "err");
  }
});

$("restore-pdf").addEventListener("click", () => { if (!busy) $("progress-file").click(); });
$("progress-file").addEventListener("change", async event => {
  const picker = event.target;
  const file = picker.files?.[0];
  picker.value = "";
  if (!file || busy || !currentPdf) return;
  const version = ++restoreVersion;
  const pdf = currentPdf;
  const current = () => version === restoreVersion && pdf === currentPdf && !busy;
  try {
    const saved = JSON.parse(await file.text());
    if (!current()) return;
    if (saved?.format !== PROGRESS_FORMAT) throw new Error("unrecognized progress file");
    if (saved.model !== modelId || saved.weights !== model.weights.sha256 ||
        saved.decodeGuard !== (model.decodeGuard ?? 0)) {
      throw new Error("model or decode settings differ from the saved run");
    }
    if (typeof saved.question !== "string" || saved.question.length > 200 ||
        (modelId !== "smolvlm2" && saved.question !== "")) throw new Error("invalid saved question");
    if (saved.pdf !== await pdfIdentity(pdf)) throw new Error("this progress belongs to a different PDF");
    if (!current()) return;

    restorePageResults(pdf, saved);
    setStatus(`Restored ${saved.completed.length} of ${saved.selected.length} pages from the progress file.`, "ok");
  } catch (error) {
    if (current()) setStatus(`Could not restore progress: ${error.message}`, "err");
  }
});

function restorePageResults(pdf, saved) {
  const { selected, completed, elapsed } = saved;
  if (!Number.isFinite(elapsed) || elapsed < 0 || !Array.isArray(selected) ||
      !selected.length || selected.length > pdf.pages || selected.some((p, i) =>
        !Number.isInteger(p) || p < 1 || p > pdf.pages || (i > 0 && p <= selected[i - 1]))) {
    throw new Error("invalid saved page selection");
  }
  if (!Array.isArray(completed) || !completed.length || completed.length > selected.length) {
    throw new Error("invalid completed pages");
  }
  const rows = new Map(selected.map(page => [page, { page, state: "queued" }]));
  for (const item of completed) {
    const row = rows.get(item?.page);
    if (!row || row.state === "done" || typeof item.output !== "string" ||
        !Number.isFinite(item.ms) || item.ms < 0) throw new Error("invalid completed page");
    Object.assign(row, { state: "done", output: item.output, chars: item.output.length, ms: item.ms });
  }
  // Publish only after every record and the source identity are validated.
  $("pdf-range").value = selected.length === pdf.pages ? "" : selected.join(",");
  $("question").value = saved.question;
  pageLedger = [...rows.values()];
  documentRun = { pdf, model: modelId, question: saved.question, elapsed,
    lastPageResult: { model_id: modelId, output: completed.at(-1).output } };
  paintLedger();
  presentDocument();
  refreshRunButton();
}

async function pageScope(pdf) {
  const modelKey = modelId, weights = model.weights.sha256, guard = model.decodeGuard ?? 0;
  const question = documentQuestion();
  const variant = JSON.stringify(["@SITEV@".split("-")[0], ...(model.sidecars ?? []).map(s => s.sha256)]);
  return { pdf: await pdfIdentity(pdf), model: modelKey, weights, variant, guard, question };
}

function pageStorage() {
  return import("./page-storage.js?v=@SITEV@");
}

function storageNote(message) {
  $("page-storage-note").textContent = message;
}

$("recover-local").addEventListener("click", async () => {
  if (busy || !currentPdf) return;
  const pdf = currentPdf;
  const version = ++restoreVersion;
  try {
    const selected = selectedPages();
    const scope = await pageScope(pdf);
    const completed = await (await pageStorage()).readPages(scope, selected);
    if (version !== restoreVersion || pdf !== currentPdf || busy ||
        scope.question !== documentQuestion() || selected.join() !== selectedPages().join()) return;
    if (!completed.length) {
      storageNote("No saved pages for this PDF, model, question and selection.");
      return;
    }
    restorePageResults(pdf, { selected, completed, question: scope.question,
      elapsed: completed.reduce((sum, row) => sum + row.ms, 0) });
    storageNote(`Restored ${completed.length} of ${selected.length} pages saved on this device.`);
  } catch (error) {
    if (version === restoreVersion && pdf === currentPdf) storageNote(`Could not restore local pages: ${error.message}`);
  }
});

$("forget-local").addEventListener("click", async () => {
  if (busy || !currentPdf) return;
  const pdf = currentPdf;
  ++restoreVersion;
  try {
    const hash = await pdfIdentity(pdf);
    if (pdf !== currentPdf || busy) return;
    await (await pageStorage()).forgetPages(hash);
    if (pdf === currentPdf) storageNote("Removed this PDF’s saved pages from this device.");
  } catch (error) {
    if (pdf === currentPdf) storageNote(`Could not remove saved pages: ${error.message}`);
  }
});

function resetLedger(pages) {
  pageLedger = pages.map((page) => ({ page, state: "queued" }));
  paintLedger();
}

function paintLedger() {
  const host = $("page-ledger");
  if (!host) return;
  host.hidden = pageLedger.length === 0;
  host.innerHTML = "";
  for (const row of pageLedger) {
    const li = document.createElement("li");
    li.className = `ledger-row ledger-${row.state}`;
    const num = document.createElement("span");
    num.className = "ledger-num";
    num.textContent = String(row.page);
    const what = document.createElement("span");
    what.className = "ledger-what";
    if (row.state === "done") {
      what.textContent = `${row.chars.toLocaleString()} characters · ${(row.ms / 1000).toFixed(1)}s`;
    } else if (row.state === "skipped" || row.state === "failed") {
      what.textContent = `${row.state}: ${row.reason}`;
    } else if (row.state === "cancelled") {
      what.textContent = "cancelled";
    } else if (row.state === "running") {
      what.textContent = "reading…";
    } else {
      what.textContent = "queued";
    }
    li.append(num, what);
    host.appendChild(li);
  }
}

/// The whole document's text, with page markers — the shape the CLI writes.
///
/// Markdown pages concatenate into one valid document; MusicXML pages do not
/// (each is a complete XML document), so that lane gets plain-text separators
/// and the download is named `.txt` rather than pretending to be a score file.
function ledgerDocument(music) {
  return pageLedger
    .filter((r) => ["done", "skipped", "failed"].includes(r.state))
    .map((r) => {
      const label = r.state === "done" ? `page ${r.page}` : `page ${r.page} ${r.state}: ${r.reason}`;
      const header = music ? `===== ${label} =====` : `<!-- ${label} -->`;
      return r.state === "done" ? `${header}\n\n${r.output}` : header;
    })
    .join("\n\n");
}

$("pdf-load").addEventListener("click", () => {
  const n = Math.max(1, Math.min(Number($("pdf-page").value) || 1, currentPdf?.pages ?? 1));
  $("pdf-page").value = String(n);
  loadPdfPage(n);
});

function clearResult() {
  lastResult = null;
  $("result-wrap").hidden = true;
}

async function acceptFile(file) {
  if (!file) return;
  if (busy) {
    setStatus("Finish or cancel the current recognition before opening another file.", "warn");
    return;
  }
  const isPdf = file.type === "application/pdf" || /\.pdf$/i.test(file.name);
  if (!isPdf && !/^image\/(png|jpe?g)$/.test(file.type)) {
    setStatus("PNG, JPEG, or PDF only.", "warn");
    return;
  }
  if (input?.isPdf) call("pdf-close").catch(() => {});
  const selection = { isPdf };
  input = selection;
  currentPdf = null;
  documentRun = null;
  storageNote("");
  if (currentImage?.url) URL.revokeObjectURL(currentImage.url);
  currentImage = null;
  $("preview").removeAttribute("src");
  $("preview").hidden = true;
  $("overlay").hidden = true;
  $("drop-hint").hidden = false;
  $("pdf-bar").hidden = true;
  $("pdf-text-result").hidden = true;
  $("pdf-text-output").textContent = "";
  $("pdf-range").value = "";
  clearResult();
  resetLedger([]);
  refreshRunButton();
  if (isPdf) return acceptPdf(file, selection);
  try {
    const bytes = await file.arrayBuffer();
    if (input !== selection) return;
    currentImage = { bytes, url: URL.createObjectURL(file), name: file.name };
    showPreview();
    refreshRunButton();
  } catch (err) {
    if (input === selection) setStatus(`Image failed to open: ${err.message}`, "err");
  }
}

$("file-input").addEventListener("change", (e) => acceptFile(e.target.files[0]));
const drop = $("drop");
drop.addEventListener("click", () => $("file-input").click());
drop.addEventListener("dragover", (e) => {
  e.preventDefault();
  drop.classList.add("over");
});
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  acceptFile(e.dataTransfer.files[0]);
});
document.addEventListener("paste", (e) => {
  const item = [...e.clipboardData.items].find((i) => i.type.startsWith("image/"));
  if (item) acceptFile(item.getAsFile());
});
$("sample").addEventListener("click", async () => {
  const name = SAMPLES[modelId] ?? "sample-doc.png";
  const resp = await fetch(`./assets/${name}?v=@SITEV@`);
  const blob = await resp.blob();
  acceptFile(new File([blob], name, { type: "image/png" }));
});

function showPreview() {
  const img = $("preview");
  img.src = currentImage.url;
  img.hidden = false;
  $("drop-hint").hidden = true;
  $("overlay").hidden = true;
}

function refreshRunButton() {
  $("run").disabled = !(engineReady && (currentPdf || currentImage) && !busy);
  $("continue-pdf").hidden = busy || !canContinue();
  $("continue-pdf").disabled = !engineReady;
  $("save-progress").hidden = $("continue-pdf").hidden;
  $("extract-pdf-text").hidden = !currentPdf?.embeddedText;
  $("extract-pdf-text").disabled = busy;
  $("restore-pdf").disabled = busy;
  $("local-page-controls").hidden = !currentPdf || typeof indexedDB === "undefined";
  for (const id of ["keep-local", "recover-local", "forget-local"]) $(id).disabled = busy;
}

$("extract-pdf-text").addEventListener("click", async () => {
  if (busy || !currentPdf?.embeddedText) return;
  let pages;
  try { pages = selectedPages(); }
  catch (error) { setStatus(error.message, "err"); return; }
  busy = true;
  cancelled = false;
  ++previewRequest;
  ++restoreVersion;
  $("cancel").hidden = false;
  $("model-select").disabled = true;
  $("pdf-text-result").hidden = true;
  $("pdf-text-output").textContent = "";
  refreshRunButton();

  const sections = [];
  let withText = 0;
  let firstError = "";
  let fatal = "";
  try {
    for (const page of pages) {
      if (cancelled) break;
      setStatus(`Reading embedded text on page ${page} of ${currentPdf.pages}…`);
      let body;
      try {
        const { text } = await call("pdf-embedded-text", { page });
        if (text.trim()) { body = text; withText++; }
        else body = "[No embedded text on this page.]";
      } catch (error) {
        body = `[Could not extract text: ${error.message}]`;
        if (error instanceof WorkerUnavailableError) fatal = `Page ${page}: ${error.message}`;
        else firstError ||= `Page ${page}: ${error.message}`;
      }
      sections.push(pages.length === 1 ? body : `===== Page ${page} =====\n\n${body}`);
      if (fatal) break;
    }
    $("pdf-text-output").textContent = sections.join("\n\n");
    $("pdf-text-result").hidden = sections.length === 0;
    const progress = `Read embedded text on ${withText} of ${pages.length} selected pages.`;
    const detail = fatal || firstError || (!withText && !cancelled ? "Use Recognize to read scanned pages." : "");
    setStatus([cancelled || fatal ? "Stopped." : "", progress, detail].filter(Boolean).join(" "),
      fatal || firstError || cancelled || !withText ? "warn" : "ok");
  } finally {
    busy = false;
    $("model-select").disabled = false;
    $("cancel").hidden = true;
    refreshRunButton();
  }
});
$("save-pdf-text").addEventListener("click", () => {
  if (!currentPdf || $("pdf-text-result").hidden) return;
  saveBlob(new Blob([$("pdf-text-output").textContent], { type: "text/plain;charset=utf-8" }),
    currentPdf.name.replace(/\.pdf$/i, "") + "-text.txt");
});

// ── recognition ─────────────────────────────────────────────────────────────
$("run").addEventListener("click", () => startRecognition(false));
$("continue-pdf").addEventListener("click", () => startRecognition(true));
$("pdf-range").addEventListener("input", refreshRunButton);
$("question").addEventListener("input", refreshRunButton);

async function startRecognition(resume) {
  if (busy || !engineReady || (resume && !canContinue())) return;
  busy = true;
  ++restoreVersion;
  ++previewRequest;
  $("model-select").disabled = true;
  cancelled = false;
  cancelWord = workerCanInterrupt && window.crossOriginIsolated && typeof SharedArrayBuffer === "function"
    ? new Int32Array(new SharedArrayBuffer(Int32Array.BYTES_PER_ELEMENT))
    : null;
  refreshRunButton();
  $("cancel").hidden = false;
  resetRecognizeProgress();
  paintRecognizeProgress("Starting…");
  try {
    if (currentPdf) {
      await runDocument(resume);
    } else {
      await runSinglePage();
    }
  } catch (err) {
    if (cancelled) setStatus("Cancelled.", "warn");
    else setStatus(`Recognition failed: ${err.message}`, "err");
  } finally {
    busy = false;
    cancelWord = null;
    $("model-select").disabled = false;
    hideRecognizeProgress();
    $("cancel").hidden = true;
    refreshRunButton();
  }
}

function recognize(bytes, question) {
  return call("recognize", { bytes, question, cancelBuffer: cancelWord?.buffer }, [bytes]);
}

async function runSinglePage() {
  clearResult();
  setStatus("Recognizing… (all compute stays in this tab)");
  pageLedger = [];
  paintLedger();
  const bytes = currentImage.bytes.slice(0);
  // Only SmolVLM2 reads a question; the worker ignores it for the other lanes.
  const question = modelId === "smolvlm2" ? $("question").value.trim() : "";
  const { result, ms } = await recognize(bytes, question);
  if (cancelled) {
    setStatus("Cancelled.", "warn");
    return;
  }
  lastResult = { ...result, inputName: currentImage.name };
  renderResult(lastResult, ms);
  setStatus(`Done in ${(ms / 1000).toFixed(1)}s on this device.`, "ok");
}

/// Walk every selected page of the open document.
///
/// Sequential on purpose: one wasm engine, one forward at a time. Running pages
/// concurrently would not be faster and would multiply peak linear memory by the
/// number of pages in flight — which on the lane that already peaks near the
/// wasm32 ceiling is how you lose the tab.
async function runDocument(resume) {
  let pages;
  try {
    pages = selectedPages();
  } catch (err) {
    // A bad page spec is a usage error, reported before any work starts.
    setStatus(err.message, "warn");
    return;
  }
  if (!pages.length) {
    setStatus("That page selection matched no pages.", "warn");
    return;
  }
  const question = documentQuestion();
  if (resume) {
    pageLedger = pageLedger.map(row => row.state === "done" ? row : { page: row.page, state: "queued" });
    paintLedger();
  } else {
    clearResult();
    resetLedger(pages);
    documentRun = { pdf: currentPdf, model: modelId, question, lastPageResult: null, elapsed: 0 };
  }
  documentTotal = pages.length;
  documentDone = pageLedger.filter(row => row.state === "done").length;
  pagesVisited = documentDone;
  const started = performance.now();
  let storePage;
  if ($("keep-local").checked) {
    try {
      const scope = await pageScope(currentPdf);
      const storage = await pageStorage();
      storePage = row => storage.savePage(scope, row);
      // A manual progress file can seed local recovery before OCR continues.
      if (resume) for (const row of pageLedger) if (row.state === "done") await storePage(row);
      storageNote("Saving each completed page on this device.");
    } catch (error) {
      storePage = null;
      storageNote(`Local recovery unavailable: ${error.message}. OCR will continue.`);
    }
  }

  let failure = null;
  for (let i = 0; i < pages.length; i++) {
    if (cancelled) break;
    const page = pages[i];
    const row = pageLedger[i];
    if (row.state === "done") continue;
    row.state = "running";
    documentIndex = i;
    paintLedger();
    setStatus(`Page ${page} of ${currentPdf.pages} — ${documentDone} done`);

    // Render. A failure here is this page's problem, not the run's.
    let png;
    try {
      ({ png } = await call("pdf-render-page", { page }));
    } catch (err) {
      if (cancelled) break;
      if (err instanceof WorkerUnavailableError) {
        row.state = "failed";
        row.reason = err.message;
        failure = row;
        break;
      }
      row.state = "skipped";
      row.reason = err.message;
      pagesVisited++;
      paintLedger();
      continue;
    }
    if (cancelled) break;

    // Show the page being read.
    const blob = new Blob([png], { type: "image/png" });
    if (currentImage?.url) URL.revokeObjectURL(currentImage.url);
    const stem = currentPdf.name.replace(/\.pdf$/i, "");
    const bytes = await blob.arrayBuffer();
    if (cancelled) break;
    currentImage = {
      bytes,
      url: URL.createObjectURL(blob),
      name: `${stem}_p${page}.png`,
    };
    showPreview();

    const pageStarted = performance.now();
    try {
      resetRecognizeProgress();
      // One copy, transferred (see the note in acceptPdf). `bytes` itself stays
      // with `currentImage` for the preview, so it must not be the transferred
      // buffer — transferring detaches it.
      const owned = bytes.slice(0);
      const { result } = await recognize(owned, question);
      row.state = "done";
      row.output = result.output;
      row.chars = result.output.length;
      row.ms = performance.now() - pageStarted;
      documentDone++;
      documentRun.lastPageResult = result;
      if (storePage) {
        try { await storePage(row); }
        catch (error) {
          storePage = null;
          storageNote(`Local saving stopped: ${error.message}. Completed pages remain available in this tab.`);
        }
      }
    } catch (err) {
      if (cancelled) break;
      // A document-level failure ends the run; a page-level one skips the page.
      if (err instanceof WorkerUnavailableError || isFatalToDocument(err.message)) {
        row.state = "failed";
        row.reason = err.message;
        failure = row;
        break;
      }
      row.state = "skipped";
      row.reason = err.message;
    }
    pagesVisited++;
    paintLedger();
  }

  documentIndex = null;
  documentRun.elapsed += performance.now() - started;
  const seconds = documentRun.elapsed / 1000;
  const skipped = pageLedger.filter((r) => r.state === "skipped").length;
  const interrupted = pageLedger.find((row) => row.state === "running");
  if (cancelled && interrupted) interrupted.state = "cancelled";
  paintLedger();
  presentDocument();
  if (failure) {
    setStatus(
      `Page ${failure.page} failed after ${documentDone} of ${pages.length} pages: ${failure.reason}`,
      "err",
    );
    return;
  }
  setStatus(
    cancelled
      ? `Cancelled after ${documentDone} of ${pages.length} pages.`
      : `${documentDone} of ${pages.length} pages in ${seconds.toFixed(0)}s` +
          `${skipped ? ` · ${skipped} skipped` : ""}, entirely on this device.`,
    skipped || cancelled ? "warn" : "ok",
  );
}
function presentDocument() {
  const { lastPageResult, elapsed } = documentRun;
  if (!lastPageResult) return;
  const music = isMusic(lastPageResult.model_id) || Boolean(lastPageResult.music);
  const bundled = music && pageLedger.length > 1;
  lastResult = {
    ...lastPageResult, inputName: currentPdf.name, bundled,
    output: music && !bundled ? lastPageResult.output : ledgerDocument(music),
  };
  renderResult(lastResult, elapsed);
}

$("cancel").addEventListener("click", () => {
  if (!busy || cancelled) return;
  cancelled = true;
  if (cancelWord) {
    Atomics.store(cancelWord, 0, 1);
    setStatus("Cancelling at the next engine checkpoint…", "warn");
  } else {
    setStatus(
      currentPdf
        ? "Stopping after the current page. Any completed pages will be kept."
        : "Waiting for this image to finish. Its result will be discarded.",
      "warn",
    );
  }
});

function renderResult(result, ms) {
  $("result-wrap").hidden = false;
  $("output").textContent = result.output;

  // staff overlay on the preview
  const music = result.bundled ? null : result.music;
  const meta = [];
  if (music) {
    meta.push(`${music.staves.length} staff/staves recognized`);
    if (music.skips.length) meta.push(`${music.skips.length} skipped`);
    if (music.warnings.length) meta.push(`${music.warnings.length} sanity warning(s)`);
    drawOverlay(music);
  } else {
    // No music payload: name the lane and the size of what it wrote. Nothing
    // here assumes staves, so a document, a table or a caption all read right.
    meta.push(SHORT_NAMES[result.model_id] ?? result.model_id);
    meta.push(`${result.output.length.toLocaleString()} characters`);
  }
  $("result-meta").textContent = meta.join(" · ");

  // The staff legend and the sanity-warning footnote describe music and only
  // music; they stay hidden on every other lane.
  $("music-legend").hidden = !music;
  $("music-note").hidden = !music;

  // Downloads: raw bytes always, plus a styled self-contained page wherever a
  // rendered view exists.
  const musicLane = Boolean(music) || isMusic(result.model_id);
  $("download-xml").hidden = false;
  $("download-xml").textContent = result.bundled
    ? "Download .txt"
    : musicLane ? "Download .musicxml" : "Download .md";
  $("download-html").hidden = musicLane;

  // Rendered / Source. MusicXML has no rendered mode, so it keeps Source only.
  $("view-toggle").hidden = musicLane;
  if (musicLane) {
    setResultView("source", { silent: true });
  } else {
    // A sandboxed frame is same-origin-less, so the page cannot measure what it
    // drew. Estimate instead: a two-line caption should not sit in a 24rem box,
    // and a long page should stop growing and scroll like the <pre> does.
    const rows = (result.output.match(/<tr\b/gi) ?? []).length;
    const textLines = result.output.split("\n").filter((l) => l.trim()).length;
    const est = Math.min(Math.max(textLines * 1.9 + rows * 2.1 + 3, 10), 26);
    $("rendered").style.height = `${est.toFixed(1)}rem`;
    $("rendered").srcdoc = renderedDocument(result.output);
    setResultView(resultView);
  }

  const warnings = music?.warnings ?? [];
  const wl = $("warnings");
  wl.innerHTML = "";
  for (const w of warnings) {
    const li = document.createElement("li");
    li.textContent = `${w.kind} (part ${w.part}, measure ${w.measure}): ${w.detail}`;
    wl.appendChild(li);
  }
  for (const s of music?.skips ?? []) {
    const li = document.createElement("li");
    li.textContent = `staff ${s.index + 1} skipped: ${s.reason}`;
    wl.appendChild(li);
  }
}

function drawOverlay(music) {
  const img = $("preview");
  const canvas = $("overlay");
  if (!img.naturalWidth) return;
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  canvas.hidden = false;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = Math.max(2, canvas.width / 400);
  for (const s of music.staves) {
    const [x, y, w, h] = s.bbox;
    ctx.strokeStyle = "rgba(52, 211, 153, 0.9)";
    ctx.strokeRect(x, y, w, h);
  }
  for (const s of music.skips) {
    const [x, y, w, h] = s.bbox;
    ctx.strokeStyle = "rgba(248, 113, 113, 0.9)";
    ctx.strokeRect(x, y, w, h);
  }
}

// ── rendered result view ────────────────────────────────────────────────────
//
// The document models emit Markdown that EMBEDS raw <table> HTML: headings,
// image references, and table blocks with rowspan/colspan. Two rules govern
// what happens to those bytes.
//
// 1. They are model output, so they are untrusted. The rendered view lives in
//    an iframe with sandbox="" — no scripts, no same-origin, no forms — and the
//    embedded HTML is rewritten through a tag/attribute ALLOWLIST first, so
//    nothing but tables survives and no on* handler can exist by construction.
// 2. The Markdown itself is rendered by the small hand-written pass below
//    rather than by a library, because a CDN is not an option here and the
//    subset the models actually emit is this short.

const BLOCK_TAGS = new Set(["table", "thead", "tbody", "tfoot", "tr", "td", "th", "caption"]);
const BLOCK_ATTRS = new Set(["rowspan", "colspan"]);

function escapeHtml(s) {
  return s.replace(
    /[&<>"]/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c],
  );
}

// Rewrite an embedded HTML span down to the table allowlist. Anything outside
// it loses its tag and keeps only its text; script/style/iframe-class elements
// lose their contents too, since their text is not prose.
function sanitizeEmbedded(html) {
  let s = html.replace(/<!--[\s\S]*?-->/g, "");
  s = s.replace(/<(script|style|iframe|object|embed|noscript|template)\b[\s\S]*?<\/\1\s*>/gi, "");
  s = s.replace(
    /<(script|style|iframe|object|embed|noscript|template|link|meta|base)\b[^>]*>/gi,
    "",
  );
  return s.replace(
    /<(\/?)([a-zA-Z][a-zA-Z0-9-]*)((?:[^>"']|"[^"]*"|'[^']*')*)>/g,
    (_m, slash, name, attrs) => {
      const tag = name.toLowerCase();
      if (!BLOCK_TAGS.has(tag)) return ""; // unwrap: the text stays, the tag goes
      if (slash) return `</${tag}>`;
      const kept = [];
      for (const a of attrs.matchAll(
        /([a-zA-Z_:][-\w:.]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))/g,
      )) {
        const key = a[1].toLowerCase();
        if (!BLOCK_ATTRS.has(key)) continue; // this is what kills every on* handler
        const digits = (a[2] ?? a[3] ?? a[4] ?? "").replace(/\D/g, "").slice(0, 3);
        if (digits) kept.push(`${key}="${digits}"`);
      }
      return `<${tag}${kept.length ? ` ${kept.join(" ")}` : ""}>`;
    },
  );
}

function renderInline(text) {
  let t = escapeHtml(text);
  // Images never resolve client-side: the model writes references like
  // images/0.jpg into a directory that does not exist here. Say so plainly
  // instead of drawing a broken-image icon.
  t = t.replace(
    /!\[[^\]]*\]\([^)]*\)/g,
    '<span class="figure">figure (not extracted in-browser)</span>',
  );
  t = t.replace(/\[([^\]]*)\]\([^)]*\)/g, "$1");
  t = t.replace(/`([^`]+)`/g, "<code>$1</code>");
  t = t.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  t = t.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  return t;
}

function renderMarkdownBlocks(md) {
  const out = [];
  const lines = md.split("\n");
  let para = [];
  let list = null; // {tag, items}
  const flushPara = () => {
    if (para.length) out.push(`<p>${renderInline(para.join(" "))}</p>`);
    para = [];
  };
  const flushList = () => {
    if (list) out.push(`<${list.tag}>${list.items.join("")}</${list.tag}>`);
    list = null;
  };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (/^\s*```/.test(line)) {
      flushPara();
      flushList();
      const body = [];
      for (i++; i < lines.length && !/^\s*```/.test(lines[i]); i++) body.push(lines[i]);
      out.push(`<pre>${escapeHtml(body.join("\n"))}</pre>`);
      continue;
    }
    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      flushPara();
      flushList();
      const level = heading[1].length;
      out.push(`<h${level}>${renderInline(heading[2].trim())}</h${level}>`);
      continue;
    }
    const item = line.match(/^\s*(?:([-*+])|(\d+)[.)])\s+(.*)$/);
    if (item) {
      flushPara();
      const tag = item[1] ? "ul" : "ol";
      if (!list || list.tag !== tag) {
        flushList();
        list = { tag, items: [] };
      }
      list.items.push(`<li>${renderInline(item[3])}</li>`);
      continue;
    }
    if (/^\s*$/.test(line)) {
      flushPara();
      flushList();
      continue;
    }
    if (/^\s*([-*_])\s*\1\s*\1[\s\-*_]*$/.test(line)) {
      flushPara();
      flushList();
      out.push("<hr>");
      continue;
    }
    flushList();
    para.push(line.trim());
  }
  flushPara();
  flushList();
  return out.join("\n");
}

// Markdown outside the embedded HTML, embedded HTML passed through the
// allowlist. Splitting first keeps a <table> from being mangled by the
// paragraph pass, and keeps the Markdown from being trusted as HTML.
function renderMarkdown(source) {
  const parts = [];
  const re = /<table\b[\s\S]*?<\/table\s*>/gi;
  let cursor = 0;
  for (let m = re.exec(source); m; m = re.exec(source)) {
    parts.push(renderMarkdownBlocks(source.slice(cursor, m.index)));
    parts.push(`<div class="tbl">${sanitizeEmbedded(m[0])}</div>`);
    cursor = m.index + m[0].length;
  }
  parts.push(renderMarkdownBlocks(source.slice(cursor)));
  return parts.filter(Boolean).join("\n");
}

// One stylesheet, inlined in both the sandboxed preview and the downloadable
// page, so the two look identical and neither one fetches anything.
const RENDER_CSS = `
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body {
  margin: 0; padding: 1.15rem 1.25rem;
  background: #050a08; color: #cbd5e1;
  font: 400 15px/1.7 Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  -webkit-font-smoothing: antialiased;
}
h1, h2, h3, h4, h5, h6 { color: #e8eef2; font-weight: 800; letter-spacing: -0.02em;
  line-height: 1.22; margin: 1.6rem 0 0.6rem; }
h1 { font-size: 1.5rem; } h2 { font-size: 1.25rem; } h3 { font-size: 1.08rem; }
h4, h5, h6 { font-size: 0.98rem; }
:is(h1, h2, h3, h4, h5, h6):first-child { margin-top: 0; }
p { margin: 0 0 0.85rem; }
ul, ol { margin: 0 0 0.9rem; padding-left: 1.3rem; }
li { margin-bottom: 0.28rem; }
strong { color: #e8eef2; font-weight: 700; }
em { color: #cbd5e1; }
hr { border: 0; border-top: 1px solid rgba(255,255,255,0.09); margin: 1.5rem 0; }
code, pre { font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace; }
code { font-size: 0.86em; background: rgba(2,6,5,0.66); border: 1px solid rgba(255,255,255,0.07);
  border-radius: 5px; padding: 0.08em 0.34em; }
pre { background: rgba(2,6,5,0.66); border: 1px solid rgba(255,255,255,0.07);
  border-radius: 12px; padding: 0.9rem 1rem; overflow-x: auto; font-size: 0.8rem; }
pre code { background: none; border: 0; padding: 0; }
.tbl { overflow-x: auto; margin: 0 0 1.1rem; }
table { border-collapse: collapse; width: 100%; min-width: 380px; font-size: 0.86rem; }
th, td { border: 1px solid rgba(255,255,255,0.11); padding: 0.5rem 0.65rem;
  text-align: left; vertical-align: top; }
th { color: #34d399; font-weight: 700; background: rgba(16,185,129,0.05); }
.figure { display: inline-block; border: 1px dashed rgba(255,255,255,0.16); border-radius: 8px;
  padding: 0.7rem 1rem; color: #748496; font-size: 0.82rem; font-style: italic; }
.credit { margin-top: 2rem; padding-top: 1rem; border-top: 1px solid rgba(255,255,255,0.09);
  color: #748496; font-size: 0.78rem; }
.credit a { color: #34d399; }
`.trim();

function renderedDocument(source) {
  return `<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>${RENDER_CSS}</style></head><body>${renderMarkdown(source)}</body></html>`;
}

function styledDocument(source, title) {
  return `<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escapeHtml(title)}</title>
<style>${RENDER_CSS}</style></head><body>
${renderMarkdown(source)}
<p class="credit">Recognized locally in the browser by franken_ocr &middot;
<a href="https://franken-ocr.com">franken-ocr.com</a></p>
</body></html>`;
}

// ── result view toggle ──────────────────────────────────────────────────────
let resultView = "rendered";

function setResultView(view, { silent = false } = {}) {
  if (!silent) resultView = view;
  const rendered = view === "rendered";
  $("output").hidden = rendered;
  $("rendered").hidden = !rendered;
  $("view-rendered").setAttribute("aria-pressed", String(rendered));
  $("view-source").setAttribute("aria-pressed", String(!rendered));
}

$("view-rendered").addEventListener("click", () => setResultView("rendered"));
$("view-source").addEventListener("click", () => setResultView("source"));

// ── downloads ───────────────────────────────────────────────────────────────
function saveBlob(blob, filename) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

function baseName() {
  return lastResult?.inputName?.replace(/\.[^.]+$/, "") || "output";
}

// #download-xml keeps its id: the differential harness and the smoke both know
// this button, and MusicXML is still what it hands back on the music lane.
$("download-xml").addEventListener("click", () => {
  if (!lastResult) return;
  const musicLane = isMusic(lastResult.model_id) || Boolean(lastResult.music);
  // A multi-page music run is a BUNDLE of separate scores: each page is a
  // complete XML document with its own declaration and root element, so the
  // concatenation is not valid XML and no score reader will open it. Name it
  // honestly rather than handing over a broken `.musicxml`.
  const bundled = lastResult.bundled;
  const type = bundled
    ? "text/plain"
    : musicLane
      ? "application/vnd.recordare.musicxml+xml"
      : "text/markdown";
  const ext = bundled ? "-pages.txt" : musicLane ? ".musicxml" : ".md";
  saveBlob(new Blob([lastResult.output], { type }), baseName() + ext);
});

$("download-html").addEventListener("click", () => {
  if (!lastResult) return;
  saveBlob(
    new Blob([styledDocument(lastResult.output, baseName())], { type: "text/html" }),
    `${baseName()}.html`,
  );
});

boot();
