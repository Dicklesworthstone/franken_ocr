# Library Output Contract

What a program that links franken_ocr in process can rely on. Written for hfdt's
citation anchors, and true for any embedder.

Current version: **`franken_ocr::OUTPUT_CONTRACT_VERSION` = 1**. A new field keeps
the version. A changed meaning, unit or order bumps it.

`tests/library_contract.rs` holds this contract in place: the dependency line, and
golden spans for a clean page, a table page, a two-column page, a page of a long
document and a rotated page, all from real model output.

## Linking

```toml
[dependencies]
franken_ocr = { path = "../franken_ocr", default-features = false, features = ["library"] }
```

`library` can be linked from a standalone source export or packaged crate with
**no sibling repositories** (`../frankentorch`, `../frankensqlite`,
`../asupersync` are no longer path dependencies; all runtime, storage, and
kernel crates resolve directly from crates.io).

`library` gives you the models, kernels, page sources, PDF pages and mapped weights.
It links no CLI, async runtime, run store, signal handler, network stack or
allocator override, and it needs no `[patch]` section: `asupersync`, `fsqlite`,
`rustls`, `ring`, and `webpki-roots` are not in the tree.
`the_library_feature_links_no_cli_runtime_store_or_network` reads the real
resolved tree and fails on any of them. If an embedder also wants the durable
FrankenSQLite `RunStore` without CLI or HTTPS fetch (`rustls`/`ring`), enable
the optional `storage` feature (`features = ["library", "storage"]`).
`OcrEngine` owns an async runtime, so it stays in the `native` feature (which
also enables explicit `network-fetch` for `focr pull`). Use `OcrModel` directly,
as below.

Commit your own lockfile. Your resolve, not ours, picks the numerics crates under
`frankentorch-kernel-cpu`. Our lock has `wide 1.6.0`, which is yanked, so a fresh
resolve takes `wide 1.7.1`. Three pages (2,482 generated tokens) read the same under
both: identical text, layout, token counts and finish reasons. That is one
comparison, so run it again when `wide` or `safe_arch` moves
(`scripts/e2e_hfdt_admission_surface.py`).

The weights are not bundled. `OcrModel::load` takes the path of a `.focrq` artifact,
and Unlimited-OCR-2 needs its `tokenizer.json` beside that file. The library has no
path that downloads anything.

## Reading a document

```rust
use franken_ocr::DocumentOptions;
use franken_ocr::native_engine::OcrModel;
use franken_ocr::page_source::PageSource;

let model = OcrModel::load(&model_path)?;
let mut source = PageSource::open(&input)?; // a PDF, TIFF or directory of images
let document =
    model.recognize_document(&mut source, &DocumentOptions::default(), &mut |_| Ok(()), None)?;
for page in &document.pages {
    for span in &page.layout {
        // span.label, span.boxes, span.level, span.text
    }
}
```

`PageSource::images` takes a list of paths and `PageSource::rasters` takes decoded
pages. `recognize_document` blocks until the document ends. `on_item` observes each
source item before preprocessing; `on_event` receives `DocumentEvent::Page` and
`DocumentEvent::Window`. A windowed run delivers its finished pages at the end of
each window. Models outside the Unlimited-OCR family return
`FocrError::NotImplemented`.

Both callbacks return `FocrResult<()>`. An error from either callback ends the
call with that error and stops further page preparation and event delivery.
This lets a consumer propagate a failed write or refuse more work without
setting process-wide shutdown. Previously delivered pages remain available to
the consumer; the failed call does not return a completed `DocumentResult`.
Callbacks run synchronously and must not start another OCR forward.

With the `native` feature, `OcrEngine::recognize_document` takes boxed
`DocumentItemSink` and `DocumentSink` callbacks, both `Send + 'static`. The engine
waits for an active callback to finish and prevents all further callbacks before
returning, including when its stage times out. A callback must therefore return:
the stage budget cannot interrupt blocking code inside it. Saving or forwarding
completed pages inside the callback preserves them if the call later fails.

The `library` feature also includes TIFF documents. `PageSource::tiff` and
`PageSource::open` read all main image directories of classic TIFF or BigTIFF
files without holding all rasters. Selection, page numbering, split spreads,
resume and figure re-fetch work as for PDFs; each frame applies its own EXIF
orientation. Unsupported or corrupt frame data is a per-page error. A TIFF
containing multiple pages is refused by the one-image-per-path APIs, including
directory sources, with guidance to open it as a document instead.

## Streaming independent image batches

`OcrModel::recognize_batch_streaming` delivers owned `BatchOutcome` values in
input order. With `FOCR_BATCH_SPINE=1`, it delivers all outcomes from a completed
admission group before preparing the next group; `FOCR_BATCH_SIZE` bounds that
group. The sequential fallback delivers after each image.

```rust
use std::path::Path;

let inputs = [Path::new("page1.png"), Path::new("page2.png")];
model.recognize_batch_streaming(&inputs, &mut |outcome| {
    match outcome.result {
        Ok(text) => println!("input {}: {text}", outcome.index + 1),
        Err(error) => eprintln!("input {} failed: {error}", outcome.index + 1),
    }
    Ok(())
})?;
```

Each outcome has a zero-based `index`, `result`, and that input's `report`,
`chart`, `music`, and `model` identity. Its `elapsed` is the measured group
processing time divided by the group's input count. It is an amortized cost;
individual completion latency within a group is not measured. Unstarted inputs
replaced by cancellation or timeout errors have zero elapsed time.

The callback may save or forward each result immediately. It runs synchronously:
the next group waits until delivery returns. Returning an error stops delivery
and further admission. Previously delivered outcomes remain valid if a later
group fails. Streaming does not retain completed text or populate the legacy
`take_batch_*` metadata slots. The collecting APIs keep their existing result
vectors and metadata accessors.

With the `native` feature, `OcrEngine::recognize_batch_with_model_streaming` and
`recognize_batch_streaming` accept a boxed `BatchSink` with the same outcomes.
The sink runs on the blocking worker and must be `Send + 'static`. It must not
start another OCR forward. The engine waits for any active sink invocation to
finish and prevents later invocations before returning, including on timeout.
A callback must therefore return: the stage budget cannot interrupt arbitrary
blocking work inside it. An outer stage timeout may return before every input
slot is delivered; previously saved results remain available to the caller.

## PDF rendering and annotation appearances

`PdfPages::render` paints normal annotation appearances after page content, including
scan pages and pages with no content stream. It resolves `AP/N` and, for a dictionary
of appearances, the annotation's `AS` state. Form resources, transformed bounding
boxes, clipping, supported opacity and nested Forms use the same bounded renderer
as ordinary page content. Device Gray/RGB/CMYK selections and their named resource
aliases are supported; conversions requiring other color spaces are refused.

Rendering uses screen visibility: Hidden and NoView annotations are omitted,
while Print alone does not suppress an appearance. Appearance streams must already
exist. The renderer does not create appearances from widget values, execute actions,
or implement optional-content visibility, NoZoom or NoRotate placement. Unsupported
visible appearances return a page-specific error instead of silently disappearing.
`PdfPages::render_scan` remains the explicit embedded-scan API. Embedded-text
extraction reads page content and Forms, not annotation appearance text.

## A page

`DocumentResult::pages` holds one `PageResult` per page read, in run order.
`PageResult::to_json` gives the same fields as `focr ocr --json` `pages[]`.

| Field | JSON | Meaning |
|---|---|---|
| `source_page` | `page` | 1-based page of the source. This is the number to cite. |
| `half` | `half` | `left` or `right` for a split book spread, otherwise absent. |
| `run_index` | `run_index` | 1-based position among the pages the model read. A skipped page does not get one, so this can differ from `page`. |
| `window` | `window` | The decode window that read the page, absent for one pass. |
| `size` | `width`, `height` | The raster the boxes are in, in pixels. |
| `text` | `text` | The page's markdown. |
| `layout` | `layout` | The page's spans, below. |
| `tokens` | `tokens` | Tokens generated for the page, when the model counts them. |
| `finish` | `finish` | How the page ended, below. |
| `raw` | none | The body as the model wrote it, boxes on its 0–999 grid. |
| `figures` | none | Figure boxes, numbered as `text` numbers them. |
| `elapsed_ms` | none | Decode time. It differs run to run. |

`pages` is empty for a v1 document whose text did not split into one body per page.
Its `v1_page_merge` warning (fewer bodies than pages) or `v1_extra_pages` warning
(more) says so. Unlimited-OCR-2 always gives one entry per
page read.

## A span

| Field | JSON | Meaning |
|---|---|---|
| `label` | `label` | The model's label, such as `text`, `title`, `table`, `header`, `footer`, `page_number`, `image`, `image_caption`. The set is the model's and is not closed. |
| `boxes` | `boxes` | One or more `[x1, y1, x2, y2]`. |
| `level` | `level` | The heading level of a v2 `title`, otherwise absent. |
| `text` | `text` | What the model wrote for the span, normalized as the markdown is. Absent for an image span, and for a marker with nothing after it. |

There is no block level between page and span. A span is the model's own unit: a
paragraph, a heading, a table, a line of an index.

**Boxes are pixels of that page's raster,** origin top left, `x` right and `y` down.
The raster is the page after any EXIF orientation is applied. For a split spread it
is that half. For a PDF it is the raster returned by `PdfPages::render_for_ocr`: an embedded
scan on the scan fast path, or the composed page when paths, text or visible
annotation appearances require painting. Coordinates are never PDF points.

Each coordinate is `int(coord / 999 * extent)`, truncated toward zero, where `coord`
is the model's 0–999 value and `extent` is `width` or `height`. Going back to the
model's grid loses up to a pixel.

**Boxes are as the model wrote them.** They are not clamped to the page and not put
in order, so a coordinate past 999 lands past the page edge and `x2` can be below
`x1`. Every box in the golden pages is in bounds and ordered, but that is the model's
habit and not a promise. Clamp before you crop. `a_box_is_mapped_as_written` holds
this.

**Spans are in the order the model read the page.** Nothing sorts them, so
`text` follows the same order. A two-column page goes down the left column and then
down the right (`library_two_column_page.golden`). The order is the model's judgment
and it can be wrong on a hard layout. Use the boxes if you need geometry.

**A table is a `table` span** whose `text` is the HTML the model wrote:
`<table><tr><td>…</td></tr></table>`, with `rowspan`, `colspan` and HTML entities such
as `&#x27;` as written. The markup is not validated and table cells are not separate
spans. Cells on a ruled scan can contain long dot leaders, and a bad decode can leave
empty cells or stray tokens at the end of a table.

## TrOMR music results

TrOMR image recognition returns MusicXML as its primary text output. After each
successful recognition, `OcrModel::take_music_meta()` returns the staff results
for that image; `OcrEngine::take_music_page_meta()` exposes the same metadata in
the `native` feature. Taking it consumes the metadata. Embedders processing images
in a loop should drain any prior metadata before each attempt and take the new
metadata immediately after a successful recognition.

`MusicPageMeta::staves` contains `MusicStaffResult` records, in detection order:

| Field | Meaning |
|---|---|
| `index` | Original 0-based staff detection index. Skipped staves leave gaps. |
| `bbox` | Page-space `(x, y, width, height)` for that staff. |
| `semantic` | Exact merged extended-PrIMuS token string produced by TrOMR. |

The raw stream preserves `+` event separators, `|` chord groups, printed
accidentals and model abstentions such as `nonote_quarter`. It is kept unchanged
when MusicXML resolves sounding pitches or renders an abstention as a rest.
Consumers can score the recognition or produce another notation format without
running the model again. These records describe detected staff bands; they do
not infer systems or voices. The optional `**kern` serializer below aligns the
rhythms from those recognized streams without rewriting this evidence.

The staff record replaces the earlier `(index, bbox)` tuple in the Rust API.
Callers should use `.index` and `.bbox` and can now read `.semantic`. The JSON
contract remains additive: successful `staves[]` entries gain `semantic`;
skipped entries carry `reason` and have no semantic string. `MusicWarning::part`
is still the 1-based MusicXML part number among recognized staves, which can
differ from the detection index when a staff was skipped.

For `focr ocr --json`, a single image carries top-level `staves`; independent
PDF, TIFF and image-directory reads carry each page's staff results in
`pages[].staves`, beside its source page and optional spread half. Robot `staff`
events carry the same semantic strings; document `staff` and `music_warning`
events also identify `source_page` and, for a split spread, `half`. Independent
`ocr-batch --json` results and batch progress `result` objects keep each image's
metadata under `staves`. Collecting library calls expose the input-aligned
metadata through `OcrModel::take_batch_music` or
`OcrEngine::take_batch_music_page_metas`; streaming calls deliver it in each
owned `BatchOutcome::music`.

### Optional Humdrum `**kern` export

`native_engine::tromr::staves_to_kern(&[String]) -> FocrResult<String>` is a pure
serializer of the exact recognized semantic streams. Pass recognized staves in
top-to-bottom order; skipped staves have no semantic stream and must not be
replaced with invented notes or rests. It aligns event onsets across the supplied
staff streams and emits bottom-to-top Humdrum spines, identifying the original
top staff as `*staff1`. Staff timelines must have equal total durations and
barlines at the same musical times. Incompatible rhythms or ambiguous independent
voices return an error instead of inferred padding. A conversion error leaves
the MusicXML and staff metadata in the caller's possession; no second inference
is required.

The CLI requests this projection with `--emit kern --model tromr`, while
`--emit native` remains the default. Plain text and output files contain the
selected notation. JSON retains canonical MusicXML in `markdown` and the exact
`staves[].semantic` evidence, adding `output_format: "kern"` and `kern`.
Independent document pages each get their own export; the final text joins
independently terminated Humdrum segments in page order. No score-system
grouping or continuation across pages is inferred. `--multi-page` is an
Unlimited-OCR decoding mode and is refused with this export.

Robot `page` and `run_complete` events use the same additive export fields,
leaving native `text` and `markdown` unchanged. `--raw` is allowed alongside
JSON or robot output; it conflicts with requesting plain-text `**kern`.
Per-page recovery records write the native result before proceeding to the
next page. A page whose export fails remains `status: "decoded"`, retains
its MusicXML, exact semantics and musical warnings, and adds `export_error`
instead of `kern`. `recover-pages` can still recover that native recognition;
JSON recovery also retains the export fields and error. Final document export
reports the failure after these page records have been saved.

## Confidence

There is no per-span confidence, and version 1 does not promise one. The number the
decoder has is a token's softmax probability, which is not calibrated: it does not
mean "right this often", and treating it that way would put a false number in a
citation. Calibrated confidence needs per-token capture through the windows and the
journal, then calibration against labeled pages. It would arrive as a new field, so
it would not bump this version.

## Rotated pages

Nothing detects rotation or deskews. A page turned 90° in its pixels is read sideways.
`width` and `height` swap and the boxes are in the turned frame, so a line of text gets
a tall, narrow box. The boxes stay usable and the text gets worse: on our test page the
model wrote `MINIMAX HISTORY OF THE ROYAL NAVY` for `MILITARY HISTORY OF THE ROYAL NAVY`
and `1602` for `1603`, both of which it reads correctly upright. Turn a page upright
before you read it. EXIF orientation is applied for you, because that is metadata and
not pixels.

## How a page ends

`finish` is one of:

| Value | Meaning |
|---|---|
| `marker` | The model opened the next page. |
| `eos` | The model ended the document. |
| `page_cap` | The per-page cap forced the page closed. The page is probably cut short, and its text probably repeats; the run's `v2_page_cap` warning lists it. With `DocumentOptions::reread_capped`, the page is read again alone after the document; a re-read the model ends replaces the page, and the run's `v2_page_reread` warning lists it. |
| `runaway` | With `FOCR_RUNAWAY_GUARD=1` (off by default for Unlimited-OCR-2), the runaway guard found the page repeating and closed it as the cap does. The page keeps its text so far, which is cut short; the run's `v2_page_cap` warning lists it under `pages` and `runaway`. `DocumentOptions::reread_capped` reads it again as it does a `page_cap` page. |
| `length` | The position limit stopped decoding inside this page. |
| `budget` | The stage budget stopped decoding inside this page. |
| `cancelled` | `request_shutdown` stopped decoding inside this page. |

`DocumentResult::finish_reason` says how the whole decode ended: `stop`, `length`,
`budget`, `cancelled`, or `runaway` (a v1 document decode the runaway guard stopped,
under `FOCR_RUNAWAY_GUARD=1`). Anything but `stop` means the document is partial, and
`pages` holds what was completed.

A v1 single page (`OcrModel::recognize` and its siblings) runs the runaway guard by
default (bd-gftg, DISC-023). Once the page passes 8,192 tokens and keeps repeating, the
decode stops and the call returns the text before that point, and
`OcrModel::take_last_decode` reports `finish_reason: runaway`. `FOCR_RUNAWAY_GUARD=0`
decodes to the token limit, as the reference does.

`skipped` lists source pages that did not rasterize, each with the engine's reason.
The usual causes are JPEG 2000, JBIG2 and born-digital pages with no full-page image.
They leave no `PageResult`. `recognize_document` returns an error only when no page
rasterized at all. `warnings` carries everything else worth knowing about the run.

## Side effects

**Files.** With `DocumentOptions::default()` the engine writes nothing. A real read
with empty `HOME`, `TMPDIR` and working directory left all three empty. Two things
change that: `DocumentOptions::run` keeps a journal and checkpoint where you point it,
and `FOCR_CALIB_OUT` writes calibration statistics.

**Stderr.** An experimental model prints one note per load:
`[focr] note: <id> is experimental: not yet certified against its reference`. No
shipped model is experimental today; unlimited-ocr-2 has been ready since its
certified artifact was published.

**Environment.** The engine reads `FOCR_*` tuning variables from the process
environment, as the CLI does. `src/native_engine/lever_policy.rs` lists each one and
what it does. Most change speed or memory only. `FOCR_THREADS`, `FOCR_MMAP`,
`FOCR_STAGE_BUDGET_FORWARD_MS` and `FOCR_CALIB_OUT` are the ones to know.

**Threads.** The kernels run on rayon's global pool. franken_ocr builds that pool once
at the thread budget: `set_thread_budget`, else `FOCR_THREADS`, else the physical core
count, which on an Apple-silicon Mac counts its fastest core tier only. If your program
built the global pool first, yours stands and the engine runs at its width. The budget
latches for the process, so set it before the first read.

**Shutdown.** `request_shutdown` is process-wide and installs no signal handler. Wire
it to your own. A cancelled Unlimited-OCR-2 document returns the pages it completed
with `finish_reason: cancelled`, and v1 returns `FocrError::Cancelled`. Call
`reset_shutdown` before the next document.

**Memory.** Unlimited-OCR-2 peaks at about 10.4 GiB of physical footprint at the
default window of 10 pages. The window bounds it: 20 and 36 pages measured the same.
`FOCR_MMAP=1` maps the weights, which brings the footprint to about 6.2 GiB at about
twice the wall time, while RSS stays near 10 GiB because mapped pages still count
toward it. `PageWindow::Auto` picks the largest window whose estimate fits the memory
budget. See `docs/planning/UNLIMITED_OCR_2_PLAN.md` §6.3.

`OcrModel::estimate_peak_bytes` counts the artifact storage already loaded by
`Weights`, including every segment or raw checkpoint shard and its header. It
also works for models loaded from bytes, without requiring an artifact path to
exist. The shard index's small JSON size is not used as the model's size.

`FOCR_STREAM_VISION=1` opts conservative Unlimited-OCR v1/v2 models into the
existing SAM/CLIP schedule that hydrates one block at a time and bounds SAM
attention scratch. It applies to both ordinary pages and batched vision; tensor
precision is unchanged. The default remains cached vision, and the automatic
window estimator still uses conservative cached-vision scratch assumptions.

For independent-image batches with the continuous-batch spine enabled,
`FOCR_BATCH_SIZE` bounds each admitted group's image decoding, preprocessing,
vision features, prefill KV and active decode streams. The next group is prepared
after the previous group's buffers are released and its outcomes delivered.
Results and per-page metadata retain the caller's input order. The collecting
APIs accumulate them until the call returns; their total size depends on the
corpus's output. The streaming APIs retain only the current group's outcomes,
plus whatever the caller chooses to keep.

## Not promised

- Identical output across model versions. The artifact is part of the input.
- Identical output across versions of the numerics crates. See Linking.
- Anything about `raw`'s grammar, which belongs to the model.
- The order of keys in `to_json`.
