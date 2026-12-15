# Changelog

All notable changes to `franken_ocr` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Scope window: project inception on 2026-06-24 through HEAD on 2026-11-08.

## Version Timeline

| Version | Kind | Date | Summary |
|---------|------|------|---------|
| [`v0.10.0`](https://github.com/Dicklesworthstone/franken_ocr/releases/tag/v0.10.0) | Release | 2026-11-08 | Apple-silicon fast-tier default thread budget; `--temperature > 0` refused; v1 runaway guard on by default; x86_64/aarch64 token note (bd-q5jo) |
| [`v0.9.1`](https://github.com/Dicklesworthstone/franken_ocr/releases/tag/v0.9.1) | Release | 2026-09-28 | `--multi-page` keeps text the model emits outside `<PAGE>` markers (GH #17) |
| [`v0.9.0`](https://github.com/Dicklesworthstone/franken_ocr/releases/tag/v0.9.0) | Release | 2026-08-22 | Tall-capture strip routing + low-yield guard (GH #15) |
| [`v0.8.0`](https://github.com/Dicklesworthstone/franken_ocr/releases/tag/v0.8.0) | Release | 2026-08-19 | Resident daemon, installer repair, machine-parseable `--version` |
| [`models-unlimited-wasm-v1`](https://github.com/Dicklesworthstone/franken_ocr/releases/tag/models-unlimited-wasm-v1) | Release (artifact, not SemVer) | 2026-08-11 | Unlimited-OCR wasm-int4 browser artifact |
| [`v0.7.2`](https://github.com/Dicklesworthstone/franken_ocr/releases/tag/v0.7.2) | Release | 2026-07-12 | Latest software tag before HEAD |

**Scope note.** Work began on 2026-06-24 as a planning and scaffolding effort and
reached a working, end-to-end engine for the first tagged release on 2026-06-29.
The pre-release kickoff (master plan, crate skeleton, agent conventions, oracle
harness) is no longer tracked as a separate `Unreleased` wave; it is folded into
the `0.1.0` history below where it belongs. Going forward, history lives in git and
in the `.beads/` issue graph, and capability waves are promoted into dated version
sections as they land.

## [0.10.0] - 2026-11-08

### Changed

- Token-level OCR output can differ between x86_64 and aarch64 for the same input. The int8 GEMM kernels match the scalar oracle bit-for-bit (verified with `focr robot selftest`); the difference comes from non-GEMM floating-point paths. x86_64 single-page output is unchanged from 0.9.1. (bd-q5jo)

- **The default thread budget on an Apple-silicon Mac is its fastest core tier**
  (bead bd-zex4). It was every physical core, and the slower tier set the pace of each
  fork-join section while the fast cores spun in the kernel. On an M5 Ultra (12 Super +
  24 Performance cores, as macOS names its tiers) shared with other work, the old
  default of 36 took 2.4-2.6x the wall time of 12 and about 6x the CPU time, for
  byte-identical output (`artifacts/perf/bd-zex4`). The budget comes from
  `hw.perflevel0.physicalcpu`. Other platforms, Intel Macs and iOS are unchanged, and
  `--threads` / `FOCR_THREADS` still override it.

- **`--temperature` above 0 is refused before a model loads** (bead bd-d630). Every
  model decodes greedily, and each sampler refused `temperature > 0` at its first step,
  so the run loaded the weights and then exited 1. The request now fails with exit 2
  and says why. `--temperature 0` is accepted as before.

- **The runaway guard is on by default for a v1 page, and keeps the text it stops**
  (bead bd-gftg, DISC-023). A v1 page that never ends used to decode to the token limit
  (32,768) and return mostly repetition with exit 0. Now, past 8,192 tokens, the guard
  checks the last 2,048 every 256 tokens, and three repeating checks in a row end the
  decode. The text before that point is written, the run reports `finish_reason:
  runaway` and exits 5, and `ocr-batch` marks that image failed and goes on. In robot
  mode the text arrives as `page` events before the `run_error`.
  `FOCR_RUNAWAY_GUARD=0` decodes to the limit as before. Under `FOCR_RUNAWAY_GUARD=1`
  the guard used to fail the page with exit 5 and no text; it keeps the text now too.
  `--multi-page` and Unlimited-OCR-2 still run it only under `=1`. The evidence is post
  hoc. Replayed over U2-C5a's long outputs, it caught 13 of 19 v1 runaways and fired on
  none of 99 legitimate ones. Live, it stopped all 7 v1 single pages the replay stops,
  skipping about 62% of their decode, and keeping their text moved v1's mean CER_text
  from 0.1663 to 0.1654. On ground truth it fires on 0 of 1,651 OmniDocBench pages and 9
  of 18,118 MarathonDocBench pages, 7 of them broken references and 2 long charts. The
  daemon protocol moves to 8, so a stale daemon does not decode without the guard.

### Added

- **`focr doctor` checks each installed model's tokenizer** (bead
  bd-uocr2-epic-cgux.37). Every `.focrq` in the model cache is paired with the
  `tokenizer.json` beside it and judged by the loader's own sidecar check, for the model
  its header declares, without loading weights. A missing file is `missing_tokenizer`,
  and a file that is not the one that model pins is `tokenizer_mismatch`. When the file is
  another model's pinned tokenizer, the usual case being v1's beside a v2 artifact, the
  finding names that model. Both are errors, refused with the `focr pull <model>` that
  re-installs the package, and `--fix` leaves the files as they are. Before this the
  mistake surfaced only when a run used the model: a foreign file at the open, a missing
  one at the first page.

- **`focr doctor` checks that each installed model loads** (bead bd-uocr2-epic-cgux.37).
  For every package in the model cache named after a registered model, doctor resolves
  the id as `focr ocr --model <id>` would and runs the bounded header checks on what it
  finds. A package where nothing resolves, as after an upgrade that moves the artifact
  version, or whose artifact the checks refuse, is the error
  `installed_model_not_loadable`, with the loader's own reason. A published model's
  remedy is `focr pull <model>`, which `--fix` refuses to run; any other gets advice. An
  artifact already reported as a stale format or as unreadable is left to that finding.
  The existing `model_not_resolvable` still asks only about the default model.

- **Unlimited-OCR-2 decode phase timings** (bead bd-uocr2-epic-cgux.38). With
  `FOCR_PROFILE_DECODE=1` and `FOCR_TIMING=1`, a v2 run's `decode phases (ms)` row
  (lm_head, attn, experts, route, as in v1) is now followed by an `srswa phases (ms)` row.
  It splits SR-SWA's share of `attn` into the index projections, the cache append, block
  routing, the attend and block retirement. On single pages v2 decodes 12-26% slower per
  token than v1 with the same MoE and lm_head code, and these rows are there to find
  where; that measurement has not run yet.

- **Unlimited-OCR-2 can read a capped page again on its own** (bead bd-yrr1). With
  `FOCR_REREAD_CAPPED_PAGES=1`, or `DocumentOptions::reread_capped` in the library, each
  page the per-page cap closed is decoded again alone once the document is done, as `focr
  ocr` reads a page. A re-read the model ends replaces the page, and the document's text is
  joined again. One that reaches the cap again, stops or fails keeps the document's page. A
  `v2_page_reread` warning lists the pages replaced (`pages`) and kept (`kept`, each with
  why). Robot `page` events are not sent again, and `finish_reason` and the decode's
  warnings stay the document's. It is off by default because the evidence is one page,
  measured after the fact: on U2-C5a's document 0789, page 3 read alone closed as a
  5,735-character table, and the document's edit distance fell from 0.855 to 0.125. That
  was the only capped page of 224, and across the 32 documents v2 against v1 page by page
  moved from +0.0132 [−0.0155, +0.0615] to −0.0096 [−0.0189, −0.0022]. The option itself
  has not yet run on real weights.
- **GOT-OCR2 reads one region: `--box` and `--color`** (bead bd-1sj1). `--box
  x1,y1,x2,y2` (or a point `x,y`) in the input's pixels, or `--color red|green|blue`
  for a frame drawn around the text, builds the prompt upstream `chat(ocr_box=…,
  ocr_color=…)` builds: the box scaled by the input's size onto GOT's 0-1000 grid, as
  read from the pinned `modeling_GOT.py` (this settles the spec's OQ-7). Either composes
  with `--format`. A box is refused with `--task chart` and `--task formula`, which pad
  the image, and both are refused for a model that is not got-ocr2. On the published
  int8 artifact, each block of a two-block page read alone by box, by point and by a
  red frame, inline and served byte for byte. The daemon protocol moves to 7.
- **Robot `stage` events** (bead bd-fuh2). The stream now says when a run enters
  `load` and `forward`: `name`, `seq`, `elapsed_ms` from the run's start, and
  `budget_ms` on a stage with a time budget. `load` appears only when weights
  are read, so a warm resident run has none, and a model refused on its header
  has no stage at all. The plan required this event and `FEATURE_PARITY` called
  it present, but nothing emitted it until now.
- **`focr ocr --task music` uses the resident daemon** (bead bd-fuh2). Staves,
  skipped staves and musical-sanity warnings now cross the wire, so a served run
  reports the same `staff` and `music_warning` events and `--json` fields. On
  real TrOMR weights, two pages matched an inline run byte for byte, cold and
  warm, with 28 MB client peaks showing that the daemon served them.
- **`focr ocr --model unlimited-ocr-2` uses the resident daemon** (bead bd-u77k).
  The reply now carries the run's decode report, so a served page reports what an
  inline one does: `finish_reason`, `warnings[]`, and exit 5 for a page stopped at
  its position limit. The client admits the model in its own environment before
  it connects, so a refused lever still exits 2 at once, and an ignored lever's
  warning and the experimental note print once. On real v2 weights, a page closed
  by `--max-page-tokens` and one stopped at its position limit matched an inline
  run byte for byte, cold and warm. A warm page saved about 1.9 s over 9 paired
  runs (`RESIDENT-warm-v2-0009-20261031`). The client also waits as long as the
  daemon's forward stage can run. It used to give up at 600 s, just before a page
  stopped at the default budget was answered, and then read that page again
  inline. A failed request no longer leaves its decode report or chart and music
  metadata to the next request's reply. The daemon protocol moves to 5.
- **`focr ocr --check`** (bead bd-m76g). A preflight that runs the checks a run
  makes before its decode, then stops: arguments, the input's header or page
  list, `--pages`, the model's header and tokenizer, and `-o`'s directory. About
  half a second on the real artifacts, with the run's exit codes, and no row in
  `focr runs`. `--json` prints an `ocr.check` report.
- **The `library` feature and its output contract** (bead bd-hfdt). A program can
  link the engine with `default-features = false, features = ["library"]` and get
  no CLI, async runtime, run store, signal handler, network path or allocator
  override. `docs/library-output.md` is the versioned contract
  (`OUTPUT_CONTRACT_VERSION`): fields, box coordinates, reading order, side effects
  and what is not promised. `tests/library_contract.rs` reads the resolved tree and
  freezes spans on five real pages, and `scripts/e2e_hfdt_admission_surface.py`
  builds a separate consumer on its own lockfile. `PageResult` gains `size`, and
  `--json` `pages[]` gains `width` and `height`.
- **`--threads N` and `--timing` on `focr ocr` and `focr ocr-batch`** (bead
  bd-heti). Flags for what `FOCR_THREADS` and `FOCR_TIMING` set from the
  environment. `--threads` outranks the variable, `0` is a usage error, and
  either flag makes `focr ocr` load its own model, because a resident daemon
  keeps the budget it started with and its stderr would never reach you.
  `ocr --check --json` reports `threads` and `timing`.
- **`tests/fixtures/golden/cli_surface.golden`** (bead bd-heti). Every command,
  flag, value name, default and possible value in the tree, from clap itself.
  A change anywhere in the command surface is now a reviewed golden diff,
  where only the root `--help` was one before.
- **`focr ocr -` reads stdin** (bead bd-0pwb). An image or a PDF, told apart by
  its bytes, held in a private temp file for the run.
- **`focr ocr --raw`** (bead bd-v73v, GH #11). Outputs the decode as the model
  wrote it, grounding markers included, in place of the markdown. With JSON it
  adds `raw` beside the markdown and to each page, and with `--robot` to
  `run_complete`. `RecognizedDocument`, `PageResult` and `DocumentResult` gain a
  `raw` field.
- **Each layout span says what the model wrote there** (bead
  bd-json-per-span-text-wbbu, GH #8). `layout` entries gain `text`, the text after
  the span's marker up to the next span, so a box can be paired with its
  transcription. Image spans, and regions boxed without text, have none. Over the
  40 Unlimited-OCR-2 oracle pages, the span texts in order are exactly the page's
  markdown.
- **`OcrEngine::recognize_pages`** (beads bd-paom, bd-3gyt). Embedders can read a
  PDF or a directory one page at a time, the walk `focr ocr book.pdf` runs,
  without rebuilding it: a failed page is skipped with its reason and only a
  whole-run failure ends the walk. `PageSource::read_pages` is the one loop, and
  the CLI's two per-page loops now run on it. `pdf::walk_document`,
  `DocumentOutcome`, `DocumentPage` and `DocumentEvent` are removed; use
  `recognize_pages` or `read_pages`, with `PagesRead`, `PageRead` and `PageEvent`.
- **The document API compiles without the `pdf` feature** (bead bd-x7jt).
  `recognize_document`, `DocumentResult` and `PageSource` are in every build, and
  `pdf` adds only the PDF reader. `select_pages`, `split_spread`,
  `is_fatal_to_document` and `SkippedPage` moved from `pdf` to `page_source`.

- **`focr ocr-batch --progress-events PATH`** (bead bd-mgd3) writes one versioned
  JSON object per line to a file or stderr (`-`) as a batch runs: the resolved
  thread budget, model and backend, each image or `--multi-page` page as it ends
  with the measured pages per hour and `eta_ms`, then how the run ended. stdout
  is unchanged, and `focr robot schema` lists the events under `batch_progress`.

- **`focr ocr-batch --inputs-from`, `--output-dir` and `--fail-fast`** (bead
  bd-znwm). `--inputs-from FILE` reads paths one per line (`-` for stdin), as
  `fw transcribe --inputs-from` does. `--output-dir DIR` writes `DIR/<stem>.md` as
  each image ends. `--fail-fast` stops at the first image that fails.

- **Long documents you can size and watch** (beads U2-D3, U2-D5).
  `focr ocr --multi-page --page-window N|auto|off` sets how Unlimited-OCR-2
  splits a document. `N` is at most 102 pages. `auto` picks the largest window
  whose estimated whole-process memory fits `FOCR_MEMORY_BUDGET` (three quarters
  of physical memory by default), and refuses with the estimate's parts when
  not even one page fits. `off` reads one pass with no checkpoint, and can stop
  at the position limit with its pages written and exit 5.
  - Robot mode adds a `window` event after each window's pages, with its pages,
    lookahead, reuse, token counts, KV and process memory peaks, wall time and
    `eta_ms`. `page` events gain `window`, and `run_complete` on an
    Unlimited-OCR-2 document gains `pages_out`, `pages_skipped`, `windows` and
    `extra_markers`. All additive: schema v1, and v1 streams are unchanged.
  - The progress line on a terminal stays on the last finished window, with
    pages and windows done, tokens per second and a labelled estimate of the
    time left, from the running mean of a page's wall time.
  - Library: `recognize_document` takes an `on_event` sink of `DocumentEvent`
    (`Page`, `Window`) in place of `on_page`, and `DocumentSink` replaces
    `PageSink`. `OcrModel::estimate_peak_bytes` gives the estimate, and
    `WindowStats.rss_bytes_peak` the process's high-water mark as each window
    ends. A `PageWindow::Pages` above the page limit is now refused rather than
    clamped.

- **Durable resume for long documents** (bead U2-D4). A windowed Unlimited-OCR-2
  `--multi-page` run keeps a journal of its completed pages and a checkpoint of
  the last window boundary (`<out>.partial`, `<out>.focr-ckpt`, or
  `<cache_root>/document-runs/<key digest>/` for stdout). Re-running the same
  command or passing `--resume` continues byte-identically to an uninterrupted
  run; a run whose resume key differs is refused by field name, and
  `--resume=recompute` keeps the completed pages with a `resume_recompute`
  warning. `--keep-checkpoint` keeps the checkpoint after a finished run.
  `run_complete` and a partial `run_error` carry `resumed_from`, a partial
  `run_error` carries `checkpoint`, and a write that fails adds a
  `checkpoint_failed` warning without stopping the decode. `focr doctor` adds
  the read-only `interrupted_document_run` and `kept_document_checkpoint`
  detectors. The library gains `DocumentOptions::run`, `RunFiles`, `ResumeKey`
  and `DocumentResult::resumed_from`, and `DocumentOptions` is no longer `Copy`.

- **Honest v1 multi-page reporting** (bead U2-X2). `run_complete` now carries
  `finish_reason` (`stop` or `length`). A `--multi-page` run that ends with fewer
  page bodies than pages adds a `warnings[]` entry `{kind, message, recovery, ...}`:
  - `v1_truncated` (`expected`, `got`, and `cause` of `positions` or `user_cap`):
    v1 shares 32,768 positions between prompt and output (≈29 dense pages), so a
    longer document stops early.
  - `v1_page_merge`: the model ended at EOS with fewer page bodies than pages, so
    page boundaries are unreliable.

  The same entries appear in `--json` (`warnings`), in `ocr-batch --multi-page
  --json`, and as a stderr line. Output text and exit codes are unchanged (a v1
  truncation still exits 0). Healthy runs gain only `finish_reason`.
- **`event_fields` in `focr robot schema`.** The schema lists the required and
  optional fields of every event kind, and the CLI contract suite validates every
  emitted event against it.
- **Token-id golden gate** (`scripts/token_golden_gate.sh`, U2-T3). It pins v1's
  generated token ids, markdown and page events on the conservative int8 artifact
  (`tests/fixtures/uocr2_v1_goldens/`). `scripts/check.sh` runs it when the model
  is present.
- `FOCR_TEST_MAX_POSITIONS` (test-only) lowers the shared position budget so tests
  reach the multi-page clamp on small documents. Values above 32,768 exit 2.
- **Sharded safetensors checkpoints** (bead U2-A3; spec in `docs/focrq-format.md`,
  "Sharded sources").
  - `--model <dir>` and `focr convert <dir>` accept a Hugging Face checkpoint
    split into shards (`model.safetensors.index.json` plus N files). A directory
    resolves to its index, so `tokenizer.json` is read from that directory.
  - Every shard's header is checked against the index, which refuses a tensor in
    two shards, a missing or unlisted tensor, and a wrong `total_size`. The
    checkpoint is then identified by census, as a single file is.
  - An I64 tensor is accepted only when the model's census names it, with an
    exact shape and content (Unlimited-OCR-2's `position_ids` = `arange(257)`).
    It is verified and dropped; any other I64 tensor is an error.
  - `focr convert` reads one shard at a time, hashing it as it reads, so a
    sharded source no longer has to fit in memory at once. A multi-shard
    artifact's `source_sha256` is the SHA-256 of the shard SHA-256s in index
    order, its `provenance.source_shards` lists each shard, and loading
    refuses a `.focrq` whose list and `source_sha256` disagree (exit 7). The
    `--json` receipt gains `source_shards`. Single-file sources convert to the
    same bytes as before.
  - `--quant int4` refuses a multi-shard source.
- **Unlimited-OCR-2 tokenizer conformance** (bead U2-A4). The v2 `tokenizer.json`
  is v1's plus four non-special added tokens (`<PAGE>` 128827, `<BLOCK>`,
  `<FORK>`, `<CHILD>` 128830).
  - A 227-case golden from `tokenizers==0.21.4`
    (`tests/fixtures/tokenizer_baidu/expected_uocr2.json`) holds encode, decode
    and skip-special decode exact.
  - Fuzz tests check that the added tokens never split and always round-trip.
  - `scripts/gen_token_id_fixtures.py` takes `FOCR_BAIDU_MODEL=unlimited-ocr-2`.
  - The v2 tokenizer SHA-256 and required ids are published for U2-A5 to
    register.
  - No runtime change: the tokenizer already split non-special added tokens.
- **`unlimited-ocr-2` registered, not runnable** (bead U2-A5).
  - `focr models` lists Baidu Unlimited-OCR-2 as `planned`; every inference
    path refuses it until its forward lands.
  - A raw v2 checkpoint (index plus two shards) is identified by its own tensor
    census: v1's 2,710 tensors plus the 108 SR-SWA router and indexer tensors and
    the verified `position_ids`. The census is embedded as a delta
    (`src/native_engine/unlimited_ocr_2_manifest.json`, generated by
    `scripts/gen_uocr2_census.py` from the pinned checkpoint), and every field is
    checked against pins at first use.
  - The delta records the SHA-256 of all 476 vision, projector, newline and
    separator tensors. A model-gated test proves them byte-identical to v1's on
    the real shards.
  - The v2 `tokenizer.json` sidecar is held to its SHA-256 and to BOS, EOS,
    `<image>` and `<PAGE>`. A refused sidecar names its pinned Hugging Face file,
    since `focr pull` does not publish v2 yet.
  - A v2 `.focrq` must declare the pinned two-shard source, and is then refused
    until its recipe contract lands (U2-C3).
  - Short names resolve each model's artifacts by that model's own release
    version (`unlimited-ocr-2.v0.1.0.int8.focrq`); v1's names are unchanged.
- **Unlimited-OCR-2 fails closed before load** (bead U2-A7).
  - Once the header identifies a v2 artifact, the run is judged before its
    tokenizer sidecar or any weight byte is read. A refusal exits 2 and names
    every lever at fault. Before, v2 failed later, after load, with exit 1.
  - Refused for v2: `--experimental-full-int8` and `FOCR_DECODE_INT8`,
    `FOCR_PREFILL_CHUNK`, `FOCR_BATCH_SPINE`, and `FOCR_MOE_SCORE_ORDER=1`.
    U2-C2 re-ran parity with `FOCR_FUSE_SWIGLU`, `FOCR_INT8_AUTOVEC=0`,
    `FOCR_LMHEAD_SHARD` (with `FOCR_LMHEAD_SHARD_TILES`) and
    `FOCR_SOFTMAX_COPY` on; each leaves every v2 decode's ids unchanged, so
    they are supported. `FOCR_MOE_SCORE_ORDER=1` routes experts in score
    order, not the reference's `torch.topk` slot order, and moves the
    int8-FFN decode's ids, so it stays refused.
  - Levers that cannot reach a v2 path are ignored with a stderr warning of the
    new kind `ignored_lever`. These include R-SWA and all-int8 decoder tuning,
    the speculative-decode levers, the batch-spine sub-levers, and
    `FOCR_RESAMPLE`. `focr robot schema` now lists `warning_kinds`.
  - Every `FOCR_*` variable read in `src/` has exactly one row in
    `UOCR2_LEVER_POLICY` (`src/native_engine/lever_policy.rs`). A census test
    fails when a new variable has no row.
  - With no lever at fault, v2 still refuses with exit 2 ("registered but not
    yet implemented in this build") until its forward lands.
  - Forward and multi-page dispatch match exhaustively on the model generation,
    so v2 can never reach v1's R-SWA forward or multi-page loop.
  - `ocr-batch` admits a v2 model once, so its refusal is the run's exit code,
    not a per-image failure.
  - A refused v2 run never starts the resident daemon: the client admits the
    model in its own environment before it connects (bead bd-u77k serves the
    admitted ones).
  - `focr convert --quant int4` refuses v2, and every other model without an
    int4 recipe, as soon as `--model-id` resolves.
- **Unlimited-OCR-2 decoder wired, not yet reachable** (bead U2-B5).
  - The shared Unlimited decoder runs SR-SWA attention with page2d RoPE on
    v2's two supported paths: the conservative cached path
    (`prefill_with_cache_srswa` / `decode_step_with_cache_srswa`, the path the
    certified artifact runs) and the stateless all-f32 path (`forward_srswa`).
    The conservative weight cache holds v2's router weights in f32. v1's
    paths are unchanged, and its token-id goldens still match exactly.
  - `FOCR_SRSWA_DENSE=1` swaps in the dense oracle attention, which is
    bit-identical and much slower.
  - The cached path refuses `FOCR_PREFILL_CHUNK` for v2 (U2-F2 lifts it).
  - The CLI still refuses v2 before load: the v2 prompt and decode loop
    (U2-B6) come next.
  - `parity_ladder` skips its model-gated rungs, and logs why, when
    `FOCR_MODEL_PATH` is a model other than v1 (`native_engine::model_id_at`).
- **Unlimited-OCR-2 reference oracle** (bead U2-A6).
  - `scripts/gen_reference_fixtures_uocr2.py` runs Baidu's HF Unlimited-OCR-2
    (`5632329a`) in f32 on CPU, unmodified, on its own pinned stack (Python
    3.10, torch 2.13.0, transformers 4.52.1). It checks every model file
    against `SOURCE_HASHES.md` first. No part of the reference needed porting
    (OQ-V2-4).
  - It dumps what the v2 parity ladder compares: preprocessed images, prompt
    ids, page2d coordinates and cos/sin; per layer the router's `iq`, `ik`,
    `kbar`, scores, candidate mask, fallback flag, entmax prior and
    topi/bias/valid; the layer inputs and attention outputs; the logits and
    generated ids. This covers the prefill, the first 64 decode steps and
    8 steps either side of every generated `<PAGE>`. The router intermediates
    are recomputed with the reference's own code, and the run fails unless they
    reproduce its outputs bit for bit.
  - Nine fixtures (S1–S4): three single pages, a three-page document, the 2-,
    10- and 20-page lists of `tests/fixtures/multi_page`, and two gundam pages.
    The ids, markdown and `ORACLE.json` are committed in
    `tests/fixtures/uocr2_oracle`; the dumps stay beside the weights.
  - `FLOOR.json` records the reference's own noise. A repeated f32 run is
    bit-identical, and so are bf16 runs at 12 and 4 threads. f32 at 12 vs 4
    threads gives the same token ids on all nine fixtures. Its logits differ
    by at most 4.8e-4 and its layer inputs by 2.3e-4 relative. Even so, 4
    near-tie rows on the 10- and 20-page prompts select different blocks (7
    more only list the same blocks in another order). bf16 is no oracle: its
    tokens leave f32's within 7–94 tokens, and its routing differs on
    thousands of rows.
  - No fixture hit DISC-U2-2's all-(−inf) case. `check_oracle_provenance.py`
    checks the committed fixtures against the v2 pins and input hashes.
- **Unlimited-OCR-2 int8 artifact** (bead U2-C3).
  - `focr convert <v2 checkpoint dir> -o unlimited-ocr-2.v0.1.0.int8.focrq
    --quant int8` converts the two-shard source in 56 s to a 4,173,206,653-byte
    artifact (sha256 `54b8a1ec…5486035b4398`); two runs are byte-identical.
  - The recipe is `unlimited-ocr-2-ffn-int8-attn-bf16-lmhead-bf16-v1`: the same
    2,148 FFN/expert matrices as v1 in int8, and the other 670 tensors at
    source precision. Those include attention, `lm_head`, and every SR-SWA
    `dash_router`/`indexer` tensor.
  - The `FOCR_INT8_ATTN` matcher now accepts only the exact
    `model.layers.{i}.self_attn.{q,k,v,o}_proj.weight` names. Its old suffix
    match would also have quantized the v2 router and indexer projections.
    v1's recipe is unchanged: a v1 re-conversion with this build is
    byte-identical to the verified v1 artifact (`573340…fb592`).
  - `focr convert` without `--model-id` picks the Unlimited-OCR generation
    whose tensor census the source matches. An explicit id that a different
    census matches exits 2 and names both, after reading only the shard
    headers. The zoo models still need `--model-id`.
  - The loader accepts a v2 `.focrq` only with the pinned two-shard
    `source_sha256`, exactly the v2 recipe id, and the recipe's storage dtypes.
    Anything else exits 7 naming the field or tensor, whether the file is
    given by path or found by short name; the wasm int4 id is refused too.
    The search-dir resolver's wasm skip now applies to v1 artifacts only, so a
    v2 file declaring that id gets the named error, not "not found".
  - `focr convert` reports `output_sha256`.
- **The Unlimited-OCR-2 int8 artifact passes its corpus gate** (bead U2-C4,
  DISC-019). Against the f32 reference, all 20 corpus pages read within the
  per-page CER budget of 0.45, pre-registered before the run, and the
  aggregate is 0.0685. v1 in the same run scored 0.1328 against its own f32
  reference. The release ratchet admits v2 over v1: lower bound 0.726 against
  v1's 0.676. The S2 and S3 documents give one body per page.
  - The densest page, page_0590, passes by 0.00004. The near-ties that int8
    flips and their cost are in DISC-019, and `FOCR_DECODE_F32` is the exact
    path.
  - One pass is now sized for 102 pages, re-derived from measured page
    lengths (it was 60).
  - `tests/fixtures/uocr2_v2_goldens/` pins v2's token ids, markdown and page
    events. `scripts/token_golden_gate.sh` checks them whenever the artifact
    is on the machine.
  - The model stays experimental until U2-E4 ships the artifact and its
    tokenizer.
- **Unlimited-OCR-2 preprocessing** (bead U2-B7).
  - `preprocess_image`, `preprocess_bytes` and `preprocess_dynamic` take a
    `PreprocessProfile`, which the engine picks from the model. v2's profile
    applies three rules. Gundam grids have at most 16 tiles (v1 allows 32).
    The small-image rule compares both sides with the tile size. Every resize
    uses the PIL-exact bicubic kernel, whatever `FOCR_RESAMPLE` says.
  - A v2 document page is a 1024 letterbox like a single page. The 640 squash
    stays v1's.
  - On all nine U2-A6 oracle fixtures, the v2 global views, gundam tiles,
    grids and placeholder counts equal the reference's bit for bit
    (`uocr2_l0_preprocess_is_bit_exact_against_the_oracle`).
  - A model-free golden pins v1's preprocessing under both kernels, and it
    still passes: base, the multi-page squash, gundam, and a 1×20 grid only
    v1 allows.
  - The v2 references ignore EXIF orientation; franken_ocr applies it for
    every model (DISC-U2-10).
- **Unlimited-OCR-2 parity ladder L1–L2** (bead U2-C1). The native f32 path is
  compared with the f32 oracle on all nine fixtures, layer by layer.
  - Page2d coordinates, prompt and decode steps alike, are exact, and the RoPE
    tables are within 1 ulp (torch's vectorized cos/sin).
  - At each layer the rung compares the layer input, the router's `iq`, `ik`,
    `kbar`, scores and entmax prior, and the attention output before and after
    `o_proj`. Every one is at cosine ≥ 0.9999. The worst is 0.99999992 on the
    base pages and 0.99999946 on the gundam pages.
  - The remote-block set, the Page Gate and the fallback flag are exact. That
    includes 1,037 and 2,161 fallback queries per layer on the 10- and 20-page
    documents. Run on the oracle's own scores, the router reproduces its entmax
    inputs bit for bit and its selections.
  - Chained, 5 rows out of 9 fixtures × 12 layers select differently, each a
    near-tie within the measured score noise. Two are the swap the reference
    itself makes between 12 and 4 threads. One follows an MoE expert choice
    whose 6th and 7th scores are 4.5e-7 apart.
  - `decoder::forward_srswa_observed` exposes each layer's input, router
    projections, selections and attention context to a test. The production
    forward passes a no-op observer and does the same work as before.
  - The rung needs `FOCR_UOCR2_SOURCE_DIR`, the raw sharded checkpoint. It
    takes about 2.5 minutes in `release-perf`.
  - `scripts/oracle_nondeterminism_floor.py` adds the router stages, attention
    outputs and selected-set flips to `FLOOR.json`, and every existing value is
    unchanged.
- **Unlimited-OCR-2 runs, experimental** (bead U2-B6). `focr ocr --model <v2
  dir> page.png`, `focr ocr doc.pdf --multi-page` and `focr ocr-batch
  --multi-page` decode through v2's own document loop. `focr models` lists it
  as `experimental`, and each run prints a one-line note saying so. It is not
  yet certified against the reference (U2-C2, U2-C4).
  - Each `<PAGE>` the model emits opens a page. A guard holds the count: it
    never allows more markers than pages, bans EOS before the last page, and
    forces the next marker (or EOS) once a page reaches `max_page_tokens`
    (20,000). In a document `--max-length` caps each page, not the whole
    output.
  - The n-gram ban reads only generated ids. Its window is 128 for one page and
    1,024 for a document, and `--ngram-window 0` means 100, as in the
    reference.
  - Pages split on the marker's token id. Text before the first marker is
    prepended to page 1 with a `leading_text` warning, so N pages always give N
    bodies (DISC-U2-9).
  - One pass is sized for at most 102 pages (U2-C4, from measured page
    lengths); a longer document reads in windows (U2-D1b, below).
  - A document that stops early is not silently truncated. At the 131,072
    position limit, or when `FOCR_STAGE_BUDGET_FORWARD_MS` (scaled by the page
    count) runs out, the pages produced are written first. The run then exits 5
    with a `run_error` carrying `finish_reason` (`length` or `budget`),
    `pages_out` and a `v2_length` or `v2_budget` warning. Robot mode emits no
    `run_complete` for it.
  - Dead KV blocks are retired while the guard runs. On the three-page S2
    document with a 50-token page cap, peak KV is 115.8 MB, against 128.2 MB
    unretired, with identical ids. If the retirement detector fires, the
    document is decoded again unretired. `FOCR_SRSWA_RETIRE=0` turns it off.
  - `FOCR_SRSWA_ENTMAX=topm|all` picks the router's entmax domain: HF's top-M
    window (the default) or SGLang's all candidates (D21). Any other value
    exits 2.
  - `run_complete` and `--json` now carry the admission's `ignored_lever`
    warnings. Human stderr still prints them once, at load.
  - Exit 5 now also covers a document that stopped early. `focr robot schema`
    lists the new warning kinds (`v2_length`, `v2_budget`, `leading_text`) and
    the two SR-SWA variables.
  - On the oracle's S1 page the int8 cached decode reproduces the reference's
    50 ids exactly. On the two-page S3 it first differs at step 73, a near-tie
    (logit gap 0.065) that the all-f32 path resolves like the reference. That
    gap is U2-C2's to close.
- **Unlimited-OCR-2 windowed decoding core** (bead U2-D1a), a library API
  (`OcrModel::decode_document_windowed`) that U2-D1b wires into the CLI. A
  document longer than one window decodes as windows of W own pages
  (default 10), with SGLang's semantics, so memory stays bounded at any length.
  - Every window but the last also reads the next window's first page and ends
    on the `<PAGE>` that would open it. Vision runs once per page: the
    lookahead page's block is carried into the next window.
  - A later window reuses its predecessor's tail. It copies that window's last
    page marker, its 128–159-row image tail and the lookahead page, prefills
    only its new pages, splices in the last ≤ 128 ids of text, and decodes from
    a forced `<PAGE>`. Copied keys keep their rotation, because the page base
    keeps each row's page parity. The forced ids are hidden and count for the
    n-gram ban and the guard.
  - A window that cannot reuse is recomputed from its full prompt, and the
    reason is recorded. Only a recomputed last window bans `<PAGE>` on its last
    page (DISC-U2-3). The rows a successor copies are pinned against block
    retirement.
  - Each window yields exactly its own pages. A spent
    `FOCR_STAGE_BUDGET_FORWARD_MS` (per page, scaled by the window's pages)
    stops the document as `budget` with the pages done.
  - Per-window statistics go to `FOCR_TIMING` and the robot `window` event
    (U2-D5).
  - On the f32 cache, every window's forced and generated ids equal the
    independent windowed oracle's (U2-D2a), retirement on. This covers W = 2
    and 3, the one-page variant, a marker-only splice, and three forced
    recomputes.
  - The oracle runs are committed as compact fixtures
    (`tests/fixtures/uocr2_windowed`, bead U2-D2b), so `cargo test` checks them
    without the model. It checks each window's copy plan, text tail, splice
    rows and retained rows, and every KV row's coordinates, which must hash
    equal to the oracle's. With the v2 tokenizer present, the stitched page
    bodies must equal the wheel's byte for byte. One difference remains, on a
    path only a test hook reaches (DISC-U2-12).
- **Unlimited-OCR-2 reads documents of any length** (bead U2-D1b).
  `recognize_document`, and so `focr ocr --multi-page` and `ocr-batch
  --multi-page`, read a v2 document of more than 10 pages in windows of 10
  (U2-D1a's core) instead of refusing one over 60 pages. A document of 10
  pages or fewer still reads in one pass.
  - Pages are read as each window starts, and each raster is dropped once
    preprocessed. At most one window and its lookahead, 11 pages, are held
    between being read and being written out, and vision runs once per page.
  - A page that does not read is skipped and keeps its number. The windows
    are planned over the pages that read.
  - Each window's pages stream to the page sink as the window ends. Every
    windowed `PageResult` names its `window`, and `DocumentResult.windows`
    holds each window's statistics. `FOCR_TIMING` gains a `document:` row
    with pages read, pages skipped, windows, vision encodes and fallback
    recomputes, and the human `ocr-batch --multi-page` summary names the
    windows.
  - A window that stops at its position limit now ends the document, as a
    spent budget or a cancel does, with its completed pages (exit 5, or 6
    for a cancel). Before, the next window ran and the stopped window's
    remaining pages were missing from the middle of the output. The
    `v2_length` and `v2_budget` warnings name the page the stop fell in, or
    "before page N" when a window's budget ran out before its prefill.
  - `PageWindow::Pages(n)` reads in windows of n pages (at most 102), and
    `PageWindow::Off` reads every page in one pass. v1 still reads a document
    in one pass and refuses a window smaller than the document.
- **Directory input, and documents read one page at a time** (bead U2-D0).
  - `focr ocr ./pages/` reads a directory of page images as one document, in
    natural order (`p2.png` before `p10.png`). `--pages`, `--split-spreads`
    and `--multi-page` apply to it as to a PDF. Without `--multi-page` each
    image is parsed on its own, in that order. Hidden files and subdirectories
    are passed over; any other file is left out with one `ignored_files`
    warning (`count`, `examples`) on stderr, `run_complete` and `--json`.
  - `--multi-page` no longer rasterizes every page up front and then clones
    the vector. The forward stage reads each page, preprocesses it and drops
    its raster before reading the next, so a long book holds one raster at a
    time, not every raster twice. `tests/page_source_memory.rs` walks 100
    pages of 5.5 MiB rasters: the process footprint grows by 0.0 MiB for a
    FlateDecode PDF, 1.0 MiB for a JPEG PDF and 0.0 MiB for a directory of
    PNGs. Holding every raster grows it by 546 MiB.
  - Library: `page_source::PageSource` reads a PDF, an image list or a
    directory lazily, keeps a source-page map (skipped pages and spread halves
    keep their numbers), and re-rasterizes a page on demand (`fetch`).
    `OcrEngine::recognize_multi_page_source_with_model` runs a `--multi-page`
    pass over one.
  - `FOCR_TIMING=1` logs a `pagesource` row per page: rasterize time, size and
    bytes, or the skip reason.
- **CLI and robot basics for Unlimited-OCR-2** (bead U2-E1).
  - `--model unlimited-ocr-2` (any model id) searches the model directories
    for that model only. A directory of that name in the working directory no
    longer shadows it, and an artifact of another model under that name exits
    3 naming both.
  - Every tuning flag (`--crop-mode`, `--max-length`, `--temperature`,
    `--no-repeat-ngram`, `--ngram-window`, `--base-size`, `--image-size`)
    reaches the model only when given, so an explicit value that equals v1's
    default still reaches a model whose default differs. v1 runs are unchanged.
  - `--max-page-tokens N` caps the tokens Unlimited-OCR-2 generates per page
    (default 20,000; `0` lifts only this cap). Other models ignore it.
  - `--crop-mode gundam` on an Unlimited-OCR-2 page adds an
    `uncertified_crop_mode` warning. An Unlimited-OCR-2 `--multi-page`
    document refuses gundam (exit 2), since it reads every page as a base view.
  - `run_complete`, a partial `run_error`, `--json`, `-o *.json` and
    `ocr-batch --multi-page --json` carry `model_id` and `source_sha256`: the
    model that ran, and the source digest a `.focrq` records (`null` for a raw
    checkpoint, whose load hashes nothing). The run store's
    `model_version_tag` is now `<model_id>@<source_sha256>`, or `unknown` when
    no model loaded. It used to hold the `--model` path or `default`.
  - One mode-default table (single page, PDF, directory, `--multi-page`,
    `ocr-batch`, `ocr-batch --multi-page`, bare `focr pull`) chooses the model
    when neither `--model` nor `FOCR_MODEL_PATH` names one. Every entry is v1.
    A default that is not installed leaves v1 serving with one `pull_hint`
    warning; that branch waits for a default to change. The first-run
    download offer names the model it would fetch.
  - `focr models` lists `unlimited-ocr-2` as `experimental`, with its `recipe`,
    an `installed` field (a LOCAL column in the table) and the note "best for
    documents and long documents".
- **Unlimited-OCR-2 output reads like v1's** (bead U2-E3b, DISC-U2-13).
  Unlimited-OCR-2 does not use v1's `<|ref|>`/`<|det|>` grounding. It opens
  every block with `<BLOCK>label[<LEVELn>][x1, y1, x2, y2]<FORK>`, which no
  reference renders, so its markdown used to carry those prefixes raw.
  - Each prefix is now handled as v1 handles a grounding span: an `image` block
    becomes `![](images/…)` (and a figure for `--extract-figures`), and every
    other prefix is deleted. Titles stay plain, as in v1.
  - `--json` `layout` lists every block with its label (`title`, `header`,
    `page_number`, `table`, `cross_text`, …) and its box in source pixels. A
    leveled title adds `level` (`<LEVEL1>` gives 1). v1 entries are unchanged.
  - A block prefix cut off by the page token cap stays in the text as emitted.
- **Unlimited-OCR-2 documents come back page by page** (bead U2-E3). The model
  emits exactly one `<PAGE>` per page and the run splits its output on that
  token's id, so each page's output is its own.
  - `--multi-page --json` lists one `pages[]` entry per page read: `page` (the
    source page), `half` on a split spread, `run_index`, `text`, `layout`
    (boxes in that page's own pixels, whatever the other pages' sizes),
    `tokens` and `finish` (`marker`, `eos`, `page_cap`, `length`, `budget`, or
    `cancelled` since U2-E2).
    The markdown is the page texts joined by `<PAGE>`.
  - `--multi-page` now composes with `--split-spreads` and `--extract-figures`
    on an Unlimited-OCR-2 document. Each half of a spread is one page of the
    prompt. After the decode, each page with figures is rasterized again and
    its figures cropped from it, named `page{N}_figure_{M}` (`page{N}l_…` and
    `page{N}r_…` on a half), where N is the source page. `figures[]` entries
    add `half`.
  - Robot `page` events of an Unlimited-OCR-2 document add `source_page`,
    `half` and `model_id`; decoded pages also add `tokens`, `finish` and
    `elapsed_ms`. `page` keeps its meaning: the emission index when decoded,
    the source page when skipped.
  - v1 merges pages, so its `--multi-page --json` gives real `pages[]` only
    when its text has exactly one body per page (decision (a) of the bead).
    Otherwise `pages` stays `[]` and the `v1_page_merge` warning says why: the
    recorded p20 run has 7 bodies for 20 pages. v1 keeps all three refusals,
    and its markdown is unchanged.
  - Library: each page is a `PageResult` (also its `model_id` and
    `elapsed_ms`), returned in U2-E2's `DocumentResult`. The streaming sink
    receives a `StreamedPage` that carries the `PageResult` when the model has
    one.
- **One library call parses a document** (bead U2-E2; **breaking**, hence
  0.10.0). `OcrEngine::recognize_document(model_path, source, &options,
  on_item, on_event)` and its model-level driver `OcrModel::recognize_document`
  replace every `recognize_multi_page*` function. The CLI's `--multi-page`
  and `ocr-batch --multi-page` run on it.
  - The pages come from a `PageSource`: `pdf`, `images`, `directory`, `open`,
    or the new `rasters` for pages already in memory. Each is read, used and
    dropped in turn.
  - `DocumentResult` carries `markdown`, `pages`, `pages_out`, `skipped`
    (pages that did not rasterize, left out of the prompt), `finish_reason`,
    `extra_markers`, `warnings` (the run's `{kind, message, recovery, ...}`
    entries) and `model` (`model_id`, `source_sha256`).
  - A document that stops early is a result, not an error. An
    Unlimited-OCR-2 document stopped by the position limit, the stage budget
    or a cancel returns its completed pages with `finish_reason` `length`,
    `budget` or the new `cancelled`. The CLI writes those pages, then exits 5,
    or 6 for a cancel, with a `run_error` carrying `finish_reason` and
    `pages_out`. Ctrl+C on an Unlimited-OCR-2 document now keeps its pages.
  - `DocumentOptions` (`page_window`, `resume`, with chaining setters) refuses
    what this build cannot honor rather than ignoring it, such as a v1 window
    smaller than the document (v1 has no windowed decoding).
    `PageWindow::Off` reads an Unlimited-OCR-2 document in one pass, however
    long, and the position limit then stops it.
  - `ocr-batch --multi-page` skips an image that does not decode instead of
    failing the run, names it on stderr and lists it in the JSON `skipped`
    (`page`, `image`, `reason`); the run fails only when no image decodes.

  | Removed | Use instead |
  |---|---|
  | `OcrEngine::recognize_multi_page(paths)` / `_with_model(m, paths)` | `engine.recognize_document(m, PageSource::images(paths)?, &DocumentOptions::default(), Box::new(\|_\| Ok(())), None)?.markdown` |
  | `OcrEngine::recognize_multi_page_dynamic(images)` / `_with_model(m, images)` | the same with `PageSource::rasters(images)?` |
  | `OcrEngine::recognize_multi_page_dynamic_streaming_with_model(m, images, sink)` | the same with `Some(sink)` as `on_page` |
  | `OcrEngine::recognize_multi_page_source_with_model(m, source, on_item, sink)` | `engine.recognize_document(m, source, &DocumentOptions::default(), on_item, sink)` |
  | `OcrModel::recognize_multi_page`, `_dynamic`, `_dynamic_streaming`, `recognize_multi_page_source` | `model.recognize_document(&mut source, &options, &mut on_item, on_page)` |
  | `DocumentPages { markdown, pages }` | `DocumentResult`, whose `markdown` and `pages` are the same |
- **`FOCR_DECODE_F32` decodes v1 too** (found in bd-1jx0). Unlimited-OCR v1
  now has the all-f32 cache that v2 gained in U2-C2: the cached decode with
  the FFN/expert weights widened to f32 instead of int8. It reproduces the f32
  reference on the CJK stream pages, which the shipping int8 path misreads.
  Like v2's, it needs the raw checkpoint. Before, v1 ignored the variable and
  ran the int8 path. Setting it together with the full-int8 decoder
  (`FOCR_DECODE_INT8` or the library override) is now a usage error.
- **`focr pull <model>` installs a model as one package** (U2-E4, bd-jprb).
  A model that lives in its own cache directory (`models/<model>/`) is
  assembled in a hidden sibling directory, verified, and swapped in whole, so
  its artifact and tokenizer always come from the same pull. Files already in
  place are hard-linked into the new package, not downloaded again. If a pull
  is interrupted mid-swap, the next pull of that model restores the previous
  package before it does anything else, and `focr doctor` reports the state
  (`interrupted_package_install`, `superseded_package_left`,
  `abandoned_package_stage`) with that pull as the repair. The default
  model's flat files are renamed in only after all of them have verified, so a
  failed download no longer leaves a new artifact beside an old tokenizer. The
  model search no longer reads hidden directories. `focr pull --json` writes
  one NDJSON line per step on stderr: each part with its expected and computed
  SHA-256, each whole-file check, and the install outcome (`installed`,
  `cached`, `rolled_back`, `refused`, `recovered`). A manifest model entry may
  carry a `version`, which every artifact filename must contain and which
  must match the version this runtime runs. A missing `--model <id>` names
  `focr pull <id>` when this release publishes that model.

### Fixed

- iOS: exporting a result whose name came from another app (a shared item or a picked file) could write outside the temporary export folder. Export names are now flattened to one plain file name.

- **v1 `--multi-page` refuses a prompt over the position budget before any vision
  forward** (bead bd-ixl3). It ran the vision tower over every page and only then found
  that the prompt alone left no position to generate, so a document of more than about
  295 pages (111 prompt positions each at the 640-pixel multi-page size) spent every
  page's vision forward on an error it was always going to get. The prompt's length
  depends only on the page layout, so the check now comes first, as it already did for
  Unlimited-OCR-2. The error text is unchanged.

- **`ocr-batch` under `FOCR_BATCH_SPINE=1` reports a runaway v1 page** (bead bd-iv8d).
  The spine branch never read a decode report, so a page the runaway guard stopped came
  back as a success: its text cut short, exit 0, no `finish_reason`. `FOCR_BATCH_SPINE=1`
  alone was enough, since with the default v1 artifact the batch falls back to one decode
  per image and that decode's guard fired unreported. The int8 spine itself (int8
  requested) never consulted the guard, so a repeating page there decoded to the
  32,768-token limit, unlike the sequential loop it is meant to match byte for byte. Each spine stream now carries the guard a single page
  gets, and the batch keeps one decode report per image
  (`OcrEngine::take_batch_decode_reports`). A runaway image is written, marked failed and
  exits 5, as in the sequential loop. Its JSON now carries `finish_reason` and warnings as
  well.

- **`ocr-batch` under `FOCR_BATCH_SPINE=1` reports each OneChart page's chart verdict**
  (bead bd-v37k). The dense OneChart batch worked out every page's verdict and then kept
  only its text, so the JSON lost `chart` and an unverified chart came back without its
  `chart_unverified` warning. The batch now keeps one verdict per image
  (`OcrEngine::take_batch_chart_page_metas`), and the spine reports it as the sequential
  loop does.

- **`focr robot schema` declares `raw` on `run_complete`** (bead bd-86kj). `focr ocr
  --robot --raw` adds the undecorated decode to `run_complete` as `raw`, but
  `event_fields` did not list it, so a consumer validating the stream against the schema
  rejected the event. The field is now optional on `run_complete`, in `robot.rs` and the
  frozen `tests/fixtures/robot_schema_v1.json` alike.

- **v1 `--multi-page` warns when it writes more pages than it was given** (bead bd-17zw).
  A v1 document decode that wrote more page bodies than pages got no warning, and those
  outputs are badly wrong: of 32 U2-C5a documents, 7 did it, with edit distance 0.25 to
  0.86, and one wrote 99,896 characters against 5,955 in the ground truth. Such a run now
  gets a `v1_extra_pages` warning with `expected` and `got`, however the decode stopped,
  and its recovery says to parse the pages independently.
- **Unlimited-OCR-2 `--multi-page` warns when the per-page cap closes a page** (bead
  bd-jem5). A page that runs to `--max-page-tokens` (default 20,000) is almost always a
  runaway, yet the run finished `stop` with no warning. U2-C5a's document 0789 counted
  "814 815 816 …" on page 3 up to the cap, and the document scored edit distance 0.855
  where v1 reading page by page scored 0.159. Such a run now gets a `v2_page_cap` warning
  that lists the capped pages in decode order. The run still exits 0. A served run builds
  its warnings from the decode report the daemon returns, so it reports this one too.
- **`--task chart` and `--task formula` pad the image to a square** (bead bd-pi74).
  GOT's upstream resize stretches every image to a square, and on these two tasks that
  costs more than quantization does, on the f32 checkpoint too. Charts with every value
  right went from 20 to 29 of 36, and formulas from 1 to 3 of 8. `--format` alone and
  every other task keep the upstream resize: a padded table is read as SMILES. The
  daemon protocol moves to 4, so a stale daemon is restarted, not silently unpadded.
- **`--task chart-data` says when its reading is unverified** (bead bd-a7zs). OneChart's
  text gave usable values on 0 of 36 clean charts, and its reliability check never
  reached a verdict, yet nothing reported that. JSON results now carry `chart:
  {pred_locs, reliable_distance, reliable}`, and `pred_locs` is the number head, the part
  that does work: within 10% of the range on 31 of 36. A run that did not verify also gets
  a `chart_unverified` warning. This holds through the daemon too.
- **Ctrl+C on a served page keeps its text and stops the daemon's decode** (bead
  bd-toeb). A client cancelled while the resident daemon decoded its page exited 6
  with nothing written, and the daemon decoded the abandoned page to its end, holding
  the cores the next run needed. The client now half-closes its connection and waits
  up to 5 s for the answer the cancel produces, and the daemon stops a request whose
  client has gone. A served Unlimited-OCR-2 page then writes the text decoded so far
  and exits 6, as it does inline. On real v2 weights, a dense page cancelled mid-decode
  wrote 772 of its 1,029 characters, a prefix of the uncancelled page, about a second
  after the signal, and the next served run took no longer than one on an idle daemon.
  The daemon protocol moves to 6.
- **GOT's KV-cache decode keeps attention in the precision the file stores** (bead
  bd-kd75). It quantized every attention projection to int8 at load, so an artifact
  that keeps attention BF16 decoded like an all-int8 one there and only the slow
  re-prefill path read it as stored. The published all-int8 artifact reads as before,
  byte for byte, on 51 frozen readings. An artifact with BF16 attention read 28 of 36
  probe charts against the published artifact's 29, decoding 4% slower with 0.43 GB
  more peak memory, so the published recipe stays (`artifacts/accuracy/bd-kd75/`).
- **A page past its budget no longer takes the next pages with it** (bead bd-3ttp). The
  forward stage's timeout reported the failure and left the decode running, so in
  `ocr-batch`, the daemon or a library the following inputs competed with it for every
  core and timed out too. On real weights under a 45 s budget, a 30 s page after a 95 s
  page failed on both old runs and read on both fixed runs, with the same text as alone.
  A stage past its budget now stops at its next checkpoint before the timeout returns.
  Unlimited-OCR-2 already stopped itself.
- **`ocr-batch` says how each page ended** (bead bd-hntz). Every decoded page read
  `ok: true`, so a page the stage budget cut off looked like a clean one, and the
  warnings `focr ocr` gives for the same stop were dropped. Rows now carry `finish_reason`
  and `warnings`, and a stopped Unlimited-OCR-2 page keeps its text but reads `ok: false`
  and counts as failed, including in `--progress-events`. `focr ocr --json` and `-o
  out.json` gain `finish_reason` too: the README promised `finish_reason: length` for a
  truncated document, and only the robot stream carried it.
- **The GOT `--format` corpus has real scores** (bead bd-fqn1). The lenient smoke tests
  passed garbage: a formula read as SMILES contained `=`. Frozen readings on int8 and
  f32 now hold each asset to an exact score, and the README says which lanes misread.
- **The speculative-decode gate proves the loop ran** (bead bd-2dui). The loop
  lives only in the experimental all-int8 decoder, so on the default artifact
  `scripts/spec_gate_e2e.sh` compared two identical decodes and passed. It now
  arms that decoder for both arms, reads the rounds from the ON arm, and fails a
  page that never entered the loop. Three pages, including page_0590, ran 999
  rounds and stayed byte-identical.
- **Gauntlet build receipts say where the binary was built** (bead bd-2mo.30.14).
  `rch exec` fails open to a local build and cannot be told to stay local, so a
  receipt could prove neither the machine nor the toolchain behind its binary.
  Evidence builds now run locally by real cargo, and a `focr-build-receipt/v2`
  receipt names `cargo` as the runner. A receipt naming RCH is refused.
- **A served error reads as an inline one does** (bead bd-fuh2). An error from the
  resident daemon crossed the wire with its prefix and got it again on the client:
  `input decode error: input decode error: …`.
- **Every model installs as one package** (bead bd-jprb). `focr pull` used to
  put the primary model's artifact and tokenizer directly in the cache root,
  one file at a time, so a crash between them could pair a new artifact with an
  old tokenizer. The primary now installs under `models/unlimited-ocr/` the way
  every other model does, and the directory replaces its predecessor in one
  rename. The resolver searches packages before the cache root, so a flat
  install from an earlier release still loads until a pull puts the package in
  front of it. `focr doctor`'s format and readability checks look inside
  packages, and the pull transaction outcome `incomplete` is gone.
- **`--task` is judged by the model in the file, not by its filename** (bead
  bd-3ryl). A task the loaded model cannot serve used to pass or fail on the
  filename, then return plain OCR text with exit 0 when the header disagreed.
  `--task` now reads the header first and exits 2, naming the task, the model
  the file holds and the models that serve it.
- **Two first runs no longer fail on a store neither has finished** (bead
  bd-qnps). On a machine with no run store yet, parallel `focr` runs could see
  `_meta` with no row or fail creating a table another had just made, so `focr
  runs` exited 1 with nothing on stdout. In a reproduction, 92 of 160 concurrent
  openers failed; 640 of 640 now succeed. The schema is created in one
  transaction, a process that loses the race retries and finds the winner's
  tables, and a store with anything but one `_meta` row is refused.
- **A stopped resident daemon costs seconds, not ten minutes** (bead bd-mapo). A
  daemon that accepted a connection and then said nothing held `focr ocr` for the
  full 600 s read timeout. The daemon now answers each connection from its own
  thread, even while its model serves another request, and a client that hears
  nothing for 5 s runs inline. A busy daemon still queues its clients. The wire
  protocol moved to 2, so an older daemon retires.

- **Ctrl+C stops `focr ocr-batch`** (found in bd-mgd3). The interrupted image was
  recorded as a failed image, the loop went on to the next one, and the run
  exited 0. It now stops at that image, reports the images that ended, adds
  `"stopped": "cancelled"` under `--json`, and exits 6.

- **A batch that read no image no longer exits 0** (bead bd-znwm). `focr
  ocr-batch` with a missing model, or with every image unreadable, reported each
  failure and then succeeded. It now exits with the first failure's code, as a
  document does (D24). A batch with at least one image read still exits 0.

- **focr-ios and focr-wasm compile again** (found in U2-E2). Unlimited-OCR-2's
  document loop read the forward stage budget through a function that only
  the `native` feature built, so the library failed to compile with the
  features the iOS and browser crates use (`pdf`, `mmap`). The workspace
  check hid it, because cargo unifies features across members. The budget
  is now read in every build, so an embedder driving `OcrModel` directly gets
  the same cooperative budget.

- The resident daemon is no longer started for a model whose header this
  binary refuses (a newer format, an unknown checkpoint). The run fails inline
  with the same error, instead of leaving a daemon that can never load the
  model idling for 10 minutes.

- A PDF page stored as FlateDecode samples is inflated into one buffer of its
  declared size. The buffer used to grow by doubling, and on macOS the freed
  blocks stayed in the process: walking 100 such pages grew the footprint by
  516 MiB, though no page was kept. It now grows by under 1 MiB.
- `ocr-batch --multi-page` now applies each image's EXIF orientation, as a
  single image always did and as the reference's `infer_multi` does
  (`load_image` → `ImageOps.exif_transpose`, `MU:27-34`). Only an image with a
  non-identity Orientation tag changes; the PNG corpus has none, and its token
  goldens are unchanged.

- **640-pixel views now match the reference: v1 multi-page and gundam tiles
  in both models** (bead bd-p8hu). For a 640 view, both vision towers fit their
  learned position tables to the smaller patch grid (SAM 64→40, CLIP 16→10).
  These views are v1's multi-page squash and the gundam tiles of both models.
  The reference resizes with torch's antialiased bicubic; franken_ocr used
  plain bicubic, a different filter.
  - The resize is now `nn::resize_bicubic_aa`, shared by both towers. It is
    bit-identical to torch 2.13 on the real tables.
  - Unlimited-OCR-2 gundam: the two oracle pages' merged `inputs_embeds` sat at
    cosine 0.983 and 0.931, and every layer's block routing then differed on
    120–300 rows. They now agree with the oracle to cosine ≥ 0.9999995 at every
    layer.
  - v1 `--multi-page`, character error rate against the reference's output
    (the f32 parity rungs, DISC-004):
    - 2 pages: 0.179 → 0.052. The int8 run now stops after 90 tokens (the
      reference takes 103); it used to loop to 432.
    - 10 pages: 0.405 → 0.319. The int8 run stops at 6,435 tokens (reference
      7,117), where it used to run to 30,310.
    - The rungs' budgets tighten to match (0.25 → 0.10 and 0.50 → 0.40). The
      10-page rung now checks two plate lines instead of three. The third is
      an exact bf16 logit tie in the reference model itself, which torch's own
      f32 run resolves differently.
    - The v1 token goldens for the three multi-page documents are recaptured.
      The single-page goldens are unchanged.
  - Base mode never resizes, so single-page base output is byte-identical.
- fix: multi-page streaming no longer stops emitting page events after a split
  multi-byte character (CJK). Byte-level BPE often spells a rarer Chinese or
  Japanese character, or an emoji, as several tokens. Streaming used to re-decode
  the ids so far, hit the half character as invalid UTF-8, and stop for the rest
  of the run, final page included; the final text was always right. A UTF-8-safe
  incremental decoder (`tokenizer::StreamDecoder`) now holds a split character
  back until it is complete. On two Chinese test pages the old path streamed 0 of
  2 page events and the new one streams both.
- The `--multi-page` help text and README no longer claim a document "must fit the
  32K context (~290 pages)". The budget is shared with the output, so ≈29 dense
  pages, and longer documents now say so.
- `scripts/fetch_sources.sh --verify` checks exactly the files it fetched. It used
  to also try the large-source rows (tokenizer, weight shard), which it never
  fetches.
- Model identity no longer depends on which model is the default (bead U2-A2).
  - A `.focrq` without a `model_id` is Unlimited-OCR v1, permanently. The writer
    omits the key for v1 only, so v1 artifacts stay byte-identical.
  - A raw safetensors shard is identified by the exact tensor census it matches
    and refused when it matches none; before, every raw shard was assumed to be
    the default model.
  - Opening a v1 model now checks the `tokenizer.json` beside it before reading
    any weights: its SHA-256 must be the pinned `a02f8fd5…55a8b4`, and every
    required added-token id must map to its expected text. A foreign sidecar
    used to be accepted silently.
  - `focr pull --json` reports the pulled model's own license notice when the
    manifest entry has none, instead of the Unlimited-OCR notice.
  - Library API: `dist::required_quant_recipe` is replaced by
    `ModelArch::required_quant_recipe`. The zoo recipe-id constants moved from
    `dist` to `model_arch`.

## [0.9.1] - 2026-09-28

A patch release for `--multi-page` output (GH #17).

### Fixed

- **`--multi-page` no longer drops text the model emits outside `<PAGE>`
  markers (GH #17).** Page assembly followed the reference implementation's
  `split('<PAGE>')[1:]`, which discards everything before the first marker.
  When the model skipped the opening marker, which is common on single pages,
  the whole transcription was thrown away and the output file held only
  `<PAGE>`. Text before the first marker is now kept as the first page, a
  decode with no markers at all is kept as one page, and the streaming
  (`PageStream`) path does the same.
  ([`5707079`](https://github.com/Dicklesworthstone/franken_ocr/commit/5707079),
  [`1b6a3e4`](https://github.com/Dicklesworthstone/franken_ocr/commit/1b6a3e4))
- The progress reporter releases its lock before calling the progress sink, so
  a sink that reports progress itself can no longer deadlock the run.
  ([`c84df0e`](https://github.com/Dicklesworthstone/franken_ocr/commit/c84df0e))

### Changed

- Built against Asupersync 0.5.0 and FrankenSQLite 0.4.0.
  ([`fad3731`](https://github.com/Dicklesworthstone/franken_ocr/commit/fad3731))

### Internal

- A formatting sweep after 0.9.0 re-indented JSON files whose exact bytes are
  pinned by sha256, including the embedded Unlimited-OCR model manifest, which
  made an unreleased build refuse to load its default model. The pinned bytes
  are restored, and `tests/pinned_fixture_hashes.rs` now fails when a pinned
  file changes or goes missing.
  ([`99af6d1`](https://github.com/Dicklesworthstone/franken_ocr/commit/99af6d1),
  [`0cfed7b`](https://github.com/Dicklesworthstone/franken_ocr/commit/0cfed7b),
  [`b4b56cf`](https://github.com/Dicklesworthstone/franken_ocr/commit/b4b56cf),
  [`5641143`](https://github.com/Dicklesworthstone/franken_ocr/commit/5641143))
- `scripts/check.sh` runs green again: the installer end-to-end test checks the
  in-repo release inputs instead of the GitHub workflow files removed when
  releases moved to dsr, and a PDF fixture added after 0.9.0 is declared in the
  fixture manifest. Clippy findings on the pinned nightly are fixed.
  ([`b62a0f3`](https://github.com/Dicklesworthstone/franken_ocr/commit/b62a0f3),
  [`9d8d14d`](https://github.com/Dicklesworthstone/franken_ocr/commit/9d8d14d),
  [`90547f6`](https://github.com/Dicklesworthstone/franken_ocr/commit/90547f6))
- Most other commits since 0.9.0 are iOS app work (`ios/`, `focr-ios`), which
  is not part of the `focr` binary.

## [0.9.0] - 2026-08-22

Tall full-page capture support (GH #15): browser-extension "full page"
screenshots with extreme aspect ratios no longer come back near-empty with
exit 0.

### Added

- **Tall-capture strip routing (GH #15).** Single images at least 3× taller
  than wide are automatically OCRed as smart-cut horizontal strips: cut lines
  are chosen at minimum-ink rows so text lines are not severed, each strip runs
  through the standard pipeline, and layout boxes are retranslated into
  whole-image coordinates. ([`6b30d36`](https://github.com/Dicklesworthstone/franken_ocr/commit/6b30d36))
- **Low-yield guard.** Runs on images ≥ 0.5 MP that produce fewer than
  50 characters per megapixel now mark the result as `low_yield` on the
  `run_complete` robot event and warn on stderr. Opt-in `--fail-on-low-yield`
  converts that condition into new stable exit code 8 so automation can stop
  treating silent near-empty output as success. Robot schema stays v1
  (additive fields); the frozen schema fixture, surface matrix, and parity
  pins were updated in lockstep.

### Changed

- Path-dep pins refreshed: asupersync 0.4.9, fsqlite 0.3.8
  ([`59599bf`](https://github.com/Dicklesworthstone/franken_ocr/commit/59599bf)).
- README documents the tall-capture behavior and the low-yield contract.

### Fixed

- crates.io package now ships `models/manifest-v2.json`, repairing
  `cargo install` builds of the embedded pull manifest
  ([`44150fa`](https://github.com/Dicklesworthstone/franken_ocr/commit/44150fa)).

### Known gaps

- The tall-capture path is verified by 18 unit tests on synthetic tall images
  (including the exact 494×2000 incident shape from GH #15); a model-level
  end-to-end run on real full-page captures was not part of the release gate
  because model weights are not present on the build hosts' gate machines.

## [0.8.0] - 2026-08-19

This release ships the resident warm-model daemon (GH #9), repairs the
installer's latest-release resolution (GH #12), makes `focr --version`
machine-parseable (GH #13), and adds the unlimited-timeout escape hatch
(GH #10) plus agent-facing robot-schema self-description upgrades. The
immutable `v0.7.0` Unlimited-OCR model artifact is unchanged and remains
the embedded-manifest pin.

111 commits on [`main`](https://github.com/Dicklesworthstone/franken_ocr/compare/v0.7.2...main) after [`v0.7.2`](https://github.com/Dicklesworthstone/franken_ocr/releases/tag/v0.7.2) (2026-07-12 → 2026-08-19). No later `v*` software tag exists. One additional GitHub Release in this window is a **model-artifact** tag, not a SemVer bump: [`models-unlimited-wasm-v1`](https://github.com/Dicklesworthstone/franken_ocr/releases/tag/models-unlimited-wasm-v1) (2026-08-11, "Unlimited-OCR wasm-int4 browser artifact (v2, calibration-aware)").

### Delivered capability

- Browser wasm/int4 path with a hash-pinned `models-unlimited-wasm-v1` artifact release.
- iOS staticlib C ABI + Xcodegen app, plus a Hugging Face-first weight mirror.
- Resident warm-model daemon that preserves the `focr ocr` contract.
- Janitor: `COMPREHENSIVE_PLAN_FOR_FRANKEN_OCR.md` now lives under `docs/planning/`.

### Closed workstreams

- GitHub issues #9 (resident daemon), #10 (forward-stage budget), #12 (installer `/releases/latest` confusion).
- Tracker: [`.beads/issues.jsonl`](https://github.com/Dicklesworthstone/franken_ocr/blob/main/.beads/issues.jsonl).

### Representative commits

- [`add3cb1`](https://github.com/Dicklesworthstone/franken_ocr/commit/add3cb154) / [`0e8c058`](https://github.com/Dicklesworthstone/franken_ocr/commit/0e8c05813) — wasm/int4 browser path.
- [`ef8b379`](https://github.com/Dicklesworthstone/franken_ocr/commit/ef8b3794d) — iOS C ABI + Xcodegen app.
- [`b07019e`](https://github.com/Dicklesworthstone/franken_ocr/commit/b07019e02) — resident warm-model daemon (GH #9).
- [`bcacc89`](https://github.com/Dicklesworthstone/franken_ocr/commit/bcacc89db7f39d354b50a79cc8c19b9c10d6b6fb) — move the comprehensive plan into `docs/planning/`.

### Added

- **Browser wasm path + calibration-aware int4.** Native feature split and `focr-wasm` boundary, dual serial/threaded wasm lanes, streaming SHA-256 loader, optional rayon pool, and a wasm32 simd128 int8/int4 kernel island (measured 2.69× on the real browser page) ([`add3cb1`](https://github.com/Dicklesworthstone/franken_ocr/commit/add3cb154), [`0e8c058`](https://github.com/Dicklesworthstone/franken_ocr/commit/0e8c05813)). Scanned-PDF-on-wasm, playground progress UI, multi-arch playground (PDF pages, GOT format, SmolVLM2 Q). The `models-unlimited-wasm-v1` GitHub Release is the hash-pinned browser artifact ([`094c604`](https://github.com/Dicklesworthstone/franken_ocr/commit/094c604c0)).
- **iOS staticlib C ABI + Xcodegen app** ([`ef8b379`](https://github.com/Dicklesworthstone/franken_ocr/commit/ef8b3794d)). Multi-page PDF walk with document-level progress, HTML export / pasteboard / keep-awake, Hugging Face-first weight fetch with digest-on-arrival, App Store privacy policy. Streamed SAM (GOT-OCR2 / OneChart) and SigLIP (SmolVLM2) towers cut residency; uniform-g32 int4 was measured and rejected ([`43c72d6`](https://github.com/Dicklesworthstone/franken_ocr/commit/43c72d68f)).
- **Hugging Face weight mirror.** Digest-gated publisher and manifest that tries Hugging Face first and GitHub second, so playground/iOS bandwidth is no longer served only from GitHub Releases ([`e4c9cb9`](https://github.com/Dicklesworthstone/franken_ocr/commit/e4c9cb9cd)).
- **Resident warm-model daemon (GH #9).** Eligible single-image `focr ocr` runs
  are now served by a per-model background process that keeps the loaded
  weights in RAM between invocations, so back-to-back runs skip the
  multi-gigabyte artifact load. Loopback-TCP with a 0600 token state file
  (identical behavior on Linux/macOS/Windows), spawned on demand from the same
  binary, strictly serial service, idle auto-exit after 10 minutes
  (`FOCR_RESIDENT_IDLE_SECS`). The daemon re-verifies binary version, model
  identity, artifact mtime/length, load-resolved decode/preprocess options
  (rehydrating on change), and an inference-environment fingerprint (every
  `FOCR_*` variable except a short transport/telemetry exempt list) on
  every request; any transport-shaped problem falls back to the classic
  in-process load, so the observable contract of `focr ocr` is unchanged.
  Opt out with `--no-resident` or `FOCR_NO_RESIDENT=1`
  ([`b07019e`](https://github.com/Dicklesworthstone/franken_ocr/commit/b07019e02)).
- `FOCR_STAGE_BUDGET_FORWARD_MS=0` (or `unlimited`) now disables the forward
  stage timeout entirely instead of being silently ignored (GH #10).
- Robot `run_error` events carry a machine-consumable `recovery` field (one
  actionable next step per error category), and `focr robot schema` now
  self-describes the steering environment variables, an `agent_discovery`
  command map, and the stdout stream contract; the stale "skeleton" status
  string is corrected.
- Root `focr --help` gains an agent-orientation footer pointing at
  `focr robot triage` / `schema` / `selftest` / `focr models --json`.

### Fixed

- `install.sh` and `install.ps1` no longer trust `GET /releases/latest`, which
  broke every fresh install once the `models-unlimited-wasm-v1` weights release
  became the repository's most recent release: both installers now enumerate
  `/releases` and select the newest semver `v*` tag (GH #12).
- `focr --version` prints only `focr <semver>` to stdout; the source/model
  license attribution lines now go to stderr, so version parsing in pipelines
  and idempotent updaters works with the conventional idiom (GH #13).
- Resident daemon: clamp `FOCR_RESIDENT_*_SECS` so `Instant + Duration` cannot
  panic; complete the schema env roster.

### Janitor docs-reorg wave (2026-08-19)

- [`540e531`](https://github.com/Dicklesworthstone/franken_ocr/commit/540e531a7190633a1ddbd9eb871d5a2798513a9a) — untrack skill-loop scratch.
- [`71761bd`](https://github.com/Dicklesworthstone/franken_ocr/commit/71761bdfd630b0a646b76e3c81650e6d564375e5) — untrack beads recovery snapshots already gitignored.
- [`bcacc89`](https://github.com/Dicklesworthstone/franken_ocr/commit/bcacc89db7f39d354b50a79cc8c19b9c10d6b6fb) — move [`COMPREHENSIVE_PLAN_FOR_FRANKEN_OCR.md`](https://github.com/Dicklesworthstone/franken_ocr/blob/main/docs/planning/COMPREHENSIVE_PLAN_FOR_FRANKEN_OCR.md) into `docs/planning/`.

## [0.7.2] - 2026-07-12

This patch release makes the exact pinned source closure portable, certifies the
default parallel R-SWA decode path on the current tree, and hardens the native
Windows installer gate without changing the immutable Unlimited-OCR model
payload.

### Changed

- Replace host-specific `/dp/asupersync` dependency paths with the portable
  pinned sibling layout used by CI, dist, fuzzing, and downstream source builds.
- Record a strict current-tree A/B for parallel R-SWA attention: the focused
  decode median improved by 11.94%, the capped 20-page decode median improved by
  8.53%, and both workloads produced byte-identical cross-arm output.
- Binary SemVer remains independent from model-artifact SemVer: the `v0.7.2`
  executables continue to consume the exact hash-pinned `v0.7.0` conservative
  Unlimited-OCR artifact.

### Fixed

- Remove release-time source rewriting for asupersync paths so fresh clones and
  all six native build targets consume the same immutable source closure.
- Give the Windows offline-installer lock holder up to 30 seconds to publish its
  deterministic readiness marker, and emit its captured logs on early exit or
  timeout.

### Verification

- The exact pinned dependency closure passed `scripts/check.sh`, including all
  repository validators, installer E2E, formatting, locked all-target check,
  clippy, 1,046 passing library tests with one ignored test, integration suites,
  doc tests, and UBS.
- The committed performance receipts bind the subject binary, 22,489-entry
  source manifest, model and tokenizer hashes, five measured runs per arm after
  warmup, quiet-host preflight, and byte-identical outputs for both workloads.

## [0.7.1] - 2026-07-11

This patch release restores reproducible Windows distribution and tightens the
current-tree performance evidence boundary without changing the immutable
Unlimited-OCR model payload.

### Changed

- Binary SemVer is independent from model-artifact SemVer: the `v0.7.1`
  executables continue to consume the exact hash-pinned `v0.7.0` conservative
  Unlimited-OCR artifact.
- CI and distribution workflows now pin the exact asupersync revision carrying
  the Windows socket-handle fix, and tag rebuilds bind their source and sibling
  dependency inputs to immutable Git objects.

### Fixed

- Preserve canonical LF manifest bytes on Windows, hash executable bytes in
  binary mode, and accept canonical multiline `focr --version` output in the
  native release and offline-installer path.
- Reject build-input drift during exact-tag rebuilds and require accuracy-risky
  attention/KV environment opt-ins to be truthy rather than merely present.
- Reject incomplete or failed batch results and incomplete decode-phase timing
  evidence in the current-tree gauntlet, with explicit writable cache and
  scratch roots for reproducible large-model runs.

### Verification

- The exact pinned dependency closure passed `scripts/check.sh`, including all
  validators, installer E2E, formatting, locked all-target check, clippy, 1,048
  runnable library tests, integration suites, doc tests, and UBS.
- CI run `29160016305` and dist run `29160016312` passed the Windows x86-64 and
  ARM64 check, build, native test, no-weights smoke, checksum, offline
  `install.ps1`, evidence-binding, and artifact-upload stages.

## [0.7.0] - 2026-07-10

This release hardens the native Unlimited-OCR path around exact reference
semantics, artifact identity, rollback safety, and reproducible distribution.

### Added

- An embedded 2,710-tensor Unlimited-OCR census with exact name, shape, dtype,
  source-size, recipe, and provenance validation for both full loads and bounded
  availability probes.
- A reproducible Torch 2.10 CPU MoE fixture generator covering 2,048 unsorted
  top-k cases and 256 production-width routed-reduction cases.
- An interactive stderr progress bar for long multi-page PDF and sequential
  `ocr-batch` runs, reporting pages, percent, elapsed time, and ETA. It is
  disabled for robot/JSON output, non-interactive stderr, `TERM=dumb`,
  `FOCR_TIMING`, and `FOCR_NO_PROGRESS=1`; end-to-end tests pin the
  machine-output boundary.
- Strict source-root and evidence-path binding for gauntlet rows and release
  certificates, plus committed evidence from a 14-pass optimization campaign.
- Native release matrices for Apple Silicon, Intel macOS, Linux x86-64/ARM64,
  and Windows x86-64/ARM64, with no-weights execution smoke tests for every
  staged binary.
- An embedded schema-v2 model manifest that pins the versioned 4.16 GB
  conservative Unlimited-OCR artifact and its three GitHub release parts while
  preserving the schema-v1 endpoint consumed by v0.6 binaries.
- Fail-closed CI, model-parity, performance, and distribution evidence
  producers plus a strict finalizer that refuses certification without fresh
  workflow receipts and three registry-pinned OpenPGP signers.

### Changed

- MoE routing now reproduces pinned Torch 2.10 CPU `topk(sorted=False)` slot
  order and the model's `[tokens, 6, 1280]` reduction order across f32, int8,
  batched prefill, and decode. `FOCR_MOE_SCORE_ORDER=1` retains the prior
  deterministic score-order policy as a truthy-only rollback.
- R-SWA checkpoints now bind cache identity and lineage epoch, rejecting
  cross-cache, cloned-cache, abandoned-branch, overflow, and ABA rollbacks
  before mutation.
- Model files load into owned bytes by default. `FOCR_MMAP=1` is an explicit
  capability opt-in, and both paths retain the same descriptor through
  validation and load.
- Installer version discovery fails closed, and post-install execution must
  report the exact requested semver. Unix and PowerShell installers now use
  destination-scoped locks, staged verification, atomic replacement, and crash
  recovery without clobbering an existing binary.

### Fixed

- Reject overlapping `.focrq` data/scale ranges and unknown architecture IDs in
  both full and bounded parsers.
- Pin CI and distribution actions to real commit objects and align clean-runner
  sibling revisions with `Cargo.lock` package versions.
- Restore clean termination on the adversarial `page_0590` table: the exact
  Torch route emits EOS at 4,033 tokens instead of exhausting the 12,000-token
  diagnostic cap.
- Reject source checkpoints that do not match the pinned Unlimited-OCR shard
  identity before conversion can emit an artifact the production loader would
  refuse.
- Make pull locks process-scoped and reusable after crashes, preserve the
  working model on failed replacement, and distinguish live staging downloads
  from orphaned partial files in `focr doctor`.
- Anchor strict certificate self-test round dates to the fixture clock so the
  freshness checks remain valid across UTC date changes.

### Verification

- The conservative exact-recipe artifact completed all 20 pinned pages with no
  missing results and normalized aggregate CER `0.19307925` against the `0.25`
  budget. The known `page_0590` tail remains documented at CER `0.61648860` and
  is not represented as individually exact.
- The full 6.67 GB source shard and 4.16 GB conservative artifact independently
  matched all 2,710 embedded tensor entries and their pinned whole-file hashes.
- SIMD self-test passed 44/44 model-shape and worst-case-overflow cases on Apple
  M4; exact MoE policy subprocess tests and batched parity passed on the final
  implementation.

## [0.6.0] - 2026-07-08

The first evidence-bundled performance release. It promoted only the rows that
survived the pinned-reference gauntlet and made the certification bundle itself a
release input.

### Added

- A reproducible release-certification bundle with scorecards, source evidence,
  convergence rounds, and a fail-closed 13-cell ship gate.
- A formal Unlimited-OCR head-to-head lane against pinned Torch BF16 CPU with
  thread, allocator, precision, and workload receipts.

### Performance

- Certified SmolVLM2's int8/refined `lm_head`, reducing head time by about 6x and
  decode time by about 40% on the measured fixture.
- Recorded the accepted Unlimited-OCR head-to-head rows: 3.41x and 2.81x
  end-to-end speedups on the two pinned workloads at matched thread counts.

### Fixed

- Hardened the first real gauntlet runbook against three evidence-linkage and
  aggregation defects before certification was allowed to pass.

## [0.5.2] - 2026-07-08

### Performance

- Added a read-only mmap weight-loading capability and measured its warm-cache
  startup benefit. This was the default in `0.5.2`; current main has since made
  owned bytes the safe default and retained mmap as an explicit immutable-inode
  opt-in.
- Cached OneChart and SmolVLM2 model statics across page runs, eliminating
  repeated vision/projector/embed hydration.

## [0.5.1] - 2026-07-07

### Added

- CI gate-log artifacts, advisory benchmark guardrails, deep fuzz/property
  coverage, and the first generated release-certification bundle.
- Frame-batched SmolVLM2 vision execution and model-level GOT-OCR2 statics reuse.

### Fixed

- Corrected layout-aware parity for offline SMMLA panels after the aarch64 CI
  lane caught a false comparison.
- Rejected and reverted SAM row tiling after every interleaved pair favored the
  untiled kernel; the loss remains recorded as negative evidence.

## [0.5.0] - 2026-07-07

The multi-page, hardening, and model-throughput release.

### Added

- Reference-faithful cross-page `infer_multi` orchestration for image batches and
  PDFs, including `--multi-page`, streamed page events, 10/20-page fixtures, and
  the 640px squash preprocessing contract.
- TrOMR staff-level robot observability, musical-sanity warnings, residual-skew
  refinement, a measured int8 artifact, and experimental barline splitting behind
  `FOCR_TROMR_SPLIT`.
- Offline SMMLA panel packing and zero-shuffle consumption, plus per-model SIMD
  self-test verdicts.
- Property-based and fuzz infrastructure; its first campaign found and fixed a
  parser denial-of-service class.

### Performance

- Enabled fused QKV GEMV by default after byte-identity proof.
- Hoisted GOT-OCR2 batch hydration and cached/pre-transposed CLIP and SAM weights.
- Extended the continuous-batch spine across the dense model zoo.

### Fixed

- Preserved fittable TrOMR staff crops and enforced the model position budget.
- Repaired CI provisioning after the `frankensqlite` asupersync dependency change.

## [0.4.0] - 2026-07-07

The model-zoo release. Four new runtime engines join Baidu Unlimited-OCR — all
pure-Rust, all CPU-only, all pullable with one command — plus real scanned-book
support (page selection, spread splitting, a critical sideways-scan fix) and a
bit-identical 30% speedup of the shared SAM vision tower.

### Added

- **Four new model engines.** `got-ocr2` (structured OCR: LaTeX formulas,
  tables, charts, molecular, geometry, sheet music via `--task`/`--format`),
  `smolvlm2` (photo description / VQA via `--task describe [--question]`),
  `onechart` (chart→data with the number-head reliability check via
  `--task chart-data`), and `tromr` (polyphonic sheet-music OMR to MusicXML via
  `--task music`, staff crops or full printed pages with native staff
  detection). Each was hand-ported and certified against its pinned reference
  (token-exact / cosine~1.0 oracle gates), runs through the shared int8 kernel
  layer with runtime ISA dispatch, and decodes 1.7-3.4x faster per token than
  the Hugging Face CPU reference at matched threads (`docs/PERF_LEDGER.md`).
- **The whole zoo is now `focr pull`-able** (`bd-av64.7/.8/.9`). Published GH
  releases `models-smolvlm2-v1` (1.09 GB int8 + tokenizer), `models-onechart-v1`
  (363 MB int8 + the OPT tokenizer triple), and `models-tromr-v1` (86 MB f32 +
  the four music tokenizer tables); `models/manifest.json` gained the entries
  plus a backward-compatible `sidecars` field. Non-primary models install into
  per-model cache subdirectories (two models can now both ship a
  `tokenizer.json` without clobbering), the resolver searches those subdirs,
  and a model publishing a single quant is pulled under the default `--quant`
  with a visible note (`focr pull tromr` just works despite being f32-only).
  `focr models` gained a truthful `PULL` column driven by the embedded
  manifest. Verified end-to-end on a clean cache: byte-exact downloads,
  idempotent re-pull, and one real inference per model — with the pulled
  OneChart artifact producing byte-identical output to the certified local one.
- **`focr ocr --pages` + `--split-spreads`** (`bd-av64.11`). Page selection for
  PDF inputs ("3", "3-7", "1,5-9,218"; 1-based, deduplicated, source order —
  a 218-page book no longer means 218 forwards), and opt-in two-page-spread
  splitting whose gutter detector accepts both a blank inter-page gap and a
  bound book's dark binding shadow; halves become logical pages
  (`{"page": N, "half": "left"|"right"}` in JSON). On the motivating scanned
  book, one spread went from a 10-minute forward-budget timeout to a 46-second
  correct two-half extraction.
- **`focr ocr --extract-figures`** (`bd-23s8`). Saves the figure/image regions the
  model grounds but does not transcribe to text (the `![](images/…)` placeholders)
  as real image files in a subfolder — default `<output-stem>_figures/`, or set
  `--figures-dir DIR` — and rewrites the Markdown to reference them
  (`![figure N](<output-stem>_figures/page1_figure_1.jpg)`); the JSON gains a `figures`
  array of `{label, page, bbox, path}`. Each figure's format is chosen by content:
  JPG q85 for photographic regions, lossless PNG for line-art / charts /
  screenshots. PDFs name figures per page. The crop comes from a fresh EXIF-aligned
  decode of the source so it lands exactly on the grounded box. New library entry
  points `OcrEngine::recognize_with_figures` / `recognize_dynamic_with_figures`
  (and `_model` variants) return the document plus the cropped `ExtractedFigure`s.

### Performance

- **SAM vision tower: bit-identical 36% speedup** (`bd-av64.10`). Five exact
  transformations (parallel attention windows, parallel heads, hoisted rel-pos
  tables, a division-free bias add, memcpy QKV splits) took the shared SAM
  tower from 5.55s to 3.4s per 1024px view on an M4 — GOT-OCR2 full forward
  6.7s → 4.7s, a real unlimited-ocr book page 19.3s → 13.5s — with the CLI
  output proven byte-identical and every armed oracle cert green. Stage-level
  timing instrumentation now ships behind `FOCR_TIMING` for the whole tower.
- **Continuous-batch spine for the dense decoders** (`bd-3jo6.1.7.5`).
  `focr ocr-batch` can prefill and decode multiple pages together on the
  GOT-class dense engine, byte-identical per page to the sequential path.

### Fixed

- **Scanned books were OCR'd sideways** (`bd-av64.11`, critical). Many book
  scans store each page's raster in portrait orientation and rotate it into
  place with the page content stream's transformation matrix instead of a
  `/Rotate` entry; the native PDF fast path honored only `/Rotate`, so these
  documents reached the model rotated 90° and decoded hallucinated text until
  the forward budget expired. The renderer now classifies the CTM at the first
  image draw (axis-aligned rotations only; the direction was verified
  empirically against a reference render) and composes it with `/Rotate`.
- **TrOMR MusicXML emitter crashes and illegal output** (`bd-av64.1/.3`).
  Pitched thirty-second/sixty-fourth notes crashed the duration parser
  (multi-underscore names mis-split); `rest-256th`/`rest-512th` were missing
  from the duration table entirely; and mixed chord groups emitted
  importer-rejecting `<chord/><rest/>`. Every emitted document is now
  validated at emit time (structural lint — a violation is an engine bug and
  fails loudly rather than shipping broken XML).
- **One bad staff no longer aborts a TrOMR page** (`bd-av64.2`, partial). The
  full-page music path recognizes per staff and reports skipped staves (index,
  bbox, reason) on stderr while the page succeeds with the staves that worked;
  the page errors only when every staff fails, naming each reason.

### Direction (not yet shipped)

- **int4 expert quantization.** Group-quantized int4 expert weights at a
  Q4_K_M-class footprint, gated on a measured character-error-rate budget. A packed
  int4 s4s8 micro-kernel and exploratory `FOCR_EXPERTS_INT4` / `FOCR_LMHEAD_INT4`
  experiments already exist behind kill switches, but int4 is not validated and
  `focr convert` accepts only int8 as of `0.3.0`.
- **ARM64 Windows** (`bd-3u97`). `x86_64` Windows ships today; the aarch64-windows
  target is not yet published.

## [0.3.0] - 2026-06-30

The first-run-experience release. A clean-machine install report exposed three
papercuts on the path from "curl the installer" to "OCR a page", and all three are
now closed: the installer no longer aborts under `gum`, a freshly-pulled model is
found with no flags, and `focr ocr` can write its result straight to a file —
including structured JSON with bounding boxes. The native PDF path picked up two
robustness fixes on top: a decompression-bomb bound and a machine-visible per-page
skip event. Still pure, memory-safe Rust — no Python, no CUDA, no FFI at inference.

### Added

- **`focr ocr -o/--output FILE`** (`bd-sreb`). Writes the OCR result to a file
  instead of stdout; the format follows the extension — `.json` emits structured
  JSON, any other extension (e.g. `.md`) emits markdown, and `--json` forces JSON.
  The structured JSON carries the rendered `markdown` plus a `layout` array of
  `{label, boxes}` spans, each box `[x1, y1, x2, y2]` in source-image pixels (a PDF
  nests these under a per-page `pages` array). The same shape is what `--json`
  prints to stdout. New engine entry points `OcrEngine::recognize_with_layout` /
  `recognize_dynamic_with_layout` (and `_model` variants) return the markdown and
  the layout parsed from the **same** decode, so the two can never disagree
  ([e3c3e68](https://github.com/Dicklesworthstone/franken_ocr/commit/e3c3e68)).
- **Robot per-page skip event for PDFs** (`bd-fck1`). The resilient PDF document
  loop used to drop an undecodable page silently from the machine stream. It now
  emits a structured `page` NDJSON event (`status=skipped`, 1-based page number, a
  machine-classifiable `error_kind`) in robot mode, so a consumer can tell the
  document is missing pages; human mode keeps the stderr warning. `page` is an
  already-advertised event kind, so the robot schema stays v1
  ([ba71ff4](https://github.com/Dicklesworthstone/franken_ocr/commit/ba71ff4)).

### Fixed

- **Fresh-install OCR happy path** (`bd-3u6x`, critical). `focr pull` installs the
  model as `unlimited-ocr.int8.focrq`, but the default `focr ocr` lookup previously
  searched only the bare `unlimited-ocr.focrq` basename — so a freshly-pulled model
  was invisible without a manual `--model`, and the clean-machine happy path was
  broken. The resolver now also probes the quant-suffixed names `focr pull`
  installs (`.int8.focrq`, `.int4.focrq`); a pulled model resolves with no flag. An
  exact-basename match still wins over a quant variant
  ([e3c3e68](https://github.com/Dicklesworthstone/franken_ocr/commit/e3c3e68)).
- **Installer aborted instantly under `gum`** (`bd-1km0`). The first status line
  rendered `gum style … "-> …"`, so `gum` parsed the leading `->` as an unknown
  flag, printed its usage, and under `set -euo pipefail` aborted the whole install.
  It only triggered with `gum` installed AND an interactive TTY, so no
  non-interactive CI run ever exercised it. The whole `set -e`/arg-parse class is
  fixed: every `gum style` text arg gets a `--` flag terminator; `check_disk_space`
  guards a `df` that exits non-zero when the default `~/.local/bin` parent does not
  exist yet on a fresh account; the checksum pipelines and a failed `install`
  (ETXTBSY on reinstall-while-running) are guarded; the lock path is per-user and
  `$TMPDIR`-aware; `install.ps1` null-guards the top-level `LOCALAPPDATA` /
  `USERPROFILE` `Join-Path` so non-Windows `pwsh` reaches the friendly message, not
  a stack trace; and a `FOCR_INSTALL_BASE_URL` override lands for mirrors / airgap /
  tests. A new true end-to-end installer test (`tests/installer_e2e.sh`, wired into
  `scripts/check.sh` + CI with `gum` installed) drives the **real** installer
  through the `gum`/pty path against a fake `file://` release into a fresh-account
  dir — so this class of bug can never ship silently again
  ([7f25594](https://github.com/Dicklesworthstone/franken_ocr/commit/7f25594),
  [89c5b21](https://github.com/Dicklesworthstone/franken_ocr/commit/89c5b21)).

### Security

- **PDF decompression-bomb bound** (`bd-2zpu`, `bd-2yqe`). `lopdf`'s
  `Stream::decompressed_content` materializes the full inflated output before any
  length check, so a tiny highly-compressed sole-`FlateDecode` image stream (a "zip
  bomb") could inflate to gigabytes and OOM the process. `decompressed_stream` now
  inflates a sole `FlateDecode` (no PNG/TIFF predictor) itself via the pure-Rust
  `flate2` `ZlibDecoder` + `Read::take(cap + 1)` under an `expected_sample_cap`
  bound (4× the already-`MAX_PIXELS`-bounded declared sample bytes); a clean inflate
  that overruns the cap is the bomb signal and errors, while a non-zlib raw stream
  falls back to lopdf's framing-tolerant decoder. A fresh-eyes follow-up
  (`bd-2yqe`) clamped a hostile declared bit-depth that could otherwise saturate the
  cap to `u64::MAX` and reopen the hole. `flate2` is a direct dependency now
  (already in the lock graph via `lopdf`/`png`/`tiff`; pure-Rust `miniz_oxide`
  backend, no FFI)
  ([ba71ff4](https://github.com/Dicklesworthstone/franken_ocr/commit/ba71ff4),
  [89c5b21](https://github.com/Dicklesworthstone/franken_ocr/commit/89c5b21)).

## [0.2.0] - 2026-06-29

The document-input release. `focr` now reads **PDFs** natively, the agent-facing robot
stream finally carries the recognized text, and **native Windows (x86_64)** is proven
end to end — all in pure, memory-safe Rust, still with no Python, no CUDA, and no FFI at
inference. A two-pass fresh-eyes security and correctness review hardened the new PDF
codec path before it shipped.

### Added

**Native PDF page OCR — `focr ocr file.pdf`** (epic `bd-0a7`). Scanned / image-XObject
PDF pages are rasterized **in-process, in pure memory-safe Rust with no FFI**, then fed
through the identical preprocess → vision → decoder → postprocess pipeline a PNG takes —
no out-of-band `pdftoppm`. `lopdf` (with `default-features` off; 8 net-new pure-Rust
crates) is the container parser, and the project owns the image-codec dispatch:
`DCTDecode` (JPEG via `zune-jpeg`), `CCITTFaxDecode` Group 4 (the pure-Rust `fax` crate),
and `FlateDecode` / `LZWDecode` / `ASCII85Decode` raw samples in RGB / gray / CMYK /
1-bpc bilevel, with `/Rotate` applied and inheritable page attributes resolved. Pages
render lazily one at a time, so a 600-page book never materializes 600 rasters at once.
`JPXDecode` (JPEG 2000), `JBIG2Decode`, and born-digital vector / text pages — none of
which has a pure-Rust decoder — surface a precise, actionable error instead of a wrong
guess. The document loop is per-page resilient: an undecodable page is logged and skipped
so one bad page never discards the rest of the document, while whole-run conditions
(model-not-found, cooperative cancel, model format mismatch) abort immediately
([397f281](https://github.com/Dicklesworthstone/franken_ocr/commit/397f281)). In-memory
`OcrEngine::recognize_dynamic` / `recognize_dynamic_with_model` entry points back this
path and are reusable by library embedders.

**Native Windows (x86_64)** (epic `bd-3u97`). The `x86_64-pc-windows-msvc` target
compiles with zero errors and `focr.exe` runs full OCR end to end on Windows 10:
`robot backends` selects AVX2 via runtime ISA detection, `robot selftest` passes 24/24
(int8 GEMM bit-identical to the scalar oracle, including the K=6848 i32-accumulation
overflow case), and `focr ocr page.png` on a real scanned page produces the same markdown
as a Mac or Linux host. The model cache resolves to `%LOCALAPPDATA%\franken_ocr\models`
(falling back to `%USERPROFILE%\.cache\franken_ocr\models`), and an `install.ps1`
one-liner downloads and SHA256-verifies the Windows binary, then offers to run
`focr pull`. `focr pull` works on Windows too: the full 3.9 GB multi-part download,
reassembly, and SHA-256 verify complete over the native async HTTP/TLS stack — the
earlier send-path bug that surfaced as `WSAENOTCONN` / os error 10057 (`bd-15ow`) is
fixed in the asupersync runtime. ARM64 Windows is not yet published
([d8e40bd](https://github.com/Dicklesworthstone/franken_ocr/commit/d8e40bd),
[44d4949](https://github.com/Dicklesworthstone/franken_ocr/commit/44d4949)).

### Changed

- **Robot `run_complete` carries the recognized markdown** (`bd-3o5p`). `focr ocr --robot`
  and `focr robot run` previously emitted a payload-less `run_complete`, so a machine
  consumer received no OCR text at all; the terminal success event now carries the
  recognized `markdown`. `run_complete` was already an advertised event kind, so this
  finalizes its payload without a schema-version bump (`ROBOT_SCHEMA_VERSION` stays `1`)
  ([1351013](https://github.com/Dicklesworthstone/franken_ocr/commit/1351013)).
- Input is now **document images and PDFs**, not image-only; `AGENTS.md` and
  `focr ocr --help` document PDF as a supported input
  ([49b19c2](https://github.com/Dicklesworthstone/franken_ocr/commit/49b19c2)).

### Fixed and hardened (PDF codec review)

A two-pass fresh-eyes review of the new PDF path, before release:

- **Gigapixel-allocation DoS / overflow.** A crafted PDF declaring gigapixel image
  dimensions could overflow the CMYK `width*height` product or drive a raster `Vec`
  reserve into hundreds of TB. A 1-Gpx declared-dimension guard (computed in `u64`, so
  the check itself cannot overflow) now fires before any per-pixel allocation
  ([770a5e5](https://github.com/Dicklesworthstone/franken_ocr/commit/770a5e5)).
- **CCITT no longer pre-reserves from the attacker-controlled `/Height`** — the output
  grows as the Group 4 decoder emits lines.
- **Multi-filter codec chains** ending in `DCTDecode` / `CCITTFaxDecode` are rejected
  with an accurate message instead of feeding still-encoded bytes to the image codec.
- **Per-page PDF resilience with whole-run aborts** — cooperative cancel and model
  format-mismatch propagate instead of being swallowed per page, and a Ctrl+C mid-document
  aborts rather than logging a skip per remaining page
  ([49b19c2](https://github.com/Dicklesworthstone/franken_ocr/commit/49b19c2)).

### Performance

- The ~9.9 MB BPE tokenizer is cached on the model (`OnceLock`), so a multi-page PDF
  parses `tokenizer.json` once instead of twice per page; a load failure is not cached
  ([770a5e5](https://github.com/Dicklesworthstone/franken_ocr/commit/770a5e5)).

## [0.1.0] - 2026-06-29

First tagged release. `franken_ocr` is a pure-Rust, memory-safe, CPU-only runner for
the Baidu Unlimited-OCR document-parsing VLM: no Python, no CUDA, no FFI at inference,
no GPU. The library plus the `focr` CLI parse a document image into structured
markdown (or JSON) end to end. On a real page the int8 path matched the Baidu
reference to a measured character-error-rate of 0.0094, agreeing with the reference
oracle to within one token and beating it on one token; that is a measured result on
the 6.67 GB model, not a target. Earlier README and changelog copy that called this a
"pre-Phase-0 scaffold that does not run yet" is superseded by this release.

### Added

**Forward path: fp32 reference parity, then int8.** A framework-free forward built
from a thin substrate facade and nine engine modules. The vision tower
(SAM-ViT-B, 16x conv token compressor, CLIP-L/14) and the 2048 to 1280 projector
were proven against the Baidu reference at cosine 0.9996
([4a56122](https://github.com/Dicklesworthstone/franken_ocr/commit/4a56122)); the
DeepSeek-V2 MoE decoder (12 layers, hidden 1280, 10 heads, head_dim 128; layer 0
dense, layers 1 to 11 routing top-6 of 64 experts plus 2 shared experts) and the
`lm_head` were proven argmax-exact
([c864604](https://github.com/Dicklesworthstone/franken_ocr/commit/c864604)), then
the production `focr ocr` path was wired and proven argmax-exact against the reference
end to end
([ad798b4](https://github.com/Dicklesworthstone/franken_ocr/commit/ad798b4)).

**int8 decode engine.** A per-channel S8S8 decode engine on SDOT/VNNI delivers roughly
6.5x prefill and 2.5x decode with zero accuracy loss on easy pages
([d067900](https://github.com/Dicklesworthstone/franken_ocr/commit/d067900)), on top
of a bespoke parallel SIMD GEMV with a dequant-once weight cache
([a2e48ea](https://github.com/Dicklesworthstone/franken_ocr/commit/a2e48ea)),
per-expert parallelism
([c33be34](https://github.com/Dicklesworthstone/franken_ocr/commit/c33be34)), and a
fused q/k/v decode GEMV
([41d9a94](https://github.com/Dicklesworthstone/franken_ocr/commit/41d9a94)). The int8
path is byte-identical to f32 on easy pages; the vision tower stays high precision
because quantizing it wrecks OCR.

**R-SWA decode and KV cache.** Reference Sliding Window Attention is wired into decode:
generated-token KV is bounded to a window of 128 via a ring-buffer cache, while the
reference block (visual plus prompt tokens) is kept as a frozen, never-evicted global
KV. The O(n) ring-cache decode was proven bit-identical to the stateless reference
([c9e751a](https://github.com/Dicklesworthstone/franken_ocr/commit/c9e751a)), with a
batched `BatchedRingCache` for multi-stream decode
([a59dfdc](https://github.com/Dicklesworthstone/franken_ocr/commit/a59dfdc)).

**`focr convert`.** Offline weight transformation from bf16 safetensors into a custom
int8 `.focrq` artifact, with write-invariant validation and a single-source license
notice
([1ff638e](https://github.com/Dicklesworthstone/franken_ocr/commit/1ff638e),
[c86680e](https://github.com/Dicklesworthstone/franken_ocr/commit/c86680e)). Proven
byte-identical to the load-time int8 path on the real model (6,672,547,120 bytes of
bf16 down to 3,914,093,440 bytes of int8, about 3.9 GB), with the source SHA256
stamped into the artifact header.

**`focr pull`.** Auto-downloads the int8 weights (about 3.9 GB) over asupersync's
native HTTP stack (rustls plus webpki-roots, not reqwest or ureq), reassembles the
GitHub split parts, verifies every byte by SHA256 against a committed manifest, and
caches to `~/.cache/franken_ocr/models` so subsequent runs are fully offline
([4601ea3](https://github.com/Dicklesworthstone/franken_ocr/commit/4601ea3),
[cadfcdf](https://github.com/Dicklesworthstone/franken_ocr/commit/cadfcdf)).
`tokenizer.json` is fetched as a sidecar beside the weights. Production-verified
against this repo's `models-v1` GitHub release and a Hugging Face mirror. A failed
download leaves no `.partial` behind
([47c339c](https://github.com/Dicklesworthstone/franken_ocr/commit/47c339c)). On an
interactive TTY, `focr ocr` with no local model offers to download; robot mode and
non-TTY never auto-download and instead emit a model-not-found result with a
`focr pull` hint.

**Runtime ISA dispatch.** One binary per architecture detects CPU features at load and
selects the best int8 kernel tier: ARM SDOT and SMMLA (i8mm), x86 AVX2, AVX-VNNI, and
AVX-512-VNNI. SDOT is preferred over SMMLA on Apple Silicon after an A/B measurement,
and `FOCR_FORCE_ARCH` can pin a tier
([c387841](https://github.com/Dicklesworthstone/franken_ocr/commit/c387841)). On a
Threadripper 5995WX (a Zen 3 part with an AVX2 ceiling) dispatch correctly selects
AVX2.

**`focr robot selftest`.** Re-runs the dispatched int8 GEMM against a bit-identical
scalar oracle across a shape battery, including the worst-case K=6848 i32-accumulation
overflow, and emits a single JSON verdict (exit 1 on any divergence)
([59efd78](https://github.com/Dicklesworthstone/franken_ocr/commit/59efd78)). Proven
24/24 on Apple SDOT and on a real x86 AVX2 host.

**Throughput: batched and continuous decode.** A `focr ocr-batch` command loads the
model once and reuses the amortized int8 weight cache across many images
([61bf415](https://github.com/Dicklesworthstone/franken_ocr/commit/61bf415)). The
128-core throughput epic (`bd-1azu`) landed a continuous-batch decode scheduler driven
through `ocr-batch`, batched per-layer projection / grouped-MoE / R-SWA attention over
B streams, a batched K-token verify forward, and a lossless speculative-decode loop,
each parity-gated bit-identical to sequential decode
([f56dd0b](https://github.com/Dicklesworthstone/franken_ocr/commit/f56dd0b),
[f507ea7](https://github.com/Dicklesworthstone/franken_ocr/commit/f507ea7)).

**CLI surface.** The full command set: `ocr`, `ocr-batch`, `convert`, `pull`,
`robot run`, `robot schema`, `robot health`, `robot backends`, `robot selftest`, plus
the Phase-0/Phase-5 scaffolds `runs`, `sync export-jsonl`, `sync import-jsonl`, and
`doctor`
([5b26674](https://github.com/Dicklesworthstone/franken_ocr/commit/5b26674)). `ocr`
routes through the native model resolver with crop fusion and an n-gram fallback
([3614ba5](https://github.com/Dicklesworthstone/franken_ocr/commit/3614ba5)).
Inference tuning flags (`--base-size`, `--image-size`, `--crop-mode` with a default of
`gundam` dynamic-resolution tiling, `--max-length`, `--temperature`,
`--no-repeat-ngram`, `--ngram-window`) are shared by `ocr` and `robot run`. Recognized
environment variables: `FOCR_MODEL_PATH`, `FOCR_MANIFEST_URL`, `FOCR_NO_REPEAT_NGRAM`,
`FOCR_FORCE_ARCH`, `FOCR_STAGE_BUDGET_FORWARD_MS`, and `HOME` (for cache resolution).

**Robot mode.** A versioned NDJSON event stream (`run_start`, stage, page,
`run_complete`, `run_error`); `focr robot schema` self-describes the contract, and
the exit-code contract is wired into `run_error` events
([91015aa](https://github.com/Dicklesworthstone/franken_ocr/commit/91015aa)). Stable,
documented process exit codes: 0 success, 1 generic / not-yet-implemented, 2 usage,
3 model-not-found, 4 image-decode failure, 5 budget or timeout exceeded,
6 cooperative cancel, 7 format or version mismatch.

**Cross-platform binary release.** Four prebuilt single-file binaries, each a raw
executable (not a tar.gz) with a `<asset>.sha256` sidecar, sizes about 4.7 to 5.9 MB:
`focr-aarch64-apple-darwin-neon-sdot-i8mm` (Apple Silicon),
`focr-x86_64-apple-darwin` (Intel Mac), `focr-x86_64-unknown-linux-gnu`, and
`focr-aarch64-unknown-linux-gnu`. Linux binaries are gnu (glibc), not musl. There is
one binary per architecture that dispatches ISA at runtime, with no per-CPU-feature
variant; the Linux x86-64 binary is selftest-verified on real AVX2
([8c7bed4](https://github.com/Dicklesworthstone/franken_ocr/commit/8c7bed4)).

**Verification harness and oracle.** A Baidu reference oracle with a per-stage
activation dump and a CER scorer
([16af5cb](https://github.com/Dicklesworthstone/franken_ocr/commit/16af5cb)), real
engine subject-seam capture against the oracle (projector L1/L2, `lm_head` L3), and a
seeded parity-ladder contract that gates correctness before speed.

**Project foundation (folded from the pre-release kickoff).** The master engineering
plan, `AGENTS.md` doctrine, and the single-crate Rust 2024 (nightly) package with two
interchangeable binaries (`focr` and `franken_ocr`) over one shared `cli_main()`
entrypoint
([9b38939](https://github.com/Dicklesworthstone/franken_ocr/commit/9b38939)). A Source
and Oracle Truth Pack pinned and hashed the exact Baidu Unlimited-OCR source commits
and resolved all 18 open questions from pinned source before any forward code was
written
([3c18187](https://github.com/Dicklesworthstone/franken_ocr/commit/3c18187),
[2c337e3](https://github.com/Dicklesworthstone/franken_ocr/commit/2c337e3)). Phase 0
added the architecture and parity docs, the real oracle harness, the dual-binary fix,
tokenizer conformance, the `.focrq` container spec, and the artifact ledgers
([bfa982b](https://github.com/Dicklesworthstone/franken_ocr/commit/bfa982b)).

### Changed

- Source relicensed to the MIT License with an OpenAI/Anthropic Rider, Copyright (c)
  2026 Jeffrey Emanuel
  ([1e881a7](https://github.com/Dicklesworthstone/franken_ocr/commit/1e881a7)). The
  Baidu Unlimited-OCR weights, and any quantized derivative this project distributes,
  remain under the MIT License, Copyright (c) 2026 Baidu; that notice travels with any
  distributed weight artifact.
- Project status moved from "pre-Phase-0 scaffold that does not run yet" to a working,
  measured engine. The `ocr`, `convert`, and `pull` paths run for real; `runs`,
  `sync`, and `doctor` remain explicit scaffolds (see Known limitations).
- Version set to 0.1.0 for the first release
  ([a862cf3](https://github.com/Dicklesworthstone/franken_ocr/commit/a862cf3)).

### Fixed

- A hardening pass cleared 11 runtime test failures across five subsystems, taking the
  library suite to a green bar
  ([266a5fe](https://github.com/Dicklesworthstone/franken_ocr/commit/266a5fe)), and a
  `clippy -D warnings` sweep brought `--all-targets` to green
  ([a6438e6](https://github.com/Dicklesworthstone/franken_ocr/commit/a6438e6)).
- Forward kernels were hardened against malformed tensors: overflow-guarded igemm and
  int4/int8 unpack shapes, shape-arithmetic checks before allocation across the SAM,
  CLIP, MoE, and decoder paths, and rejection of non-finite MoE router and preprocess
  inputs
  ([a05ddaa](https://github.com/Dicklesworthstone/franken_ocr/commit/a05ddaa),
  [77ac01d](https://github.com/Dicklesworthstone/franken_ocr/commit/77ac01d),
  [34bc30a](https://github.com/Dicklesworthstone/franken_ocr/commit/34bc30a)).
- Robot streams now emit `run_start` before any `run_error`
  ([7a81aa3](https://github.com/Dicklesworthstone/franken_ocr/commit/7a81aa3)), the
  SAM/CLIP SIMD tiers are reported correctly by `robot backends`
  ([49156af](https://github.com/Dicklesworthstone/franken_ocr/commit/49156af)), and the
  i8mm SMMLA tier string was split from plain SDOT dotprod
  ([b8bae61](https://github.com/Dicklesworthstone/franken_ocr/commit/b8bae61)).
- Preprocessing matches Pillow's pad rounding and rejects grid overflow
  ([e1a91be](https://github.com/Dicklesworthstone/franken_ocr/commit/e1a91be)).

### Known limitations and negative evidence

- **int8 on hard dense tables.** int8 decode is byte-identical to f32 on easy pages,
  but on some dense tables it can trigger repetition runs (for example `page_0590`,
  tracked as `bd-ic8`) where f32 stays clean. The int8 decode path is behind a kill
  switch.
- **Vision int8 is not viable.** Quantizing the vision tower breaks OCR accuracy
  (measured CER about 0.37), so the tower is kept high precision. This is recorded
  negative evidence, not a retry candidate.
- **int4 is not shipped.** int8 is the only validated quant in 0.1.0. An int4-via-unpack
  `lm_head` path *regressed* by roughly 5.8x: the `s4s8` kernel unpacks nibbles to an int8
  buffer in memory before the dot product, adding memory traffic, so int4 was shelved on
  perf grounds; `focr convert` accepts only int8
  ([4370c15](https://github.com/Dicklesworthstone/franken_ocr/commit/4370c15)).
- **No native Windows binary.** Under WSL the Linux path applies; native Git-Bash, MSYS,
  or Cygwin are not supported targets (epic `bd-3u97`).
- **Image input only.** PDFs are rasterized out of band.
- **Scaffold surfaces.** `runs`, `sync export-jsonl`, `sync import-jsonl`, and `doctor`
  emit structured JSON but return not-implemented (exit code 1) in this release.

### Methodology and evidence

The forward path was built code-first against a Baidu reference oracle, then proven
stage by stage: vision and projector at cosine 0.9996, decoder and `lm_head`
argmax-exact, and the full `focr ocr` pipeline argmax-exact, with a final
character-error-rate of 0.0094 on a real page against the reference. Every perf and
quant lever carries a parity gate and an honest ledger entry, including the negative
results above. The `.focrq` byte-parity, the SHA256 manifest verification in
`focr pull`, and the 24/24 `robot selftest` (including the K=6848 overflow case) were
all verified on real hardware on Apple Silicon and on a real x86 AVX2 host.

[Unreleased]: https://github.com/Dicklesworthstone/franken_ocr/compare/v0.7.2...HEAD
[0.7.2]: https://github.com/Dicklesworthstone/franken_ocr/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/Dicklesworthstone/franken_ocr/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/Dicklesworthstone/franken_ocr/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/Dicklesworthstone/franken_ocr/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/Dicklesworthstone/franken_ocr/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/Dicklesworthstone/franken_ocr/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/Dicklesworthstone/franken_ocr/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/Dicklesworthstone/franken_ocr/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Dicklesworthstone/franken_ocr/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Dicklesworthstone/franken_ocr/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Dicklesworthstone/franken_ocr/releases/tag/v0.1.0
