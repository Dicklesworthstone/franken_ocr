// Exercise the playground's document flow with controlled worker replies, without model weights.
import { readFile } from "node:fs/promises";
import test from "node:test";
import { createHash } from "node:crypto";

async function verifyPdfWorkflow(source) {
  // The real app's picker, Run, Cancel and download handlers drive each case.
  // The worker returns page-number bytes so recognition can only see a rendered page.
  async function playground({ pageStore, pages, model = "unlimited-ocr", render, recognize, workerFailure, embeddedText, modelLoaded = true, sharedCancel = false, isolated = true }) {
    const elements = new Map();
    const downloads = [];
    const reads = [];
    const requests = [];
    const urls = new Map();
    let seq = 0;
    class Element {
      constructor() {
        this.listeners = {};
        this.style = {};
        this.value = "";
        this.classList = { add() {}, remove() {} };
      }
      addEventListener(name, fn) { this.listeners[name] = fn; }
      setAttribute(name, value) { this[name] = value; }
      removeAttribute(name) { delete this[name]; }
      append() {}
      appendChild() {}
      click() { return this.listeners.click?.({ target: this }); }
    }
    const el = (id) => {
      if (!elements.has(id)) elements.set(id, new Element());
      return elements.get(id);
    };
    const document = {
      addEventListener() {},
      getElementById: el,
      createElement(tag) {
        const node = new Element();
        if (tag === "a") {
          node.click = () => downloads.push({ name: node.download, blob: urls.get(node.href) });
        }
        return node;
      },
    };
    class TestBlob {
      constructor(parts, { type }) { this.parts = parts; this.type = type; }
      async arrayBuffer() { return this.parts[0].buffer; }
    }
    let sourceDigest;
    const timers = new Map();
    class Worker {
      postMessage({ id, type, page, bytes, cancelBuffer }) {
        requests.push(type);
        Promise.resolve().then(() => {
          try {
            const pageNumber = type === "recognize" ? new Uint8Array(bytes)[0] : page;
            const failure = workerFailure?.(type, pageNumber);
            if (failure === "crash") return this.onerror({ message: "worker crashed" });
            if (failure === "timeout") return [...timers.values()].at(-1)();
            let payload = {};
            if (type === "init") payload = { info: {}, sharedCancel };
            if (type === "load") payload.model_id = model;
            if (type === "pdf-open") {
              sourceDigest = createHash("sha256").update(new Uint8Array(bytes)).digest("hex");
              payload.info = { pages, embeddedText: Boolean(embeddedText) };
              if (embeddedText) payload.info.sha256 = sourceDigest;
            }
            if (type === "pdf-identity") payload.sha256 = sourceDigest;
            if (type === "pdf-embedded-text") {
              if (!embeddedText) throw new Error("unavailable");
              payload.text = embeddedText(page);
              if (payload.text === "crash") return this.onerror({ message: "worker crashed" });
              if (payload.text === "timeout") return [...timers.values()].at(-1)();
            }
            if (type === "pdf-render-page") {
              render?.(page);
              payload.png = Uint8Array.of(page);
            }
            if (type === "recognize") {
              const n = new Uint8Array(bytes)[0];
              reads.push(n);
              const output = recognize ? recognize(n, el, cancelBuffer) : `transcript ${n}`;
              payload = { result: { model_id: model, output }, ms: 1 };
            }
            this.onmessage({ data: { id, type: `${type}:ok`, ...payload } });
          } catch (err) {
            this.onmessage({ data: { id, type: `${type}:err`, error: err.message } });
          }
        });
      }
    }
    const dependencies = {
      document, window: { crossOriginIsolated: isolated },
      SharedArrayBuffer: isolated ? SharedArrayBuffer : undefined, Atomics,
      localStorage: { getItem() {} }, Worker, Blob: TestBlob,
      indexedDB: pageStore ? {} : undefined, testPageStore: pageStore,
      URL: {
        createObjectURL(blob) {
          const id = `blob:${++seq}`;
          urls.set(id, blob);
          return id;
        },
        revokeObjectURL(id) { urls.delete(id); },
      },
      performance: { now: () => ++seq },
      MODELS: { [model]: { label: model, weights: { sha256: "a".repeat(64) } } }, totalBytes: () => 0,
      setTimeout(fn) { const id = ++seq; timers.set(id, fn); return id; },
      clearTimeout(id) { timers.delete(id); },
    };
    const code = source.replace('import("./page-storage.js?v=@SITEV@")', "Promise.resolve(testPageStore)").replace(/^import .*model-manifest.*$/m, "").replace(/\bboot\(\);\s*$/, "return boot();");
    el("model-select").value = model;
    await new Function(...Object.keys(dependencies), code)(...Object.values(dependencies));
    if (modelLoaded) await el("consent-yes").click();
    const select = async (name, arrayBuffer = async () => new ArrayBuffer(1)) => {
      const picker = el("file-input");
      picker.files = [{ name, type: name.endsWith(".pdf") ? "application/pdf" : "image/png", arrayBuffer }];
      await picker.listeners.change({ target: picker });
    };
    const save = () => {
      el("download-xml").click();
      return downloads.at(-1);
    };
    return { select, el, reads, requests, downloads, save, run: () => el("run").click() };
  }
  function check(ok, reason) {
    if (!ok) throw new Error(reason);
  }
  // A born-digital page can be read even when another page cannot render
  // and the visitor never agreed to download a model.
  const digital = await playground({
    pages: 6, modelLoaded: false, render() { throw new Error("unsupported paint"); },
    embeddedText(page) {
      if (page === 3) throw new Error("unsupported text stream");
      return page === 2 ? "" : `digital ${page}`;
    },
  });
  await digital.select("mixed.pdf");
  check(!digital.el("extract-pdf-text").hidden && digital.el("run").disabled, "text extraction requires a model");
  digital.el("pdf-range").value = "2-4";
  await digital.el("extract-pdf-text").click();
  await digital.el("save-pdf-text").click();
  const downloaded = digital.downloads.at(-1);
  const content = downloaded.blob.parts[0];
  check(downloaded.name === "mixed-text.txt" && content.includes("Page 2") && content.includes("No embedded text") &&
    content.includes("unsupported text stream") && content.includes("digital 4") && !content.includes("digital 5"),
    "selected page order, errors or extracted text lost in download");
  check(!digital.requests.some(type => ["recognize", "load"].includes(type)), "text extraction loaded a model");
  await digital.select("next.png");
  check(digital.el("pdf-text-result").hidden && digital.el("extract-pdf-text").hidden, "stale text on a different input");

  for (const failure of ["crash", "timeout"]) {
    const stopped = await playground({ pages: 8, embeddedText(page) {
      if (page === 2) throw new Error("bad page");
      return page === 3 ? failure : "saved first page";
    } });
    await stopped.select("book.pdf");
    await stopped.run();
    const previous = stopped.save().blob.parts[0];
    await stopped.el("extract-pdf-text").click();
    const status = stopped.el("status").textContent;
    check(stopped.requests.filter(type => type === "pdf-embedded-text").length === 3 &&
      status.includes("Page 3") && status.includes(failure === "timeout" ? "60s" : "worker crashed"),
      "lost worker caused repeated timeouts or suppressed the failure");
    await stopped.el("save-pdf-text").click();
    check(stopped.downloads.at(-1).blob.parts[0].includes("saved first page"), "a worker failure lost completed text");
    check(stopped.save().blob.parts[0] === previous, "embedded text extraction replaced OCR results");
  }

  // Losing the worker while rendering or recognizing a page stops the document.
  for (const operation of ["pdf-render-page", "recognize"]) {
    for (const fault of ["crash", "timeout"]) {
      const job = await playground({ pages: 8, workerFailure(type, page) {
        if (type === operation && page === 2) return fault;
      } });
      await job.select("interrupted.pdf");
      await job.run();
      const status = job.el("status").textContent;
      const reason = fault === "crash" ? "worker crashed" : (operation === "recognize" ? "1800s" : "60s");
      check(status.includes("Page 2 failed after 1 of 8") && status.includes(reason), "wrong worker failure: " + status);
      check(job.reads.join(",") === "1" && job.save().blob.parts[0].includes("transcript 1"),
        "lost a finished page or kept recognizing after worker loss");
    }
  }

  // Simulate losing the whole tab after page 1 was saved. Only the page store is shared.
  const records = new Map();
  const key = (scope, page) => JSON.stringify([scope.pdf, scope.model, scope.weights, scope.variant, scope.guard, scope.question, page]);
  const pageStore = {
    async savePage(scope, { page, output, ms }) { records.set(key(scope, page), { page, output, ms }); },
    async readPages(scope, pages) { return pages.map(n => records.get(key(scope, n))).filter(Boolean); },
    async forgetPages(pdf) { for (const k of records.keys()) if (JSON.parse(k)[0] === pdf) records.delete(k); },
  };
  const lost = await playground({ pageStore, pages: 3, recognize(page, el) {
    if (page === 2) { el("cancel").click(); throw new Error("cancelled"); }
    return "retained " + page;
  } });
  await lost.select("original.pdf");
  lost.el("keep-local").checked = true;
  await lost.run();
  check(records.size === 1, "finished page was not saved independently of the run");
  const afterCrash = await playground({ pageStore, pages: 3 });
  await afterCrash.select("renamed.pdf");
  await afterCrash.el("recover-local").click();
  check(afterCrash.el("page-storage-note").textContent.includes("Restored 1 of 3"), "could not recover a finished page after closing the tab");
  await afterCrash.el("continue-pdf").click();
  check(String(afterCrash.reads) === "2,3" && afterCrash.save().blob.parts[0].includes("retained 1"), "local recovery reran or lost a completed page");
  await afterCrash.select("original.pdf", async () => Uint8Array.of(99).buffer);
  await afterCrash.el("recover-local").click();
  check(afterCrash.el("page-storage-note").textContent.includes("No saved pages"), "restored same-name PDF with different bytes");
  await afterCrash.el("forget-local").click();
  check(records.size === 1, "forget deleted another PDF's pages");
  await afterCrash.select("original.pdf");
  await afterCrash.el("forget-local").click();
  check(!records.size, "forget left saved pages behind");
  const full = await playground({ pages: 2, pageStore: { async savePage() { throw new Error("quota exceeded"); } } });
  await full.select("quota.pdf"); full.el("keep-local").checked = true; await full.run();
  check(full.el("page-storage-note").textContent.includes("quota exceeded") && full.save().blob.parts[0].includes("transcript 2"),
    "local quota failure stopped recognition");

  const mixed = await playground({
    pages: 3,
    render(page) { if (page === 1) throw new Error("unsupported JPXDecode"); },
  });
  await mixed.select("mixed.pdf");
  check(!mixed.el("run").disabled, "an unreadable cover disabled the entire PDF");
  check(mixed.el("status").textContent.includes("unsupported JPXDecode"), "cover preview lost its diagnostic");
  await mixed.run();
  const md = mixed.save();
  const output = md.blob.parts[0];
  check(md.name === "mixed.md" && md.blob.type === "text/markdown", "document download lost its source filename");
  check(output === "<!-- page 1 skipped: unsupported JPXDecode -->\n\n<!-- page 2 -->\n\ntranscript 2\n\n<!-- page 3 -->\n\ntranscript 3", "mixed PDF lost page identity or changed reading order");
  check(String(mixed.reads) === "2,3", "recognizer received an unreadable page");
  mixed.el("download-html").click();
  const html = mixed.downloads.at(-1);
  check(html.name === "mixed.html" && html.blob.parts[0].includes("transcript 2"), "HTML download lost document content");
  mixed.el("pdf-range").value = "1";
  await mixed.run();
  const count = mixed.downloads.length;
  mixed.save();
  check(mixed.el("result-wrap").hidden && mixed.downloads.length === count, "all-skipped run exported an old result");

  const broken = await playground({
    pages: 4,
    recognize(page) { if (page === 3) throw new Error("model artifact not found"); return `text ${page}`; },
  });
  await broken.select("book.pdf");
  await broken.run();
  const partial = broken.save();
  check(String(broken.reads) === "1,2,3", "worker continued after document failure");
  check(broken.el("status").className === "status err" && /Page 3.*model artifact not found/.test(broken.el("status").textContent), "fatal page diagnostic was hidden");
  check(partial.name === "book.md" && partial.blob.parts[0] === "<!-- page 1 -->\n\ntext 1\n\n<!-- page 2 -->\n\ntext 2\n\n<!-- page 3 failed: model artifact not found -->", "fatal error discarded or mislabeled completed pages");
  await broken.select("next.pdf");
  broken.save();
  check(broken.el("result-wrap").hidden && broken.downloads.length === 1, "new PDF retained the prior document's download");

  let release;
  const pending = broken.select("earlier.pdf", () => new Promise((resolve) => { release = resolve; }));
  await broken.select("latest.pdf");
  release(new ArrayBuffer(1));
  await pending;
  await broken.run();
  check(broken.save().name === "latest.md", "a delayed file read replaced the latest selection");

  const cancel = await playground({
    pages: 3,
    recognize(page, el) {
      if (page === 2) { el("cancel").click(); throw new Error("cancelled"); }
      return "first";
    },
  });
  await cancel.select("stop.pdf");
  await cancel.run();
  check(String(cancel.reads) === "1,2" && /Cancelled after 1 of 3/.test(cancel.el("status").textContent), "cancellation changed page accounting");
  check(cancel.save().blob.parts[0] === "<!-- page 1 -->\n\nfirst", "cancellation lost the completed page");

  // Retry only unfinished pages, even across a tab restart. Checkpoints
  // belong to the PDF bytes and model, and survive a change of filename.
  await cancel.el("save-progress").click();
  const file = cancel.downloads.at(-1);
  check(file.name === "stop.focr-progress.json", "missing downloadable checkpoint");
  const progress = JSON.parse(file.blob.parts[0]);
  check(progress.selected.join() === "1,2,3" && progress.completed.length === 1, "wrong checkpoint boundary");
  const restore = async (app, contents) => {
    const picker = app.el("progress-file");
    picker.files = [{ text: async () => JSON.stringify(contents) }];
    await picker.listeners.change({ target: picker });
  };
  const reopened = await playground({ pages: 3 });
  await reopened.select("renamed.pdf");
  await restore(reopened, progress);
  check(!reopened.el("continue-pdf").hidden && /Restored 1 of 3/.test(reopened.el("status").textContent),
    "a new tab could not resume saved work");
  const before = reopened.save().blob.parts[0];
  for (const bad of [
    { ...progress, completed: [...progress.completed, ...progress.completed] },
    { ...progress, model: "another-model" },
    { ...progress, selected: [3, 1] },
    { ...progress, weights: "wrong digest" },
  ]) {
    await restore(reopened, bad);
    check(/Could not restore/.test(reopened.el("status").textContent) && reopened.save().blob.parts[0] === before,
      "invalid checkpoint damaged prior results");
  }
  reopened.el("pdf-range").value = "2-3";
  reopened.el("pdf-range").listeners.input();
  check(reopened.el("continue-pdf").hidden, "changed selection reused incompatible results");
  reopened.el("pdf-range").value = "1-3";
  reopened.el("pdf-range").listeners.input();
  await reopened.el("continue-pdf").click();
  check(String(reopened.reads) === "2,3" && reopened.el("continue-pdf").hidden, "restored completed page was read twice");
  check(reopened.save().blob.parts[0] === "<!-- page 1 -->\n\nfirst\n\n<!-- page 2 -->\n\ntranscript 2\n\n<!-- page 3 -->\n\ntranscript 3",
    "resumed export lost page order or text");
  await reopened.select("stop.pdf", async () => Uint8Array.of(42).buffer);
  await restore(reopened, progress);
  check(/different PDF/.test(reopened.el("status").textContent) && reopened.el("continue-pdf").hidden,
    "same filename allowed a checkpoint for different PDF bytes");

  let failedOnce = false;
  const retry = await playground({ pages: 3, recognize(page) {
    if (page === 2 && !failedOnce) { failedOnce = true; throw new Error("page timeout"); }
    return `read ${page}`;
  } });
  await retry.select("skips.pdf");
  await retry.run();
  await retry.el("continue-pdf").click();
  check(String(retry.reads) === "1,2,3,2" && !retry.save().blob.parts[0].includes("skipped"),
    "retry did not keep later successful pages and replace the skipped page");

  let fallbackStatus;
  let fallbackBuffer;
  const finishPage = await playground({
    pages: 3,
    recognize(page, el, cancelBuffer) {
      if (page === 2) {
        fallbackBuffer = cancelBuffer;
        el("cancel").click();
        fallbackStatus = el("status").textContent;
      }
      return `read ${page}`;
    },
  });
  await finishPage.select("fallback.pdf");
  await finishPage.run();
  check(!fallbackBuffer && /after the current page/i.test(fallbackStatus), "fallback concealed its page boundary");
  check(String(finishPage.reads) === "1,2" && /2 of 3/.test(finishPage.el("status").textContent), "fallback started another page or discarded a completed page");
  check(finishPage.save().blob.parts[0].endsWith("read 2"), "fallback lost its completed output");
  check(!finishPage.requests.includes("cancel"), "a cancel message was queued behind the page");

  for (const isolated of [true, false]) {
    const words = [];
    let immediateStatus;
    const image = await playground({
      pages: 1, sharedCancel: true, isolated,
      recognize(_page, el, buffer) {
        words.push(buffer);
        if (words.length === 1) {
          el("cancel").click();
          immediateStatus = el("status").textContent;
        }
        return "finished";
      },
    });
    await image.select("scan.png");
    await image.run();
    image.save();
    if (isolated) {
      check(Atomics.load(new Int32Array(words[0]), 0) === 1 && /checkpoint/.test(immediateStatus), "Cancel did not signal the active forward");
    } else {
      check(!words[0] && /discarded/.test(immediateStatus), "single-image fallback feedback is missing");
    }
    check(image.el("result-wrap").hidden && image.downloads.length === 0 && /Cancelled/.test(image.el("status").textContent), "late image result replaced cancellation");
    await image.run();
    check(image.save()?.name === "scan.md" && !image.requests.includes("cancel"), "warm model could not recognize the next input cleanly");
    if (isolated) {
      check(words[1] !== words[0] && Atomics.load(new Int32Array(words[1]), 0) === 0, "next run reused a stopped flag");
    }
  }

  const xml = '<?xml version="1.0"?><score-partwise/>';
  const score = await playground({ pages: 2, model: "tromr", recognize: () => xml });
  await score.select("score.pdf");
  score.el("pdf-range").value = "2";
  await score.run();
  const single = score.save();
  check(single.name === "score.musicxml" && single.blob.parts[0] === xml, "single-page export corrupted the XML");
  score.el("pdf-range").value = "";
  await score.run();
  const multi = score.save();
  check(multi.name === "score-pages.txt" && multi.blob.type === "text/plain" && multi.blob.parts[0] === `===== page 1 =====\n\n${xml}\n\n===== page 2 =====\n\n${xml}`, "multi-score export mislabeled or lost XML documents");
  check(score.el("download-xml").textContent === "Download .txt", "download label disagrees with music bundle");
}

test("PDF recognition and downloads preserve completed pages and input identity", async () => {
  const source = await readFile(new URL("../app.js", import.meta.url), "utf8");
  await verifyPdfWorkflow(source);
});
