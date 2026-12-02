// Exercise the playground's document flow with controlled worker replies, without model weights.
import { readFile } from "node:fs/promises";
import test from "node:test";

async function verifyPdfWorkflow(source) {
  // The real app's picker, Run, Cancel and download handlers drive each case.
  // The worker returns page-number bytes so recognition can only see a rendered page.
  async function playground({ pages, model = "unlimited-ocr", render, recognize }) {
    const elements = new Map();
    const downloads = [];
    const reads = [];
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
    class Worker {
      postMessage({ id, type, page, bytes }) {
        Promise.resolve().then(() => {
          try {
            let payload = {};
            if (type === "init") payload.info = {};
            if (type === "load") payload.model_id = model;
            if (type === "pdf-open") payload.info = { pages };
            if (type === "pdf-render-page") {
              render?.(page);
              payload.png = Uint8Array.of(page);
            }
            if (type === "recognize") {
              const n = new Uint8Array(bytes)[0];
              reads.push(n);
              const output = recognize ? recognize(n, el) : `transcript ${n}`;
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
      document, window: {}, localStorage: { getItem() {} }, Worker, Blob: TestBlob,
      URL: {
        createObjectURL(blob) {
          const id = `blob:${++seq}`;
          urls.set(id, blob);
          return id;
        },
        revokeObjectURL(id) { urls.delete(id); },
      },
      performance: { now: () => ++seq },
      MODELS: { [model]: { label: model } }, totalBytes: () => 0,
      setTimeout: () => 1, clearTimeout() {},
    };
    const code = source.replace(/^import .*model-manifest.*$/m, "").replace(/\bboot\(\);\s*$/, "return boot();");
    el("model-select").value = model;
    await new Function(...Object.keys(dependencies), code)(...Object.values(dependencies));
    await el("consent-yes").click();
    const select = async (name, arrayBuffer = async () => new ArrayBuffer(1)) => {
      const picker = el("file-input");
      picker.files = [{ name, type: "application/pdf", arrayBuffer }];
      await picker.listeners.change({ target: picker });
    };
    const save = () => {
      el("download-xml").click();
      return downloads.at(-1);
    };
    return { select, el, reads, downloads, save, run: () => el("run").click() };
  }
  function check(ok, reason) {
    if (!ok) throw new Error(reason);
  }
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
