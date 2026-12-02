// Exercise the real page and worker handlers without downloading model weights.
import { readFile } from "node:fs/promises";
import test from "node:test";
import assert from "node:assert/strict";

test("only the selected model load can enable OCR", async () => {
  const source = await readFile(new URL("../app.js", import.meta.url), "utf8");
  const els = new Map();
  const el = (id) => {
    if (!els.has(id)) els.set(id, {
      value: "", style: {}, listeners: {}, classList: { add() {} },
      addEventListener(event, fn) { this.listeners[event] = fn; },
    });
    return els.get(id);
  };
  let worker;
  const loads = [];
  class Worker {
    constructor() { worker = this; }
    postMessage(data) {
      if (data.type === "init") {
        Promise.resolve().then(() => this.onmessage({ data: { id: data.id, type: "init:ok", info: {} } }));
      } else if (data.type === "load") {
        loads.push(data);
      }
    }
  }
  const document = { getElementById: el, addEventListener() {} };
  const models = { "unlimited-ocr": { label: "OCR" }, smolvlm2: { label: "SmolVLM2" } };
  const code = source.replace(/^import .*model-manifest.*$/m, "").replace(/\bboot\(\);\s*$/, "return boot();");
  await new Function("document", "window", "Worker", "localStorage", "MODELS", "totalBytes", "setTimeout", "clearTimeout", code)(
    document, {}, Worker, { getItem() {} }, models, () => 0, () => 1, () => {},
  );
  const load = () => el("consent-yes").listeners.click();
  const choose = (id) => el("model-select").listeners.change({ target: { value: id } });
  const reply = (req, error) => worker.onmessage({ data: {
    id: req.id, type: error ? "load:err" : "load:ok", error, model_id: req.model, license: req.model,
  } });
  const first = load();
  choose("smolvlm2");
  const second = load();
  // Reselect the original model. Matching the model name alone would accept
  // the first response and start OCR before the last requested load finishes.
  choose("unlimited-ocr");
  const third = load();
  worker.onmessage({ data: { type: "progress", loadVersion: loads[0].loadVersion, loaded: 3, total: 9 } });
  assert.equal(el("progress-wrap").hidden, true);
  reply(loads[0]);
  await first;
  assert.equal(el("status").textContent, "Downloading + verifying model…");
  assert.equal(el("license").textContent, undefined);
  reply(loads[1], "earlier load failed");
  await second;
  assert.equal(el("status").textContent, "Downloading + verifying model…");
  reply(loads[2]);
  await third;
  assert.match(el("status").textContent, /Model ready \(unlimited-ocr/);
  assert.equal(el("license").textContent, "unlimited-ocr");
});

test("clearing a question restores captioning on the warm model", async () => {
  const source = await readFile(new URL("../engine-worker.js", import.meta.url), "utf8");
  const recognize = new Function("self", source + `
    return (wasm, instance, question) => {
      pkg = wasm;
      modelKey = "smolvlm2";
      engine = instance;
      return dispatch({ type: "recognize", bytes: new Uint8Array(1), question });
    };`)({ postMessage() {} });
  let prompt;
  const wasm = { reset_cancel() {}, set_smolvlm2_question(q) { prompt = q; } };
  const engine = { recognize_json() { return JSON.stringify({ output: prompt || "caption" }); } };
  assert.equal((await recognize(wasm, engine, "How many?")).result.output, "How many?");
  assert.equal((await recognize(wasm, engine, "")).result.output, "caption");
  assert.equal((await recognize(wasm, engine, "Read the sign")).result.output, "Read the sign");
  assert.equal((await recognize(wasm, engine)).result.output, "caption");
});
