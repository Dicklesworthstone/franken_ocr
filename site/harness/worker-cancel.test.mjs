import assert from "node:assert/strict";
import { on } from "node:events";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { Worker } from "node:worker_threads";

function syncEngineWorker() {
  const { parentPort, workerData } = require("node:worker_threads");
  const self = { postMessage: (message) => parentPort.postMessage(message) };
  let progress;
  let stopped;
  let calls = 0;
  const bindings = {
    set_progress_callback(fn) { progress = fn; },
    request_cancel() { stopped = true; },
    reset_cancel() { stopped = false; },
  };
  const model = {
    recognize_json() {
      calls++;
      if (calls === 1) {
        progress("decode", 1, 100);
        // Hold the synchronous call open while the parent handles progress.
        const gate = new Int32Array(workerData.gate);
        if (Atomics.wait(gate, 0, 0, 5000) === "timed-out") throw new Error("parent did not release the forward");
        progress("decode", 2, 100); // same stage and timestamp: no progress post is due
        if (stopped) throw new Error("engine observed shutdown at token 2");
        throw new Error("engine missed shutdown");
      }
      if (stopped) throw new Error("stale shutdown on next run");
      return JSON.stringify({ output: `warm run ${calls}` });
    },
  };
  const install = new Function("self", "performance", "bindings", "model", workerData.source +
    "\npkg = bindings; engine = model; installProgressRelay();");
  install(self, { now: () => 10 }, bindings, model);
  parentPort.on("message", (data) => self.onmessage({ data }));
}

async function verifyWorkerCancellation(t) {
  const source = await readFile(new URL("../engine-worker.js", import.meta.url), "utf8");
  const gate = new Int32Array(new SharedArrayBuffer(4));
  const word = new Int32Array(new SharedArrayBuffer(4));
  const worker = new Worker(`(${syncEngineWorker})()`, { eval: true, workerData: { source, gate: gate.buffer } });
  t.after(() => worker.terminate());
  const messages = on(worker, "message");
  t.after(() => messages.return());
  async function receive(predicate) {
    for (;;) {
      const { value: [message] } = await messages.next();
      if (predicate(message)) return message;
    }
  }
  function recognize(id, buffer) {
    worker.postMessage({ id, type: "recognize", bytes: new ArrayBuffer(1), cancelBuffer: buffer });
  }
  recognize(1, word.buffer);
  await receive((message) => message.type === "recognize-progress");
  // The worker's event loop is blocked in recognize_json. Only shared memory
  // can carry the button press until that call returns.
  Atomics.store(word, 0, 1);
  Atomics.store(gate, 0, 1);
  Atomics.notify(gate, 0);
  const first = await receive((message) => message.id === 1);
  assert.equal(first.type, "recognize:err");
  assert.match(first.error, /engine observed shutdown at token 2/);

  recognize(2, word.buffer);
  const beforeEntry = await receive((message) => message.id === 2);
  assert.equal(beforeEntry.type, "recognize:err");
  assert.match(beforeEntry.error, /cancelled/);

  recognize(3, new SharedArrayBuffer(4));
  const next = await receive((message) => message.id === 3);
  assert.deepEqual(next.result, { output: "warm run 2" });
}

test("a shared cancel reaches a synchronous worker forward before its next progress post", { timeout: 10000 }, verifyWorkerCancellation);
