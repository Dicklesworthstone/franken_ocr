import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import { clearModelCache, loadModel } from "../loader.js";

const block = 4 * 1024 * 1024;
const data = Uint8Array.from({ length: 2 * block + 173 }, (_, i) => ((i >>> 16) + i) % 251);
const digest = bytes => createHash("sha256").update(bytes).digest("hex");
const spec = { name: "weights.focrq", bytes: data.length, sha256: digest(data) };

// Use real Response streams and save the exact bytes a second worker visit sees.
function fixture(t) {
  const files = new Map();
  const cache = {
    async match(key) { const bytes = files.get(key); return bytes && new Response(bytes); },
    async put(key, response) { files.set(key, new Uint8Array(await response.arrayBuffer())); },
    async delete(key) { return files.delete(key); },
  };
  const originalFetch = globalThis.fetch;
  const originalCaches = globalThis.caches;
  globalThis.caches = { open: async () => cache, delete: async () => files.clear() };
  globalThis.fetch = () => { throw new Error("offline"); };
  t.after(() => { globalThis.fetch = originalFetch; globalThis.caches = originalCaches; });
  return { cache, files };
}

async function load(weights = spec) {
  let received = 0;
  let starts = 0;
  function accept(bytes) {
    assert.deepEqual(bytes, data.subarray(received, received + bytes.length));
    received += bytes.length;
  }
  const progress = [];
  await loadModel("tromr", { weights, sidecars: [] }, {
    begin(bytes, size) { assert.equal(size, weights.bytes); starts++; accept(bytes); },
    push: accept,
  }, (n, total, cached) => { assert.equal(total, weights.bytes); progress.push({ n, cached }); });
  assert.equal(starts, 1);
  assert.equal(received, weights.bytes);
  assert.equal(progress.at(-1).n, weights.bytes);
  return progress;
}

function ranged(start) {
  return new Response(data.subarray(start), {
    status: 206, headers: { "Content-Range": `bytes ${start}-${data.length - 1}/${data.length}` },
  });
}

test("an interrupted visit resumes with a byte range and then works offline", async t => {
  const { files } = fixture(t);
  const requests = [];
  globalThis.fetch = async (url, init) => {
    requests.push(init.headers?.Range);
    if (requests.length > 1) throw new Error("offline");
    return new Response(data.subarray(0, block + 51));
  };
  await assert.rejects(load(), /received 4194304/);
  assert.deepEqual(requests, [undefined, `bytes=${block}-`]);
  assert.equal(files.size, 1);

  globalThis.fetch = async (url, init) => {
    assert.equal(init.headers.Range, `bytes=${block}-`);
    return ranged(block);
  };
  const progress = await load();
  assert.deepEqual(progress[0], { n: block, cached: true });
  assert.equal(progress.at(-1).cached, false);
  globalThis.fetch = () => assert.fail("warm load requested the network");
  assert.ok((await load()).every(p => p.cached));
  await clearModelCache();
  assert.equal(files.size, 0);
});

test("a mirror can ignore Range without duplicating staged bytes", async t => {
  fixture(t);
  let calls = 0;
  globalThis.fetch = async (url, init) => {
    if (++calls === 1) return new Response(data.subarray(0, block + 77));
    assert.equal(init.headers.Range, `bytes=${block}-`);
    return new Response(data);
  };
  await load();
  assert.equal(calls, 2);
});

test("misaligned ranges are refused and corrupt blocks are invalidated", async t => {
  const { files } = fixture(t);
  let calls = 0;
  globalThis.fetch = async () => ++calls === 1 ? new Response(data.subarray(0, block)) : ranged(0);
  await assert.rejects(load(), /unexpected HTTP 206/);
  assert.equal(files.size, 1);
  files.values().next().value[0] ^= 42;
  globalThis.fetch = async () => ranged(block);
  await assert.rejects(loadModel("tromr", { weights: spec, sidecars: [] }, { begin() {}, push() {} }), /SHA-256 mismatch/);
  assert.equal(files.size, 0);
  globalThis.fetch = async () => new Response(data);
  await load();
});

test("existing complete parts load offline and retain whole-file verification", async t => {
  const { files } = fixture(t);
  const pieces = [data.subarray(0, block + 13), data.subarray(block + 13)];
  const parts = pieces.map((bytes, i) => ({ name: `part${i}`, bytes: bytes.length, sha256: digest(bytes) }));
  pieces.forEach((bytes, i) => files.set(`/model/tromr/part${i}`, bytes));
  assert.ok((await load({ ...spec, parts })).every(p => p.cached));
  await assert.rejects(load({ ...spec, parts, sha256: "bad" }), /whole-asset SHA-256 mismatch/);
});

test("cache quota exhaustion still permits a verified load", async t => {
  const { cache } = fixture(t);
  let writes = 0;
  cache.put = async () => { writes++; throw new Error("quota exceeded"); };
  globalThis.fetch = async () => new Response(data);
  await load();
  assert.equal(writes, 1);
});
