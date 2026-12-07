// Verified model loader.
//
// Two lanes, one discipline (size + full SHA-256 against the pinned manifest,
// verified on first download AND on every warm start):
//
// * Sidecars (KB..MB): fetched, verified, materialized, cached — simple.
// * Weights (58 MB .. 3 GB): STREAMED. Chrome refuses a single multi-GB
//   ArrayBuffer ("Array buffer allocation failed", measured at 3.0 GB), so the
//   weight bytes are never materialized JS-side: each fetch chunk is hashed
//   incrementally (site/sha256.js — WebCrypto cannot stream), handed to the
//   wasm staging sink, and saved in bounded, resumable Cache API blocks.
//   Each cache write completes before the stream advances.
//
// The sink contract (implemented by the engine worker over ModelStaging):
//   sink.begin(prefix, totalBytes)  — called once with the first >=PREFIX
//                                     bytes (or the whole asset if smaller);
//                                     the worker runs plan() and pushes it.
//   sink.push(chunk)                — every subsequent chunk, in order.
// Verification completes AFTER the stream; on mismatch the cache entry is
// deleted and the load throws — the worker never hydrates unverified staging.
//
// Runs inside the engine worker (Cache API is worker-visible).

import { Sha256 } from "./sha256.js";

const CACHE_NAME = "focr-models-v1";
const BLOCK_BYTES = 4 * 1024 * 1024;
const PREFIX_BYTES = 4 * 1024 * 1024;

// Where a model file comes from, best source first.
//
// Hugging Face is fetched DIRECTLY, cross-origin. It serves ranged requests,
// sits behind a CDN, and — unlike GitHub release assets — sends CORS headers
// (`access-control-allow-origin`, reflected on the 302 and `*` on the CDN it
// redirects to), so the browser can stream from it without a same-origin hop.
// Going direct means multi-gigabyte model downloads never cross this site's own
// bandwidth bill.
//
// The same-origin Pages Function stays as the fallback: it forwards to the same
// two upstreams server-side, so a Hugging Face outage (or a CSP/extension that
// blocks the cross-origin fetch) still resolves.
//
// Every byte is SHA-256-verified against the pinned manifest no matter which
// source answered, so switching sources — even mid-asset, between parts — cannot
// yield a mixed or corrupt artifact.
const HF_BASE = "https://huggingface.co/Dicklesworthstone/franken_ocr-weights/resolve/main/";

// Per-model subdirectory inside the weights repo. Mirrors the layout in
// models/manifest-v2.json, which is the source of truth for what is published.
const HF_SUBDIR = {
  "unlimited-ocr": "",
  "got-ocr2": "",
  smolvlm2: "smolvlm2/",
  onechart: "onechart/",
  tromr: "tromr/",
};

/** Cache key. Stable across sources, so a fallback still hits a warm cache. */
function assetUrl(modelId, name) {
  return `/model/${modelId}/${name}`;
}

/** Candidate sources for one file, best first. */
function assetSources(modelId, name) {
  const subdir = HF_SUBDIR[modelId];
  const sources = [];
  if (subdir !== undefined) sources.push(`${HF_BASE}${subdir}${name}`);
  sources.push(assetUrl(modelId, name)); // same-origin proxy fallback
  return sources;
}

/** Fetch from the first source that answers; throws if none do. */
async function fetchFromAnySource(modelId, name) {
  let lastError;
  for (const url of assetSources(modelId, name)) {
    try {
      const response = await fetch(url);
      if (response.ok || response.status === 206) return response;
      lastError = new Error(`${name}: HTTP ${response.status}`);
      await response.body?.cancel();
    } catch (err) {
      // A cross-origin failure (CSP, offline, DNS) is not fatal on its own —
      // that is what the same-origin fallback is for.
      lastError = err;
    }
  }
  throw lastError ?? new Error(`${name}: no source answered`);
}

async function sha256HexOneShot(buf) {
  const digest = await crypto.subtle.digest("SHA-256", buf);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/** Small-asset lane: fetch, verify, materialize, cache. */
async function fetchVerifiedSmall(modelId, spec, onProgress) {
  const url = assetUrl(modelId, spec.name);
  const cache = await caches.open(CACHE_NAME);

  const cached = await cache.match(url);
  if (cached) {
    const buf = await cached.arrayBuffer();
    if (buf.byteLength === spec.bytes && (await sha256HexOneShot(buf)) === spec.sha256) {
      onProgress?.(spec.bytes, true);
      return new Uint8Array(buf);
    }
    await cache.delete(url);
  }

  const resp = await fetchFromAnySource(modelId, spec.name);
  const buf = new Uint8Array(await resp.arrayBuffer());
  if (buf.byteLength !== spec.bytes) {
    throw new Error(`${spec.name}: got ${buf.byteLength} of ${spec.bytes} bytes`);
  }
  if ((await sha256HexOneShot(buf)) !== spec.sha256) {
    throw new Error(`${spec.name}: SHA-256 mismatch`);
  }
  try {
    await cache.put(url, new Response(buf, { headers: { "content-type": "application/octet-stream" } }));
  } catch (error) {
    console.warn(`cache.put(${spec.name}) failed: ${error.message}`);
  }
  onProgress?.(spec.bytes, false);
  return buf;
}

/**
 * The whole-asset streaming state: one SHA-256, one sink, one progress counter,
 * shared across every part so N parts behave as ONE logical byte stream.
 */
class WeightsPump {
  constructor(spec, sink, onProgress) {
    this.spec = spec;
    this.sink = sink;
    this.onProgress = onProgress;
    this.hash = new Sha256();
    this.received = 0;
    this.prefixChunks = [];
    this.prefixLen = 0;
    this.began = false;
  }

  beginIfReady(eof) {
    if (this.began || (!eof && this.prefixLen < Math.min(PREFIX_BYTES, this.spec.bytes))) return;
    const prefix = new Uint8Array(this.prefixLen);
    let off = 0;
    for (const p of this.prefixChunks) {
      prefix.set(p, off);
      off += p.length;
    }
    this.prefixChunks = [];
    this.sink.begin(prefix, this.spec.bytes);
    this.began = true;
  }

  push(value, fromCache) {
    this.hash.update(value);
    this.received += value.length;
    if (!this.began) {
      this.prefixChunks.push(value);
      this.prefixLen += value.length;
      this.beginIfReady(false);
    } else {
      this.sink.push(value);
    }
    this.onProgress?.(this.received, fromCache);
  }

  finish() {
    this.beginIfReady(true); // short asset: the whole thing was the prefix
    if (this.received !== this.spec.bytes) {
      throw new Error(`${this.spec.name}: got ${this.received} of ${this.spec.bytes} bytes`);
    }
    const hex = this.hash.hex();
    if (hex !== this.spec.sha256) {
      throw new Error(`${this.spec.name}: whole-asset SHA-256 mismatch (got ${hex.slice(0, 12)}…)`);
    }
  }
}

// Content-addressed checkpoints cannot be reused with a different manifest.
function blockKey(url, part, offset) {
  return `${url}?sha256=${part.sha256}&offset=${offset}`;
}

async function* responseBytes(response) {
  if (!response.body) throw new Error("empty response body");
  const reader = response.body.getReader();
  let finished = false;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) {
        finished = true;
        return;
      }
      if (value.length) yield value;
    }
  } finally {
    if (!finished) await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

// Keep the final block until EOF confirms the exact response length. On a
// broken connection the next mirror can continue at the last block boundary
// without replaying any bytes into the wasm staging sink.
async function* downloadBlocks(source, size, offset) {
  const response = await fetch(source, offset ? { headers: { Range: `bytes=${offset}-` } } : {});
  const range = response.headers.get("content-range");
  if (response.status !== 200 &&
      !(response.status === 206 && range === `bytes ${offset}-${size - 1}/${size}`)) {
    await response.body?.cancel();
    throw new Error(`unexpected HTTP ${response.status}${range ? ` (${range})` : ""}`);
  }
  // An origin may ignore Range. Skip its prefix on the wire; staging and
  // hashing have already consumed those bytes from disk.
  let skip = response.status === 200 ? offset : 0;
  let block = new Uint8Array(Math.min(BLOCK_BYTES, size - offset));
  let filled = 0;
  for await (const bytes of responseBytes(response)) {
    const discard = Math.min(skip, bytes.length);
    skip -= discard;
    let pos = discard;
    while (pos < bytes.length) {
      if (offset + filled === size) throw new Error("body exceeds pinned size");
      const count = Math.min(block.length - filled, bytes.length - pos);
      block.set(bytes.subarray(pos, pos + count), filled);
      filled += count;
      pos += count;
      if (filled === block.length && offset + filled < size) {
        yield block;
        offset += filled;
        block = new Uint8Array(Math.min(BLOCK_BYTES, size - offset));
        filled = 0;
      }
    }
  }
  if (skip || offset + filled !== size) throw new Error("incomplete response body");
  if (filled) yield block;
}

async function streamPart(cache, modelId, part, pump) {
  const url = assetUrl(modelId, part.name);
  const hash = new Sha256();
  let offset = 0;
  function accept(bytes, cached) {
    if (offset + bytes.length > part.bytes) throw new Error("body exceeds pinned size");
    hash.update(bytes);
    pump.push(bytes, cached);
    offset += bytes.length;
  }

  // Existing complete downloads remain usable offline.
  const legacy = await cache.match(url);
  if (legacy?.body) {
    for await (const bytes of responseBytes(legacy)) {
      if (offset + bytes.length > part.bytes) {
        await cache.delete(url);
        throw new Error(`cached ${part.name} exceeds its pinned size; retry the load`);
      }
      accept(bytes, true);
    }
    if (offset !== part.bytes || hash.hex() !== part.sha256) {
      await cache.delete(url);
      throw new Error(`cached ${part.name} failed verification; retry the load`);
    }
    return;
  }

  while (offset < part.bytes) {
    const key = blockKey(url, part, offset);
    const hit = await cache.match(key);
    if (!hit) break;
    const bytes = new Uint8Array(await hit.arrayBuffer());
    if (bytes.length !== Math.min(BLOCK_BYTES, part.bytes - offset)) {
      await cache.delete(key);
      break;
    }
    accept(bytes, true);
  }

  let cacheWritable = true;
  let lastError;
  for (const source of assetSources(modelId, part.name)) {
    if (offset === part.bytes) break;
    const blocks = downloadBlocks(source, part.bytes, offset);
    try {
      for (;;) {
        let next;
        try {
          next = await blocks.next();
        } catch (error) {
          lastError = error;
          break;
        }
        if (next.done) break;
        if (cacheWritable) {
          try {
            await cache.put(blockKey(url, part, offset), new Response(next.value));
          } catch (error) {
            // A full cache limits resume to the saved prefix; OCR can proceed.
            cacheWritable = false;
            console.warn(`cache.put(${part.name}) failed: ${error.message}`);
          }
        }
        // Sink errors must abort. A retry could double-feed a block.
        accept(next.value, false);
      }
    } finally {
      await blocks.return();
    }
  }
  if (offset !== part.bytes) {
    throw new Error(`${part.name}: received ${offset} of ${part.bytes} bytes: ${lastError?.message ?? "incomplete download"}`);
  }
  if (hash.hex() !== part.sha256) {
    // The publisher pins the part, so discard all of this part on mismatch.
    for (let pos = 0; pos < part.bytes; pos += BLOCK_BYTES) {
      await cache.delete(blockKey(url, part, pos));
    }
    throw new Error(`${part.name}: SHA-256 mismatch; retry the load`);
  }
}

async function streamWeights(modelId, spec, sink, onProgress) {
  const cache = await caches.open(CACHE_NAME);
  const parts = spec.parts ?? [spec];
  const pump = new WeightsPump(spec, sink, onProgress);
  for (const part of parts) await streamPart(cache, modelId, part, pump);
  pump.finish();
}

/**
 * Load every asset of `model`: sidecars materialize (returned), weights
 * stream into `weightsSink`. `onProgress(loadedTotal, grandTotal, fromCache)`.
 */
export async function loadModel(modelId, model, weightsSink, onProgress) {
  const grandTotal = model.weights.bytes + model.sidecars.reduce((n, s) => n + s.bytes, 0);
  let base = 0;

  const sidecars = [];
  for (const spec of model.sidecars) {
    const bytes = await fetchVerifiedSmall(modelId, spec, (n, fromCache) =>
      onProgress?.(base + n, grandTotal, fromCache),
    );
    sidecars.push({ name: spec.name, bytes });
    base += spec.bytes;
  }
  await streamWeights(modelId, model.weights, weightsSink, (n, fromCache) =>
    onProgress?.(base + n, grandTotal, fromCache),
  );
  return { sidecars };
}

/** Wipe the model cache (the reset page and the Clear button use this). */
export async function clearModelCache() {
  await caches.delete(CACHE_NAME);
}
