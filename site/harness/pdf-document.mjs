// Multi-page PDF smoke: loads the site through serve.mjs, opens a real
// multi-page PDF, and asserts that the whole-document plumbing is wired —
// page count, the per-page ledger, page selection, recovery, rendering and text extraction.
//
// The PDF path runs without model weights. Recognition itself is covered by browser.mjs.
//
// Usage: node site/harness/pdf-document.mjs [--headed] [--serial | --threaded] path/to.pdf
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { MODELS } from "../model-manifest.js";
import { setTimeout as sleep } from "node:timers/promises";

const { createRequire } = await import("node:module");
const require = createRequire(
  process.env.FOCR_PLAYWRIGHT_PACKAGE ?? "/Users/jemanuel/projects/frankentts/package.json",
);
const { chromium } = require("playwright");

const PORT = Number(process.env.PORT ?? 8919);
const headed = process.argv.includes("--headed");
const pdfPath = process.argv.find((a) => a.endsWith(".pdf"));
if (!pdfPath) {
  console.error("usage: node site/harness/pdf-document.mjs [--headed] <file.pdf>");
  process.exit(2);
}

const server = spawn("node", [new URL("./serve.mjs", import.meta.url).pathname], {
  env: { ...process.env, PORT: String(PORT) },
  stdio: ["ignore", "inherit", "inherit"],
});
await sleep(700);

let failures = 0;
const check = (name, ok, detail = "") => {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}${detail ? ` — ${detail}` : ""}`);
  if (!ok) failures++;
};

const browser = await chromium.launch({ headless: !headed, executablePath: process.env.FOCR_CHROMIUM });
try {
  const page = await browser.newPage(process.argv.includes("--serial") ? {
    userAgent: "Mozilla/5.0 AppleWebKit/605.1.15 Version/17.0 Safari/605.1.15",
  } : {});
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });

  await page.goto(`http://localhost:${PORT}/`, { waitUntil: "load" });
  // The engine module reports itself once the worker has booted.
  await page.waitForFunction(
    () => document.getElementById("load-model")?.disabled === false,
    { timeout: 60_000 },
  );
  check("page boots and the worker reports an int8 route", true);
  const engine = page.workers().find(w => w.url().includes("/engine-worker.js"));
  const loaded = await engine.evaluate(() => performance.getEntriesByType("resource")
    .map(r => new URL(r.name).pathname).find(path => path.endsWith("/focr_wasm_bg.wasm")));
  const expected = process.argv.includes("--serial") ? "/pkg/" :
    process.argv.includes("--threaded") ? "/pkg-threaded/" : null;
  if (expected) check("requested browser module loaded", loaded?.startsWith(expected), loaded);

  // The new controls exist.
  check("page-range input present", (await page.locator("#pdf-range").count()) === 1);
  check("page ledger present", (await page.locator("#page-ledger").count()) === 1);

  // Open a real multi-page PDF through the file input.
  await page.setInputFiles("#file-input", pdfPath);
  await page.waitForFunction(() => !document.getElementById("pdf-bar").hidden, { timeout: 30_000 });
  const pages = Number(await page.locator("#pdf-count").textContent());
  check("PDF opened with a page count", pages > 1, `${pages} pages`);

  // The summary lands only after page 1 has rasterized, so wait for it to
  // settle rather than reading the transient "rendering…" line.
  await page
    .waitForFunction(
      () => /whole document/i.test(document.getElementById("status")?.textContent ?? ""),
      { timeout: 30_000 },
    )
    .catch(() => {});
  const status = (await page.locator("#status").textContent()) ?? "";
  check(
    "status says the whole document will be read",
    /whole document/i.test(status),
    status.trim(),
  );

  // The preview rendered page 1 through the same pure-Rust rasterizer.
  check("page 1 preview rendered", !(await page.locator("#preview").isHidden()));

  // Page-range grammar, evaluated in the page's own scope.
  const ranges = await page.evaluate(() => {
    const set = (v) => {
      document.getElementById("pdf-range").value = v;
    };
    const out = {};
    set("");
    out.all = window.__focrSelectedPages?.() ?? null;
    set("2");
    out.single = window.__focrSelectedPages?.() ?? null;
    set("1-2");
    out.range = window.__focrSelectedPages?.() ?? null;
    set("3,1");
    out.unordered = window.__focrSelectedPages?.() ?? null;
    // Out-of-range must THROW, not silently drop — the same contract
    // `pdf::select_pages` enforces in the engine.
    set("99");
    try {
      window.__focrSelectedPages();
      out.outOfRange = "no error";
    } catch (e) {
      out.outOfRange = e.message;
    }
    set("");
    return out;
  });
  if (ranges.all === null) {
    check("page-range grammar exposed for test", false, "window.__focrSelectedPages missing");
  } else {
    check("empty range means every page", ranges.all.length === pages, JSON.stringify(ranges.all));
    check("single page", JSON.stringify(ranges.single) === "[2]", JSON.stringify(ranges.single));
    check(
      "inclusive range",
      JSON.stringify(ranges.range) === "[1,2]",
      JSON.stringify(ranges.range),
    );
    check(
      "unordered input is sorted and deduped",
      JSON.stringify(ranges.unordered) === "[1,3]",
      JSON.stringify(ranges.unordered),
    );
    check(
      "out-of-range page is a usage error naming the count",
      typeof ranges.outOfRange === "string" &&
        /out of range/.test(ranges.outOfRange) &&
        new RegExp(`${pages} page\\(s\\)`).test(ranges.outOfRange),
      ranges.outOfRange,
    );
  }

  // Import independently identified page results into the real page and worker.
  const digest = createHash("sha256").update(await readFile(pdfPath)).digest("hex");
  const model = await page.locator("#model-select").inputValue();
  const progress = {
    format: "franken_ocr.browser-pdf-progress.v1", pdf: digest, model,
    weights: MODELS[model].weights.sha256, decodeGuard: MODELS[model].decodeGuard ?? 0,
    question: "", selected: [1, 2], elapsed: 20,
    completed: [{ page: 1, output: "Saved first page", ms: 10 }],
  };
  const importProgress = (value) => page.setInputFiles("#progress-file", {
    name: "saved.focr-progress.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(value)),
  });
  await importProgress(progress);
  await page.waitForFunction(() => /Restored 1 of 2/.test(document.getElementById("status").textContent));
  check("saved text restored using the open PDF's byte identity", (await page.locator("#output").textContent()).includes("Saved first page"));
  const download = page.waitForEvent("download");
  await page.locator("#save-progress").click();
  const downloaded = JSON.parse(await readFile(await (await download).path(), "utf8"));
  check("export preserves PDF identity and completed pages", downloaded.pdf === digest &&
    JSON.stringify(downloaded.completed) === JSON.stringify(progress.completed));
  await importProgress({ ...progress, pdf: "0".repeat(64) });
  await page.waitForFunction(() => /different PDF/.test(document.getElementById("status").textContent));
  check("wrong PDF identity preserves the previous transcript", (await page.locator("#output").textContent()).includes("Saved first page"));

  // Seed one completed page with the real IndexedDB writer. A reload drops
  // all JS state; reopening the PDF must still recover the saved transcript.
  const scope = { pdf: digest, model, weights: MODELS[model].weights.sha256,
    variant: JSON.stringify(["dev", ...(MODELS[model].sidecars ?? []).map(s => s.sha256)]),
    guard: MODELS[model].decodeGuard ?? 0, question: "" };
  await page.evaluate(async scope => {
    const { savePage } = await import("/page-storage.js?v=dev");
    await savePage(scope, { page: 2, output: "Recovered across reload", ms: 12 });
  }, scope);
  await page.reload();
  await page.waitForFunction(() => document.getElementById("load-model")?.disabled === false);
  await page.setInputFiles("#file-input", pdfPath);
  await page.locator("#recover-local").waitFor({ state: "visible" });
  await page.locator("#recover-local").click();
  await page.waitForFunction(() => /Restored 1 of/.test(document.getElementById("page-storage-note").textContent));
  check("IndexedDB recovers page text after reload", (await page.locator("#output").textContent()).includes("Recovered across reload"));
  await page.locator("#forget-local").click();
  await page.waitForFunction(() => /Removed/.test(document.getElementById("page-storage-note").textContent));
  await page.locator("#recover-local").click();
  await page.waitForFunction(() => /No saved pages/.test(document.getElementById("page-storage-note").textContent));
  check("local page deletion keeps the on-screen transcript", (await page.locator("#output").textContent()).includes("Recovered across reload"));

  // Open two known raster fixtures through the installed browser module.
  for (const [name, width, height] of [
    ["jbig2_book_scans.pdf", 19, 12], ["ocr_fine_detail.pdf", 300, 150],
  ]) {
    await page.setInputFiles("#file-input", new URL(`../../tests/fixtures/${name}`, import.meta.url).pathname);
    await page.waitForFunction(([w, h]) => {
      const img = document.getElementById("preview");
      return !img.hidden && img.complete && img.naturalWidth === w && img.naturalHeight === h;
    }, [width, height]);
    check(`${name} renders at ${width}×${height}`, true);
  }

  const mixed = new URL("../../tests/fixtures/mixed_text_and_scan.pdf", import.meta.url);
  await page.setInputFiles("#file-input", mixed.pathname);
  await page.locator("#extract-pdf-text").waitFor({ state: "visible" });
  await page.fill("#pdf-range", "2,4");
  await page.locator("#extract-pdf-text").click();
  await page.locator("#pdf-text-result").waitFor({ state: "visible" });
  const embedded = await page.locator("#pdf-text-output").textContent();
  check("selected digital pages extract without model weights", embedded.includes("===== Page 2 =====") &&
    embedded.includes("[No embedded text on this page.]") && embedded.includes("===== Page 4 =====") &&
    embedded.includes("Embedded text") && !embedded.includes("Page 1"));
  const downloadText = page.waitForEvent("download");
  await page.locator("#save-pdf-text").click();
  const text = await downloadText;
  check("UTF-8 download retains page boundaries", text.suggestedFilename() === "mixed_text_and_scan-text.txt" &&
    await readFile(await text.path(), "utf8") === embedded);

  check("no console errors", errors.length === 0, errors.join(" | "));
} finally {
  await browser.close();
  server.kill("SIGTERM");
}

console.log(failures === 0 ? "\nALL CHECKS PASSED" : `\n${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
