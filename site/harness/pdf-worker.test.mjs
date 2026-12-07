import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const source = await readFile(new URL("../engine-worker.js", import.meta.url), "utf8");

test("open PDFs keep the strongest available parser and leave the active OCR engine in place", async () => {
  for (const [activeHandle, serialHandle] of [[true, true], [false, true], [false, false]]) {
    let imports = 0, initializations = 0, frees = 0;
    class Document {
      constructor(bytes) { this.n = bytes[0]; }
      page_count() { return this.n; }
      source_sha256() { return "a".repeat(64); }
      embedded_text(page) { return `text ${page}`; }
      render_page(page) { return Uint8Array.of(page); }
      free() { frees++; }
    }
    const active = {
      WasmPdfDocument: activeHandle ? Document : undefined,
      pdf_info(bytes) { return JSON.stringify({ pages: bytes[0] }); },
      pdf_render_page(bytes, page) { return Uint8Array.of(bytes[0], page); },
    };
    const serial = {
      WasmPdfDocument: serialHandle ? Document : undefined,
      async default() { initializations++; },
    };
    const install = new Function("self", "active", "loadSerial", "WebAssembly", "fetch",
      source.replace('import(`${SERIAL_PKG_DIR}/focr_wasm.js?v=@SITEV@`)', 'loadSerial()') +
      "\npkg = active; pkgDir = THREADED_PKG_DIR; return { dispatch, active: () => pkg };");
    const worker = install({}, active, () => { imports++; return serial; },
      { async compileStreaming() { return {}; } }, () => ({}));
    assert.equal(imports, 0);
    const modern = activeHandle || serialHandle;
    for (const pages of [2, 3]) {
      const { info } = await worker.dispatch({ type: "pdf-open", bytes: Uint8Array.of(pages).buffer });
      assert.equal(info.pages, pages);
      assert.equal(Boolean(info.embeddedText), modern);
      assert.deepEqual([...(await worker.dispatch({ type: "pdf-render-page", page: 1 })).png], modern ? [1] : [pages, 1]);
      if (modern) {
        assert.equal((await worker.dispatch({ type: "pdf-embedded-text", page: 2 })).text, "text 2");
      }
    }
    await worker.dispatch({ type: "pdf-close" });
    await assert.rejects(worker.dispatch({ type: "pdf-render-page", page: 1 }), /no PDF is open/);
    assert.equal(imports, Number(!activeHandle));
    assert.equal(initializations, Number(!activeHandle && serialHandle));
    assert.equal(frees, modern ? 2 : 0);
    assert.equal(worker.active(), active);
  }
});
