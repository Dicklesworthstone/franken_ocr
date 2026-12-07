// Each completed page is an independent transaction so a tab can be closed mid-document.
// The source PDF and model weights never enter this database.
const DB = "focr-document-pages";
const STORE = "pages";
async function withPages(mode, work) {
  const db = await new Promise((resolve, reject) => {
    const request = indexedDB.open(DB, 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore(STORE, { keyPath: ["pdf", "model", "weights", "variant", "guard", "question", "page"] })
        .createIndex("pdf", "pdf");
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, mode);
      let result;
      tx.oncomplete = () => resolve(result);
      tx.onabort = () => reject(tx.error ?? new Error("Page storage transaction was interrupted"));
      result = work(tx.objectStore(STORE));
    });
  } finally { db.close(); }
}

export function savePage(scope, row) {
  return withPages("readwrite", store => {
    store.put({ ...scope, page: row.page, output: row.output, ms: row.ms });
  });
}

export function readPages(scope, selected) {
  return withPages("readonly", store => {
    const rows = [];
    const prefix = [scope.pdf, scope.model, scope.weights, scope.variant, scope.guard, scope.question];
    // Queue the selected reads in the same transaction and preserve source order.
    for (const page of selected) {
      const request = store.get([...prefix, page]);
      request.onsuccess = () => { if (request.result) rows.push(request.result); };
    }
    return rows;
  });
}

export function forgetPages(pdf) {
  return withPages("readwrite", store => {
    const cursor = store.index("pdf").openKeyCursor(IDBKeyRange.only(pdf));
    cursor.onsuccess = () => {
      if (!cursor.result) return;
      store.delete(cursor.result.primaryKey);
      cursor.result.continue();
    };
  });
}
