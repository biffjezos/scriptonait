// Runs the document extractors (crates/doc-extract) off the main thread,
// in a wasm module of their own. The model's wasm lives in a different
// worker, so an extractor that traps on a malformed file costs the page
// this worker and nothing else: ingest.js starts a fresh one.

import init, { clean_html, extract_pdf } from './extract-pkg/doc_extract.js';

const ready = init();

self.onmessage = async (event) => {
  const { id, kind, input } = event.data;
  try {
    await ready;
    const text = kind === 'pdf' ? extract_pdf(input) : clean_html(input);
    self.postMessage({ id, text });
  } catch (error) {
    self.postMessage({
      id,
      error: String((error && error.message) || error),
      // A wasm trap leaves the module unusable; the page replaces the
      // worker. An ordinary error ("no text found") does not.
      fatal: typeof WebAssembly !== 'undefined' && error instanceof WebAssembly.RuntimeError,
    });
  }
};
