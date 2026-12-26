// Runs the document extractors (crates/doc-extract) off the main thread,
// in a wasm module of their own. The model's wasm lives in a different
// worker, so an extractor that traps on a malformed file costs the page
// this worker and nothing else: ingest.js starts a fresh one.

import init, {
  main_content_html, extract_pdf, detect_type, wrap_text, paragraphs,
  html_to_text, parse_url_list, parse_documents, format_document,
} from './extract-pkg/doc_extract.js';

const ready = init();

const KINDS = {
  html: ({ text }) => main_content_html(text),
  pdf: ({ bytes }) => extract_pdf(bytes),
  detect: ({ bytes, contentType }) => detect_type(bytes, contentType) ?? null,
  wrap: ({ text, width }) => wrap_text(text, width),
  paragraphs: ({ text, width }) => paragraphs(text, width),
  htmlToText: ({ text, width }) => html_to_text(text, width),
  urlList: ({ text }) => JSON.parse(parse_url_list(text) ?? 'null'),
  documents: ({ text }) => JSON.parse(parse_documents(text) ?? 'null'),
  format: ({ document }) => format_document(JSON.stringify(document)),
};

self.onmessage = async (event) => {
  const { id, kind, input } = event.data;
  try {
    await ready;
    self.postMessage({ id, result: KINDS[kind](input) });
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
