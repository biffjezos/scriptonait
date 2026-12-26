// Turning documents into plain training text, and running URL-list
// download jobs.
//
// Everything here runs in the page: fetch, type detection, extraction.
// Nothing is sent anywhere but the URLs the user listed. Documents are
// read by Rust (crates/doc-extract), built by the deploy workflow and run
// in a worker of their own.

// --- URL lists and saved documents ---------------------------------------

/// Both open with a `---` line; other text need not reach the extractor.
const framed = (text) => /^\uFEFF?---/.test(text);

/// `[{ url, meta }]` for a URL-list document (`type: url-list`), else null.
/// An entry with no `url` comes back with an empty one.
export async function parseUrlList(text) {
  return framed(text) ? extract('urlList', { text }) : null;
}

/// Every saved document in `text` (one file's worth, a bundle included)
/// as `[{ title, kind, url, meta, text }]`, or null when the text does
/// not open with a `type: document` header.
export async function parseDocuments(text) {
  // A bundle may open with blank lines.
  return framed(text.trimStart()) ? extract('documents', { text }) : null;
}

/// One source as a saved document.
export function formatDocument(source) {
  return extract('format', {
    document: {
      title: String(source.title),
      kind: String(source.kind),
      url: source.sourceUrl || '',
      meta: source.meta || {},
      text: source.rawText || '',
    },
  });
}

// --- HTML to text ----------------------------------------------------------

const DROPPED = 'script,style,noscript,template,svg,iframe,canvas,form,nav,footer,aside,button,select,head';
const BLOCKS = new Set([
  'ADDRESS', 'ARTICLE', 'BLOCKQUOTE', 'DD', 'DIV', 'DL', 'DT', 'FIELDSET', 'FIGCAPTION', 'FIGURE',
  'H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'HR', 'LI', 'MAIN', 'OL', 'P', 'PRE', 'SECTION', 'TABLE',
  'TR', 'UL',
]);

function htmlToText(markup) {
  const doc = new DOMParser().parseFromString(markup, 'text/html');
  doc.querySelectorAll(DROPPED).forEach((node) => node.remove());
  const root = doc.querySelector('main, article, [role="main"]') || doc.body;
  if (!root) return '';
  const out = [];
  const walk = (node) => {
    if (node.nodeType === Node.TEXT_NODE) {
      out.push(node.nodeValue);
      return;
    }
    if (node.nodeType !== Node.ELEMENT_NODE) return;
    if (node.tagName === 'BR') {
      out.push('\n');
      return;
    }
    const block = BLOCKS.has(node.tagName);
    if (block) out.push('\n\n');
    node.childNodes.forEach(walk);
    if (block) out.push('\n\n');
  };
  walk(root);
  return out.join('');
}

function decode(bytes, contentType) {
  const charset = /charset=([^;\s]+)/i.exec(contentType || '');
  try {
    return new TextDecoder(charset ? charset[1].replace(/["']/g, '') : 'utf-8').decode(bytes);
  } catch (error) {
    return new TextDecoder('utf-8').decode(bytes);
  }
}

// --- The Rust extractors -------------------------------------------------

let extractor = null;

function retireExtractor(error) {
  if (!extractor) return;
  for (const request of extractor.pending.values()) request.reject(error);
  extractor.worker.terminate();
  extractor = null;
}

function startExtractor() {
  const worker = new Worker(new URL('./extract-worker.js', import.meta.url), { type: 'module' });
  const state = { worker, pending: new Map(), next: 1 };
  worker.onmessage = (event) => {
    const { id, result, error, fatal } = event.data;
    const request = state.pending.get(id);
    if (!request) return;
    state.pending.delete(id);
    if (error === undefined) request.resolve(result);
    else request.reject(new Error(error));
    if (fatal) retireExtractor(new Error('the extractor crashed'));
  };
  worker.onerror = () => retireExtractor(new Error('the extractor could not start'));
  return state;
}

/// The longest one call into the extractor may take. A crafted document can
/// keep a parser busy for hours; the worker is stopped instead.
const EXTRACT_TIME_LIMIT_MS = 60_000;

/// Runs `kind` (see extract-worker.js) in the extractor worker.
function extract(kind, input) {
  return new Promise((resolve, reject) => {
    if (!extractor) extractor = startExtractor();
    const state = extractor;
    const id = state.next;
    state.next += 1;
    const timer = setTimeout(() => {
      if (extractor === state) retireExtractor(new Error('reading the document took too long'));
    }, EXTRACT_TIME_LIMIT_MS);
    const settle = (done) => (value) => {
      clearTimeout(timer);
      done(value);
    };
    state.pending.set(id, { resolve: settle(resolve), reject: settle(reject) });
    state.worker.postMessage({ id, kind, input });
  });
}

/// 'pdf' | 'html' | 'text' | null (not a document this can read).
export function detectType(bytes, contentType) {
  // Only the start of a file decides.
  return extract('detect', { bytes: bytes.slice(0, 4096), contentType: contentType || '' });
}

/// Plain text with no formatting, whatever the source was. HTML and PDF
/// are flattened to paragraphs; text keeps its own line structure and
/// only gets lines over `maxLineChars` broken.
export async function bytesToPlainText(bytes, { contentType = '', maxLineChars = 0 } = {}) {
  const type = await detectType(bytes, contentType);
  if (type === null) {
    throw new Error(`unsupported type${contentType ? ` (${contentType.split(';')[0].trim()})` : ''}`);
  }
  const width = maxLineChars > 0 ? Math.floor(maxLineChars) : 0;
  let text;
  if (type === 'pdf') {
    text = await extract('paragraphs', { text: await extract('pdf', { bytes }), width });
  } else if (type === 'html') {
    const markup = decode(bytes, contentType);
    // The Rust extractor keeps only the page's main content. A page it
    // finds none in is flattened whole instead.
    const content = await extract('html', { text: markup }).catch(() => markup);
    text = await extract('paragraphs', { text: htmlToText(content), width });
  } else {
    text = await extract('wrap', { text: decode(bytes, contentType), width });
  }
  if (!text.trim()) throw new Error('no text found');
  return text;
}

/// The id the server files a downloaded document under: FNV-1a over the
/// address, the same function as `id_for` in llm-server's library.rs.
export function libraryId(url) {
  let hash = 0xcbf29ce484222325n;
  for (const byte of new TextEncoder().encode(url)) {
    hash = ((hash ^ BigInt(byte)) * 0x100000001b3n) & 0xffffffffffffffffn;
  }
  return hash.toString(16).padStart(16, '0');
}

// --- Download jobs ------------------------------------------------------

/// The same download, made by the llm-server (`server` is
/// `{ baseUrl, token, keep, prepare }`): it reads sites a browser may not,
/// and with `keep` also stores the document on the server's volume. With
/// `prepare` the server also does the whole preparation: it keeps the
/// document and answers with the finished plain text.
function fetchThroughServer(server, url, maxLineChars, signal) {
  const headers = { 'Content-Type': 'application/json' };
  if (server.token) headers.Authorization = `Bearer ${server.token}`;
  // `library`: the document the server already holds, read back as it was
  // stored, with no download.
  if (server.library) {
    return fetch(`${server.baseUrl.replace(/\/+$/, '')}/library/${libraryId(url)}`, { headers, signal });
  }
  const route = server.prepare ? 'import' : 'fetch';
  const body = server.prepare
    ? { url, max_line_chars: maxLineChars, timeout_seconds: server.timeoutSeconds }
    : { url, keep: Boolean(server.keep), timeout_seconds: server.timeoutSeconds };
  return fetch(`${server.baseUrl.replace(/\/+$/, '')}/${route}`, {
    method: 'POST',
    headers,
    body: JSON.stringify(body),
    signal,
  });
}

async function failureReason(response) {
  try {
    const body = await response.clone().json();
    if (body && typeof body.error === 'string') return body.error;
  } catch (_) { /* not the server's own error body */ }
  return `HTTP ${response.status}`;
}

/// The detail of a download that ran out of time, from the server's own
/// answer or the page's timer. The server's `TIMED_OUT` in library.rs is
/// the same text: keep the two equal.
export const TIMED_OUT = 'timed out';

/// Runs the entries (`{ url, meta }`) through fetch with at most `parallel` in flight.
/// `onUpdate(index, state, detail)` reports each URL's progress
/// ('downloading' | 'on the server' | 'processing' | 'failed') and `onDocument(index,
/// text)` hands over each finished document; it may be async, and a
/// throw from it marks that URL failed. Direct fetch only: a site that
/// refuses cross-origin reads fails with the browser's own error.
export async function runDownloadJob(entries, { parallel, timeoutSeconds, maxLineChars, signal, onUpdate, onDocument, server = null }) {
  let next = 0;
  const worker = async () => {
    while (next < entries.length && !signal.aborted) {
      const index = next;
      next += 1;
      const url = entries[index].url;
      const controller = new AbortController();
      const stop = () => controller.abort();
      signal.addEventListener('abort', stop);
      const timer = timeoutSeconds > 0 ? setTimeout(stop, timeoutSeconds * 1000) : null;
      try {
        if (!url) throw new Error('missing url');
        onUpdate(index, server && server.prepare ? 'on the server' : 'downloading');
        const response = server
          ? await fetchThroughServer({ ...server, timeoutSeconds }, url, maxLineChars, controller.signal)
          : await fetch(url, { signal: controller.signal });
        if (!response.ok) throw new Error(await failureReason(response));
        let text;
        if (server && server.prepare) {
          text = await response.text();
        } else {
          const bytes = new Uint8Array(await response.arrayBuffer());
          onUpdate(index, 'processing');
          text = await bytesToPlainText(bytes, {
            contentType: response.headers.get('content-type') || '',
            name: url,
            maxLineChars,
          });
        }
        await onDocument(index, text);
      } catch (error) {
        let reason = error && error.message ? error.message : String(error);
        if (signal.aborted) reason = 'cancelled';
        else if (error && error.name === 'AbortError') reason = TIMED_OUT;
        else if (error instanceof TypeError) reason = 'blocked or unreachable';
        onUpdate(index, 'failed', reason);
      } finally {
        if (timer) clearTimeout(timer);
        signal.removeEventListener('abort', stop);
      }
    }
  };
  await Promise.all(Array.from({ length: Math.max(1, parallel | 0) }, worker));
}
