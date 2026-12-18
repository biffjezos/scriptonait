// Turning documents into plain training text, and running URL-list
// download jobs.
//
// Everything here runs in the page: fetch, type detection, extraction.
// Nothing is sent anywhere but the URLs the user listed. Web pages and
// PDFs are read by Rust (crates/doc-extract), built by the deploy
// workflow and run in a worker of their own.

// --- URL-list documents -------------------------------------------------

const indentOf = (line) => line.length - line.trimStart().length;
const isBlank = (line) => line.trim() === '' || line.trim().startsWith('#');
const URL_START = /^[A-Za-z][A-Za-z0-9+.-]*:\/\//;
const KEY_LINE = /^([A-Za-z0-9_-]+):(?:[ \t]+(.*))?$/;

function scalar(text) {
  const t = text.trim();
  if (t.length >= 2 && (t[0] === '"' || t[0] === "'") && t[t.length - 1] === t[0]) {
    if (t[0] === '"') {
      try {
        return JSON.parse(t);
      } catch {
        return t.slice(1, -1);
      }
    }
    return t.slice(1, -1).replace(/''/g, "'");
  }
  return t.replace(/\s+#.*$/, '');
}

function inlineList(text) {
  return text
    .trim()
    .slice(1, -1)
    .split(',')
    .map(scalar)
    .filter((item) => item !== '');
}

function blockScalar(style, lines, start, keyIndent) {
  const body = [];
  let i = start;
  while (i < lines.length && (lines[i].trim() === '' || indentOf(lines[i]) > keyIndent)) {
    body.push(lines[i]);
    i += 1;
  }
  while (body.length && body[body.length - 1].trim() === '') body.pop();
  const base = Math.min(...body.filter((l) => l.trim()).map(indentOf), Infinity);
  const text = body.map((l) => (l.trim() ? l.slice(base) : ''));
  if (style[0] === '|') return [text.join('\n'), i];
  const paragraphs = text.join('\n').split(/\n[ ]*\n/);
  return [paragraphs.map((p) => p.replace(/\s*\n\s*/g, ' ').trim()).join('\n'), i];
}

/// Value of `key: rest` found at `lines[at]`; returns [value, nextIndex].
function parseValue(rest, lines, at, keyIndent) {
  const text = (rest || '').trim();
  if (text[0] === '|' || text[0] === '>') return blockScalar(text, lines, at + 1, keyIndent);
  if (text !== '') return [text[0] === '[' ? inlineList(text) : scalar(text), at + 1];
  let end = at + 1;
  while (
    end < lines.length &&
    (isBlank(lines[end]) ||
      indentOf(lines[end]) > keyIndent ||
      (indentOf(lines[end]) === keyIndent && lines[end].trim().startsWith('-')))
  ) {
    end += 1;
  }
  const block = lines.slice(at + 1, end);
  if (block.every(isBlank)) return ['', end];
  return [parseBlock(block), end];
}

/// A small, dependency-free reader for the YAML a URL list uses:
/// maps, lists of maps or strings, quoted and plain scalars, inline
/// lists, and | / > block scalars. Nothing else.
function parseBlock(lines) {
  const first = lines.find((l) => !isBlank(l));
  if (first === undefined) return {};
  const base = indentOf(first);
  if (first.trim().startsWith('-')) {
    const list = [];
    let i = 0;
    while (i < lines.length) {
      if (isBlank(lines[i])) {
        i += 1;
        continue;
      }
      const content = lines[i].trim().replace(/^-[ \t]*/, '');
      let end = i + 1;
      while (end < lines.length && (isBlank(lines[end]) || indentOf(lines[end]) > base)) end += 1;
      if (KEY_LINE.test(content) && !URL_START.test(content)) {
        const pad = ' '.repeat(base + 2);
        list.push(parseBlock([pad + content, ...lines.slice(i + 1, end)]));
      } else {
        list.push(scalar(content));
      }
      i = end;
    }
    return list;
  }
  const map = {};
  let i = 0;
  while (i < lines.length) {
    if (isBlank(lines[i])) {
      i += 1;
      continue;
    }
    const m = KEY_LINE.exec(lines[i].trim());
    if (!m || indentOf(lines[i]) !== base) {
      i += 1;
      continue;
    }
    const [value, next] = parseValue(m[2], lines, i, base);
    map[m[1].toLowerCase()] = value;
    i = next;
  }
  return map;
}

const META_FIELDS = ['title', 'description', 'author', 'date', 'language'];

function toMeta(raw) {
  const meta = {};
  for (const field of META_FIELDS) {
    if (typeof raw[field] === 'string' && raw[field].trim()) meta[field] = raw[field].trim();
  }
  const tags = raw.tags ?? raw.category;
  const list = Array.isArray(tags) ? tags : typeof tags === 'string' ? tags.split(',') : [];
  const cleaned = list.map((t) => String(t).trim()).filter(Boolean);
  if (cleaned.length) meta.tags = cleaned;
  const weight = Number(raw.weight);
  if (raw.weight !== undefined && raw.weight !== '' && Number.isFinite(weight) && weight >= 0) meta.weight = weight;
  return meta;
}

/// A document that starts with a `---` frontmatter block containing
/// `type: url-list` is a download job, not training text. Entries come
/// from a `sources:` list in the header (each with a `url` and any of
/// title, description, author, date, language, tags) and from plain URL
/// lines in the body; blank lines and `#` lines are skipped.
///
/// Returns `[{ url, meta }]`, or null when the text is not a URL-list
/// document. An entry with no `url` comes back with an empty one.
export function parseUrlList(text) {
  const match = /^\uFEFF?---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/.exec(text);
  if (!match) return null;
  const header = parseBlock(match[1].split(/\r?\n/));
  if (typeof header.type !== 'string' || header.type.toLowerCase() !== 'url-list') return null;
  const entries = [];
  const seen = new Set();
  const add = (url, meta) => {
    if (url && seen.has(url)) return;
    if (url) seen.add(url);
    entries.push({ url, meta });
  };
  const listed = Array.isArray(header.sources) ? header.sources : [];
  for (const item of listed) {
    if (typeof item === 'string') add(item, {});
    else if (item && typeof item === 'object') add(typeof item.url === 'string' ? item.url : '', toMeta(item));
  }
  for (const raw of text.slice(match[0].length).split(/\r?\n/)) {
    const line = raw.trim();
    if (line && !line.startsWith('#')) add(line, {});
  }
  return entries;
}

// --- Saved documents ------------------------------------------------------

const quote = (value) => JSON.stringify(String(value));

/// One source as a saved document: a frontmatter block (`type: document`,
/// the source url, title, kind, metadata and the body's length) followed
/// by the stored text. The length lets several documents share one file
/// without the text ever being mistaken for a header.
export function formatDocument(source) {
  const meta = source.meta || {};
  const lines = ['---', 'type: document'];
  if (source.sourceUrl) lines.push(`url: ${quote(source.sourceUrl)}`);
  lines.push(`title: ${quote(source.title)}`, `kind: ${quote(source.kind)}`);
  for (const field of ['description', 'author', 'date', 'language']) {
    if (meta[field]) lines.push(`${field}: ${quote(meta[field])}`);
  }
  if (typeof meta.weight === 'number') lines.push(`weight: ${meta.weight}`);
  if (Array.isArray(meta.tags) && meta.tags.length) {
    lines.push('tags:', ...meta.tags.map((t) => `  - ${quote(t)}`));
  }
  const text = source.rawText || '';
  lines.push(`length: ${text.length}`, '---');
  return `${lines.join('\n')}\n${text}\n`;
}

/// Every saved document in `text` (one file's worth, a bundle included)
/// as `[{ title, kind, url, meta, text }]`, or null when the text does
/// not open with a `type: document` header.
export function parseDocuments(text) {
  const opener = /\uFEFF?---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/y;
  const documents = [];
  let at = 0;
  for (;;) {
    while (at < text.length && /\s/.test(text[at])) at += 1;
    if (at >= text.length) break;
    opener.lastIndex = at;
    const match = opener.exec(text);
    if (!match) break;
    const header = parseBlock(match[1].split(/\r?\n/));
    if (typeof header.type !== 'string' || header.type.toLowerCase() !== 'document') break;
    const start = match.index + match[0].length;
    const length = Number(header.length);
    const hasLength = Number.isInteger(length) && length >= 0;
    const end = hasLength ? Math.min(text.length, start + length) : text.length;
    let body = text.slice(start, end);
    if (!hasLength) body = body.replace(/\r?\n$/, '');
    const meta = toMeta(header);
    // The title is the document's own name; it is metadata only for a
    // download whose list gave it one (the title then differs from the url).
    if (meta.title && (!header.url || meta.title === header.url)) delete meta.title;
    documents.push({
      title: typeof header.title === 'string' && header.title ? header.title : '',
      kind: typeof header.kind === 'string' && header.kind ? header.kind : '',
      url: typeof header.url === 'string' ? header.url : '',
      meta,
      text: body,
    });
    at = end;
  }
  return documents.length ? documents : null;
}

// --- Type detection -----------------------------------------------------

function startsWithBytes(bytes, text) {
  if (bytes.length < text.length) return false;
  for (let i = 0; i < text.length; i += 1) {
    if (bytes[i] !== text.charCodeAt(i)) return false;
  }
  return true;
}

/// 'pdf' | 'html' | 'text' | null (not a document this can read).
/// The bytes decide first, the declared type and name second: servers
/// routinely label PDFs and pages as octet-stream.
export function detectType(bytes, contentType, name) {
  const declared = (contentType || '').split(';')[0].trim().toLowerCase();
  if (startsWithBytes(bytes, '%PDF-') || declared === 'application/pdf') return 'pdf';
  const head = new TextDecoder('utf-8').decode(bytes.subarray(0, 2048)).trimStart().toLowerCase();
  const looksHtml = head.startsWith('<!doctype html') || head.startsWith('<html') || /<(head|body)[\s>]/.test(head);
  if (declared === 'text/html' || declared === 'application/xhtml+xml' || looksHtml) return 'html';
  const sample = bytes.subarray(0, 4096);
  for (let i = 0; i < sample.length; i += 1) {
    if (sample[i] === 0) return null;
  }
  if (declared === '' || declared === 'application/octet-stream') return 'text';
  if (declared.startsWith('text/') || declared === 'application/json' || declared === 'application/xml') {
    return 'text';
  }
  return null;
}

function decode(bytes, contentType) {
  const charset = /charset=([^;\s]+)/i.exec(contentType || '');
  try {
    return new TextDecoder(charset ? charset[1].replace(/["']/g, '') : 'utf-8').decode(bytes);
  } catch (error) {
    return new TextDecoder('utf-8').decode(bytes);
  }
}

// --- Extraction to plain text -------------------------------------------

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
    const { id, text, error, fatal } = event.data;
    const request = state.pending.get(id);
    if (!request) return;
    state.pending.delete(id);
    if (error === undefined) request.resolve(text);
    else request.reject(new Error(error));
    if (fatal) retireExtractor(new Error('the extractor crashed'));
  };
  worker.onerror = () => retireExtractor(new Error('the extractor could not start'));
  return state;
}

/// Runs `kind` ('html' cleans a page down to its main content, 'pdf'
/// reads a PDF's text) in the extractor worker.
function extract(kind, input) {
  return new Promise((resolve, reject) => {
    if (!extractor) extractor = startExtractor();
    const state = extractor;
    const id = state.next;
    state.next += 1;
    state.pending.set(id, { resolve, reject });
    // A copy, so the caller's bytes are not detached by the transfer.
    const payload = typeof input === 'string' ? input : input.slice();
    state.worker.postMessage({ id, kind, input: payload }, typeof input === 'string' ? [] : [payload.buffer]);
  });
}

/// Break `line` at spaces so no piece is longer than `width`; a single
/// word longer than that is left whole. `width` of 0 or less leaves the
/// text alone.
function wrapLine(line, width) {
  if (!(width > 0) || line.length <= width) return [line];
  const pieces = [];
  let current = '';
  for (const word of line.split(' ')) {
    if (current && current.length + 1 + word.length > width) {
      pieces.push(current);
      current = word;
    } else {
      current = current ? `${current} ${word}` : word;
    }
  }
  if (current) pieces.push(current);
  return pieces;
}

/// Paragraphs of single-spaced text, wrapped to `width` characters.
function paragraphsToText(text, width) {
  return text
    .replace(/\r\n?/g, '\n')
    .replace(/[ \t\f\v]+/g, ' ')
    .split(/\n[ ]*\n+/)
    .map((paragraph) => paragraph.replace(/\s+/g, ' ').trim())
    .filter(Boolean)
    .map((paragraph) => wrapLine(paragraph, width).join('\n'))
    .join('\n\n');
}

/// Plain text with no formatting, whatever the source was. HTML and PDF
/// are flattened to paragraphs; text keeps its own line structure and
/// only gets lines over `maxLineChars` broken.
export function bytesToPlainText(bytes, { contentType = '', name = '', maxLineChars = 0 } = {}) {
  const type = detectType(bytes, contentType, name);
  if (type === null) {
    throw new Error(`unsupported type${contentType ? ` (${contentType.split(';')[0].trim()})` : ''}`);
  }
  const done = (text) => {
    if (!text.trim()) throw new Error('no text found');
    return text;
  };
  if (type === 'pdf') {
    return extract('pdf', bytes).then((text) => done(paragraphsToText(text, maxLineChars)));
  }
  if (type === 'html') {
    const markup = decode(bytes, contentType);
    // The Rust extractor keeps only the page's main content. A page it
    // finds none in (or no extractor at all) is flattened whole instead.
    return extract('html', markup)
      .catch(() => markup)
      .then((content) => done(paragraphsToText(htmlToText(content), maxLineChars)));
  }
  const text = decode(bytes, contentType)
    .replace(/\r\n?/g, '\n')
    .split('\n')
    .flatMap((line) => wrapLine(line.replace(/[ \t]+$/, ''), maxLineChars))
    .join('\n');
  return Promise.resolve(done(text));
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
