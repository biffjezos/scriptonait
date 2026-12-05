// Turning documents into plain training text, and running URL-list
// download jobs.
//
// Everything here runs in the page: fetch, type detection, extraction.
// Nothing is sent anywhere but the URLs the user listed. PDF extraction
// uses pdf.js, vendored by the build (see deploy.yml) and loaded only
// when a PDF actually shows up.

// --- URL-list documents -------------------------------------------------

/// A document that starts with a `---` frontmatter block containing
/// `type: url-list` is a download job, not training text. The body is
/// one URL per line; blank lines and `#` lines are skipped.
///
/// Returns the URLs, or null when the text is not a URL-list document.
export function parseUrlList(text) {
  const match = /^﻿?---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/.exec(text);
  if (!match) return null;
  const fields = {};
  for (const line of match[1].split(/\r?\n/)) {
    const pair = /^\s*([A-Za-z0-9_-]+)\s*:\s*(.*?)\s*$/.exec(line);
    if (pair) fields[pair[1].toLowerCase()] = pair[2].replace(/^["']|["']$/g, '').toLowerCase();
  }
  if (fields.type !== 'url-list') return null;
  const urls = [];
  const seen = new Set();
  for (const raw of text.slice(match[0].length).split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    if (!seen.has(line)) {
      seen.add(line);
      urls.push(line);
    }
  }
  return urls;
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

let pdfjsPromise = null;
function loadPdfjs() {
  if (!pdfjsPromise) {
    pdfjsPromise = import('./vendor/pdfjs/pdf.mjs').then((lib) => {
      lib.GlobalWorkerOptions.workerSrc = new URL('./vendor/pdfjs/pdf.worker.mjs', import.meta.url).href;
      return lib;
    });
  }
  return pdfjsPromise;
}

async function pdfToText(bytes) {
  const lib = await loadPdfjs();
  const pdf = await lib.getDocument({ data: bytes.slice() }).promise;
  const pages = [];
  try {
    for (let n = 1; n <= pdf.numPages; n += 1) {
      const page = await pdf.getPage(n);
      const content = await page.getTextContent();
      let text = '';
      let lastY = null;
      for (const item of content.items) {
        if (typeof item.str !== 'string') continue;
        const y = item.transform[5];
        const size = item.height || 1;
        if (lastY !== null && text) {
          const gap = Math.abs(lastY - y);
          if (gap > size * 1.8) text += '\n\n';
          else if (gap > size * 0.3 && !/\s$/.test(text)) text += ' ';
        }
        text += item.str;
        if (item.str.length > 0 || item.hasEOL) lastY = y;
        if (item.hasEOL && !/\s$/.test(text)) text += ' ';
      }
      pages.push(text);
      page.cleanup();
    }
  } finally {
    await pdf.destroy();
  }
  return pages.join('\n\n');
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
    return pdfToText(bytes).then((text) => done(paragraphsToText(text, maxLineChars)));
  }
  if (type === 'html') {
    return Promise.resolve(done(paragraphsToText(htmlToText(decode(bytes, contentType)), maxLineChars)));
  }
  const text = decode(bytes, contentType)
    .replace(/\r\n?/g, '\n')
    .split('\n')
    .flatMap((line) => wrapLine(line.replace(/[ \t]+$/, ''), maxLineChars))
    .join('\n');
  return Promise.resolve(done(text));
}

// --- Download jobs ------------------------------------------------------

/// Runs the URLs through fetch with at most `parallel` in flight.
/// `onUpdate(index, state, detail)` reports each URL's progress
/// ('downloading' | 'processing' | 'failed') and `onDocument(index,
/// text)` hands over each finished document; it may be async, and a
/// throw from it marks that URL failed. Direct fetch only: a site that
/// refuses cross-origin reads fails with the browser's own error.
export async function runDownloadJob(urls, { parallel, timeoutSeconds, maxLineChars, signal, onUpdate, onDocument }) {
  let next = 0;
  const worker = async () => {
    while (next < urls.length && !signal.aborted) {
      const index = next;
      next += 1;
      const url = urls[index];
      const controller = new AbortController();
      const stop = () => controller.abort();
      signal.addEventListener('abort', stop);
      const timer = timeoutSeconds > 0 ? setTimeout(stop, timeoutSeconds * 1000) : null;
      try {
        onUpdate(index, 'downloading');
        const response = await fetch(url, { signal: controller.signal });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const bytes = new Uint8Array(await response.arrayBuffer());
        onUpdate(index, 'processing');
        const text = await bytesToPlainText(bytes, {
          contentType: response.headers.get('content-type') || '',
          name: url,
          maxLineChars,
        });
        await onDocument(index, text);
      } catch (error) {
        let reason = error && error.message ? error.message : String(error);
        if (signal.aborted) reason = 'cancelled';
        else if (error && error.name === 'AbortError') reason = 'timed out';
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
