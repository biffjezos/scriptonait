// A whole-project file: model + corpus + history + settings in one
// downloadable .snp. Both the explicit "Export Project" button and the
// Settings-tab auto-save-to-file feature write this same format, so a
// file left behind by either one is enough on its own to get back to
// where things were — not just the trained weights, stranded without
// the corpus and settings that were only ever in this browser.
//
// Custom container, no zip dependency — the same hand-rolled framing
// checkpoint.rs already uses, for the same reason: no build step, no new
// dependency for one file format.
//
//   bytes 0..4      magic "SNPJ"
//   bytes 4..8      u32 LE format version (3)
//   bytes 8..12     u32 LE JSON header length H
//   bytes 12..12+H  JSON header, UTF-8
//   bytes 12+H..    binary sections back to back (checkpoint, optimizer,
//                   then each source's text as UTF-8 — offsets in the
//                   header say which is where)
//
// History and settings are small enough as text to sit directly in the
// JSON header. The checkpoint, the optimizer and the sources' text are
// the large parts, and go in the binary tail: a corpus can be larger than
// the longest string the browser can make.

import { validateSettings as validateSettingRecord, MAX_SETTING_CHARS } from './settings-schema.js';

export { MAX_SETTING_CHARS };

const MAGIC = 'SNPJ';
const FORMAT_VERSION = 3;

/// The same check the stored record gets, worded for a file.
export function validateSettings(settings) {
  try {
    return validateSettingRecord(settings);
  } catch (error) {
    throw new Error(`the project file's ${error.message}`);
  }
}

/// `optimizerModelBytes` is the weights the optimizer's state was exported with,
/// when an autosave has newer ones in `checkpointBytes`.
///
/// `checkpointBytes`/`optimizerBytes` are ArrayBuffers, or null (no model
/// yet, or a model that has never been trained so there's no optimizer
/// state to carry). `sources`/`history` are the plain record arrays
/// db.js already stores; `settings` is
/// `{ controls, state }` (db.js `getSettings`); `parseProjectFile` checks it
/// with `validateSettings`.
export function buildProjectFile({
  checkpointBytes, optimizerBytes, optimizerModelBytes = null, sources, history, settings,
}) {
  // Export refuses what import would refuse.
  const checkedSettings = validateSettings(settings || { controls: {}, state: {} });
  const checkpointLen = checkpointBytes ? checkpointBytes.byteLength : 0;
  const optimizerLen = optimizerBytes ? optimizerBytes.byteLength : 0;
  const optimizerModelLen = optimizerModelBytes ? optimizerModelBytes.byteLength : 0;
  const encoder = new TextEncoder();
  const texts = [];
  let textOffset = checkpointLen + optimizerLen + optimizerModelLen;
  const headerSources = (sources || []).map((source) => {
    if (typeof source.rawText !== 'string') return source;
    const bytes = encoder.encode(source.rawText);
    const { rawText, ...rest } = source;
    texts.push(bytes);
    const section = { offset: textOffset, length: bytes.length };
    textOffset += bytes.length;
    return { ...rest, rawTextSection: section };
  });
  const header = {
    version: FORMAT_VERSION,
    exportedAt: Date.now(),
    checkpoint: checkpointBytes ? { offset: 0, length: checkpointLen } : null,
    optimizer: optimizerBytes ? { offset: checkpointLen, length: optimizerLen } : null,
    optimizerModel: optimizerModelBytes
      ? { offset: checkpointLen + optimizerLen, length: optimizerModelLen }
      : null,
    sources: headerSources,
    history: history || [],
    settings: checkedSettings,
  };
  const headerBytes = new TextEncoder().encode(JSON.stringify(header));
  const prefix = new Uint8Array(8);
  new DataView(prefix.buffer).setUint32(0, FORMAT_VERSION, true);
  new DataView(prefix.buffer).setUint32(4, headerBytes.length, true);

  const parts = [MAGIC, prefix, headerBytes];
  if (checkpointBytes) parts.push(checkpointBytes);
  if (optimizerBytes) parts.push(optimizerBytes);
  if (optimizerModelBytes) parts.push(optimizerModelBytes);
  parts.push(...texts);
  return new Blob(parts, { type: 'application/octet-stream' });
}

/// `bytes` is the ArrayBuffer of a whole .snp file. Returns
/// `{ header, checkpointBytes, optimizerBytes }` — the latter two are
/// standalone ArrayBuffers (copied out, not views into `bytes`), so each
/// can be handed to the worker as its own transferable independently of
/// the others.
export function parseProjectFile(bytes) {
  if (bytes.byteLength < 12) throw new Error('not a scriptonait project file (too short)');
  const magic = new TextDecoder().decode(new Uint8Array(bytes, 0, 4));
  if (magic !== MAGIC) throw new Error('not a scriptonait project file');
  const view = new DataView(bytes, 4, 8);
  const version = view.getUint32(0, true);
  if (version !== FORMAT_VERSION) {
    throw new Error(`project file format version ${version}, expected ${FORMAT_VERSION}`);
  }
  const headerLen = view.getUint32(4, true);
  const headerStart = 12;
  const headerBytes = new Uint8Array(bytes, headerStart, headerLen);
  const header = JSON.parse(new TextDecoder().decode(headerBytes));
  header.settings = validateSettings(header.settings);
  const body = headerStart + headerLen;
  const section = (info) =>
    info ? bytes.slice(body + info.offset, body + info.offset + info.length) : null;
  const decoder = new TextDecoder();
  header.sources = (header.sources || []).map((source) => {
    const { rawTextSection, ...rest } = source;
    if (!rawTextSection) return rest;
    const { offset, length } = rawTextSection;
    return { ...rest, rawText: decoder.decode(new Uint8Array(bytes, body + offset, length)) };
  });
  return {
    header,
    checkpointBytes: section(header.checkpoint),
    optimizerBytes: section(header.optimizer),
    optimizerModelBytes: section(header.optimizerModel),
  };
}
