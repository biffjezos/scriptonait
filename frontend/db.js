// IndexedDB storage for the sources you add.
//
// Every operation goes through `withStore`, which exists because of a
// specific bug: the previous version resolved a promise *to an object
// store* and then issued the request after awaiting it.
//
//     const store = await tx('sources', 'readwrite');   // don't
//     await wrapRequest(store.add(record));
//
// An IndexedDB transaction commits as soon as control returns to the
// event loop with no request outstanding. Awaiting in between sometimes
// leaves the transaction alive (if the microtask happens to drain inside
// the same task) and sometimes doesn't — so `add` would silently do
// nothing, or throw TransactionInactiveError, or hang the caller's
// promise forever. That is why adding thirty files stored some of them,
// displayed one, and needed a page reload to show the rest.
//
// So: open the database first, then create the transaction and issue the
// request in the same synchronous block, and resolve when the
// transaction completes.

import { validateSettings } from './settings-schema.js';

const DB_NAME = 'scriptonait-llm';
// Version 4 added the library store: named whole-project snapshots kept
// in the browser, so switching between several trained models doesn't
// need a round trip through the filesystem.
const DB_VERSION = 4;
const SOURCES_STORE = 'sources';
const MODELS_STORE = 'models';
const SETTINGS_STORE = 'settings';
const HISTORY_STORE = 'history';
const LIBRARY_STORE = 'library';

let dbPromise = null;

function openDb() {
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(SOURCES_STORE)) {
        db.createObjectStore(SOURCES_STORE, { keyPath: 'id' });
      }
      // Holds the trained model between visits. A training run is hours
      // of the user's GPU; keeping it only in the tab meant a reload
      // threw all of it away, silently.
      if (!db.objectStoreNames.contains(MODELS_STORE)) {
        db.createObjectStore(MODELS_STORE, { keyPath: 'id' });
      }
      // What this machine measured about itself. Nothing here is a
      // preference; it is all the result of a timed run on this GPU.
      if (!db.objectStoreNames.contains(SETTINGS_STORE)) {
        db.createObjectStore(SETTINGS_STORE, { keyPath: 'id' });
      }
      // Every measurement a run takes, kept. A training run is hours of
      // numbers that scroll past once; without them the only record of
      // what a setting did is somebody's memory of a console line.
      if (!db.objectStoreNames.contains(HISTORY_STORE)) {
        const store = db.createObjectStore(HISTORY_STORE, { keyPath: 'id' });
        store.createIndex('runId', 'runId', { unique: false });
      }
      // Named snapshots of a whole project — see the module below for
      // what a record holds.
      if (!db.objectStoreNames.contains(LIBRARY_STORE)) {
        db.createObjectStore(LIBRARY_STORE, { keyPath: 'id' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error('could not open the database'));
    req.onblocked = () =>
      reject(new Error('the database is blocked by another tab — close it and reload'));
  });
  return dbPromise;
}

/// A failed write says what failed, not just a name: a full origin quota
/// reports how much the browser holds against what it allows, so the cause is visible.
export async function describeStorageError(error, where = '') {
  const name = (error && error.name) || 'Error';
  const message = (error && error.message) || '';
  if (name !== 'QuotaExceededError') return error instanceof Error && message ? error : new Error(message || name);
  const mb = (bytes) => `${Math.round(bytes / 1048576).toLocaleString()} MB`;
  let usage = '';
  try {
    const { usage: used, quota } = await navigator.storage.estimate();
    usage = ` — ${mb(used)} used of ${mb(quota)}`;
  } catch { /* the estimate is a bonus */ }
  return new Error(`${where ? `${where}: ` : ''}browser storage is full${usage}`);
}

/// Run `work(store)` inside one transaction and resolve with whatever
/// the request it returns produced.
///
/// `work` must be synchronous and must issue its request immediately —
/// that's the whole point (see the header).
///
/// Resolution is on the request's own success, not on the transaction
/// commit. Committing is the browser's business and can lag; waiting for
/// it makes every caller wait on storage flush, and in at least one
/// environment (headless Chrome under virtual time) `oncomplete` never
/// arrives at all. A failed commit still rejects, via `onabort`/`onerror`
/// below — it just does so after the caller has moved on, which for a
/// list of pasted scripts is the right trade.
function withStore(storeName, mode, work) {
  return openDb().then(
    (db) =>
      new Promise((resolve, reject) => {
        let transaction;
        try {
          transaction = db.transaction(storeName, mode);
        } catch (error) {
          reject(error);
          return;
        }
        const store = transaction.objectStore(storeName);
        let result;
        try {
          const request = work(store);
          if (request) {
            request.onsuccess = () => {
              result = request.result;
              resolve(result);
            };
            request.onerror = () => reject(request.error);
          }
        } catch (error) {
          reject(error);
          return;
        }
        // Only reached when `work` issued no request at all.
        transaction.oncomplete = () => resolve(result);
        transaction.onerror = () => reject(transaction.error);
        transaction.onabort = () =>
          reject(transaction.error || new Error('the database transaction was aborted'));
      }),
  ).catch(async (error) => { throw await describeStorageError(error, `store ${storeName}`); });
}

// --- Sources -----------------------------------------------------------
// A source: { id, title, kind: 'file'|'paste', rawText, sourceUrl, tags,
//             createdAt, updatedAt, timesSampled, windowProgress }
//
// `timesSampled` and `windowProgress` (`{epoch, cursor}`, how far this
// source has gotten through its own pass over its training windows — see
// worker.js's `window-progress` command) are periodically pulled from the
// wasm corpus and written back (see `updateSourceStats`); absent on a
// source added before they existed, which callers treat the same as 0 /
// no progress yet.
//
// `kind: 'url'` no longer gets created (URL fetch was removed), but a
// record written by an older version can still carry it, and `sourceUrl`
// stays in the shape so those records still load.
//
// Genre/tone tagging is gone: the model takes a real instruction (form,
// length, subject, what to echo) parsed from the prompt itself, which is
// what those tags were a crude stand-in for. `tags` stays in the record
// shape so databases written by the old version still load.

/// Store a record the caller already built, id and all.
///
/// The caller owns the id because the caller owns the list: the page
/// keeps its sources in memory and shows them immediately, and this is
/// only how they survive a reload. If this minted its own id the two
/// copies would disagree about what to remove.
export async function putSource(record) {
  await withStore(SOURCES_STORE, 'readwrite', (store) => store.put(record));
  return record;
}

export async function deleteSource(id) {
  await withStore(SOURCES_STORE, 'readwrite', (store) => store.delete(id));
}

export async function listSources() {
  const all = (await withStore(SOURCES_STORE, 'readonly', (store) => store.getAll())) || [];
  return all.sort((a, b) => a.createdAt - b.createdAt);
}

export async function getSource(id) {
  return withStore(SOURCES_STORE, 'readonly', (store) => store.get(id));
}

/// Replace every stored source with `list`, id and all — a project
/// import's job, not an edit to any one source. One request per record
/// (see the module header on why `withStore` only ever issues one).
export async function replaceAllSources(list) {
  const existing = await listSources();
  for (const record of existing) {
    await withStore(SOURCES_STORE, 'readwrite', (store) => store.delete(record.id));
  }
  for (const record of list) {
    await withStore(SOURCES_STORE, 'readwrite', (store) => store.put(record));
  }
}

/// How many training windows have been drawn from this source, and how
/// far it's gotten through its own pass over them (`windowProgress:
/// {epoch, cursor}`, see worker.js's `window-progress` command) — both as
/// of the last time they were pulled from the wasm corpus and written
/// back. Doesn't touch `updatedAt`, since this isn't an edit to the
/// source itself. Missing on a source added before these fields existed;
/// callers treat that the same as 0 / no progress yet.
export async function updateSourceStats(id, changes) {
  const existing = await getSource(id);
  if (!existing) return;
  await withStore(SOURCES_STORE, 'readwrite', (store) =>
    store.put({ ...existing, ...changes }));
}

// --- The trained model -------------------------------------------------
//
// One record, always under the same key: the checkpoint bytes plus what
// the page needs to describe it before loading. A checkpoint carries its
// own tokenizer and shape, so nothing else has to be stored beside it.

const CURRENT_MODEL = 'current';

export async function putModel({
  bytes, step, params, optimizer = null, optimizerModel = null, serverModel = null,
}) {
  // The optimizer's moment buffers ride along with the weights: a model
  // restored without them resumes with Adam's momentum reset, and the
  // loss jumps at every visit.
  //
  // `serverModel` marks weights of a model built and trained on the server:
  // { loadsHere } says whether this browser has loaded them once. Until it
  // has, a visit does not load them, so a model too large for the browser
  // cannot crash every page load.
  if (!bytes || !(bytes.byteLength > 0)) throw new Error('the checkpoint is empty — nothing was saved');
  // Stored as Blobs: IndexedDB keeps a Blob by reference, while a single
  // ArrayBuffer value is capped (about 128 MB in Chrome).
  const record = {
    id: CURRENT_MODEL, bytes: new Blob([bytes]), step, params,
    optimizer: optimizer ? new Blob([optimizer]) : null,
    // The weights `optimizer` was exported with, when they are not `bytes`.
    optimizerModel: optimizerModel ? new Blob([optimizerModel]) : null, serverModel, savedAt: Date.now(),
  };
  try {
    await withStore(MODELS_STORE, 'readwrite', (store) => store.put(record));
  } catch (error) {
    const megabytes = Math.round((bytes.byteLength + ((optimizer && optimizer.byteLength) || 0)) / 1048576);
    throw new Error(`saving the ${megabytes.toLocaleString()} MB model failed — ${error.message}`);
  }
  return { ...record, bytes, optimizer, optimizerModel };
}

/// Updates the stored server-built model's load record: `tried` before a
/// load is attempted, `loadsHere` once it succeeded.
export async function markServerModel(change) {
  const record = await withStore(MODELS_STORE, 'readonly', (store) => store.get(CURRENT_MODEL));
  if (!record || !record.serverModel) return;
  record.serverModel = { ...record.serverModel, ...change };
  await withStore(MODELS_STORE, 'readwrite', (store) => store.put(record));
}

export async function getModel() {
  const record = await withStore(MODELS_STORE, 'readonly', (store) => store.get(CURRENT_MODEL));
  if (!record) return record;
  const read = async (blob) => (blob instanceof Blob ? new Uint8Array(await blob.arrayBuffer()) : blob);
  return {
    ...record, bytes: await read(record.bytes), optimizer: await read(record.optimizer),
    optimizerModel: await read(record.optimizerModel),
  };
}

/// The stored model record. A New Project's job: leaving it behind means
/// a reload could restore a model from a project that's gone.
export async function clearModels() {
  await withStore(MODELS_STORE, 'readwrite', (store) => store.clear());
}

// --- The model library ---------------------------------------------------
//
// Named snapshots of a whole project — the same .snp bytes Export Project
// and Branch already build, kept here instead of (or as well as) on disk.
// This is what lets several trained models — Branch's own use case, run
// more than once from one seed to get a specialist model per corpus —
// stay a click apart instead of a file picker apart.
//
// A record: { id, name, step, params, savedAt, blob }. `step`/`params`
// ride along unpacked, the same reason `putModel` carries them alongside
// `bytes`: showing a library list shouldn't mean opening every entry's
// project header first. `blob` is the `Blob` project.buildProjectFile
// already returns — IndexedDB stores a Blob by reference until something
// actually reads its bytes, so listing entries stays cheap regardless of
// how large the checkpoints inside them are.

export async function putLibraryEntry(record) {
  await withStore(LIBRARY_STORE, 'readwrite', (store) => store.put(record));
  return record;
}

export async function listLibrary() {
  const all = (await withStore(LIBRARY_STORE, 'readonly', (store) => store.getAll())) || [];
  return all.sort((a, b) => b.savedAt - a.savedAt);
}

export async function getLibraryEntry(id) {
  return withStore(LIBRARY_STORE, 'readonly', (store) => store.get(id));
}

export async function deleteLibraryEntry(id) {
  await withStore(LIBRARY_STORE, 'readwrite', (store) => store.delete(id));
}

// --- The machine profile -----------------------------------------------
//
// One record per adapter the browser has handed this page. Keyed by the
// adapter's own name and backend rather than by a single 'machine' key,
// because the same profile is meaningless on a laptop that has both an
// integrated and a discrete GPU and gives the page whichever one it
// feels like.

function machineKey({ adapter, backend }) {
  return `machine:${backend || '?'}:${adapter || 'unknown'}`;
}

export async function putMachineProfile(profile) {
  const record = { ...profile, id: machineKey(profile), savedAt: Date.now() };
  await withStore(SETTINGS_STORE, 'readwrite', (store) => store.put(record));
  return record;
}

export async function getMachineProfile(device) {
  return withStore(SETTINGS_STORE, 'readonly', (store) => store.get(machineKey(device)));
}

// --- Benchmark results ---------------------------------------------------
//
// What the Benchmark tab last measured, one record per target ('here' or
// the server's adapter). Like the machine profile these describe hardware,
// so they stay on this machine and are not part of a project file.

export async function putBenchmark(target, rows) {
  const record = { id: `bench:${target}`, rows, savedAt: Date.now() };
  await withStore(SETTINGS_STORE, 'readwrite', (store) => store.put(record));
  return record;
}

export async function getBenchmark(target) {
  const record = await withStore(SETTINGS_STORE, 'readonly', (store) => store.get(`bench:${target}`));
  return record ? record.rows : null;
}

export async function deleteMachineProfile(device) {
  await withStore(SETTINGS_STORE, 'readwrite', (store) => store.delete(machineKey(device)));
}

// --- App settings --------------------------------------------------------
//
// One fixed-id record, `settings`, in the same store the machine profile
// lives in: every control's value and every piece of state the app is in.
// One save, one load; nothing else writes a setting.

const SETTINGS = 'settings';
const AUTOSAVE_FILE_HANDLE = 'autosave-file-handle';

/// The `FileSystemFileHandle` the "Choose…" picker returned — not the
/// name, the live handle, so autosave-to-file survives a reload without
/// asking again. IndexedDB structured-clones a handle just fine; nothing
/// else can carry it. Left out of the exported .snp for the same reason
/// it's browser-local to begin with: a handle from `showSaveFilePicker`
/// only ever means anything on the machine and origin that granted it —
/// there is no bytes-on-disk form of "write access to this exact file"
/// that a project opened somewhere else could use. What the project file
/// does carry is the settings record below, which
/// is the part that travels.
export async function putAutosaveFileHandle(handle) {
  await withStore(SETTINGS_STORE, 'readwrite', (store) =>
    store.put({ id: AUTOSAVE_FILE_HANDLE, handle, savedAt: Date.now() }));
}

export async function getAutosaveFileHandle() {
  const record = await withStore(SETTINGS_STORE, 'readonly', (store) => store.get(AUTOSAVE_FILE_HANDLE));
  return (record && record.handle) || null;
}

const AUTOSAVE_DIR_HANDLE = 'autosave-dir-handle';

/// The `FileSystemDirectoryHandle` Add mode writes step-suffixed files
/// into — the directory counterpart of `putAutosaveFileHandle`, stored
/// under its own key so switching between Overwrite and Add doesn't
/// make either mode forget the handle it was given. Same rationale for
/// staying out of the exported .snp: a directory grant only ever means
/// anything on the machine and origin that granted it.
export async function putAutosaveDirectoryHandle(handle) {
  await withStore(SETTINGS_STORE, 'readwrite', (store) =>
    store.put({ id: AUTOSAVE_DIR_HANDLE, handle, savedAt: Date.now() }));
}

export async function getAutosaveDirectoryHandle() {
  const record = await withStore(SETTINGS_STORE, 'readonly', (store) => store.get(AUTOSAVE_DIR_HANDLE));
  return (record && record.handle) || null;
}

/// `{ controls, state }`. `controls` maps a control's id to its value (its
/// `checked` for a checkbox or radio); `state` holds what the app is in
/// that no control shows (the plan's stage start, the auto-save file name,
/// the remote run being followed).
const EMPTY_SETTINGS = () => ({ controls: {}, state: {} });

function settingsOf(record) {
  return record ? { controls: record.controls || {}, state: record.state || {} } : EMPTY_SETTINGS();
}

export async function getSettings() {
  return settingsOf(await withStore(SETTINGS_STORE, 'readonly', (store) => store.get(SETTINGS)));
}

let settingsWrites = Promise.resolve();

/// Merges `controls` and `state` into the stored record in one
/// transaction. Writes run one after another, so two changes made in the
/// same moment never overwrite each other. A `state` value of `undefined`
/// removes that key.
export function patchSettings({ controls = {}, state = {} }) {
  try {
    const kept = Object.fromEntries(Object.entries(state).filter(([, value]) => value !== undefined));
    validateSettings({ controls, state: kept });
  } catch (error) {
    return Promise.reject(new Error(`${error.message}, so it is not saved`));
  }
  const write = settingsWrites.then(() => openDb().then((db) => new Promise((resolve, reject) => {
    const transaction = db.transaction(SETTINGS_STORE, 'readwrite');
    const store = transaction.objectStore(SETTINGS_STORE);
    const read = store.get(SETTINGS);
    read.onsuccess = () => {
      const current = settingsOf(read.result);
      const next = { controls: { ...current.controls, ...controls }, state: { ...current.state, ...state } };
      for (const key of Object.keys(next.state)) if (next.state[key] === undefined) delete next.state[key];
      store.put({ id: SETTINGS, ...next, savedAt: Date.now() });
    };
    transaction.oncomplete = () => resolve();
    transaction.onerror = () => reject(transaction.error);
    transaction.onabort = () => reject(transaction.error || new Error('the database transaction was aborted'));
  }))).catch(async (error) => { throw await describeStorageError(error, `store ${SETTINGS_STORE}`); });
  settingsWrites = write.catch(() => {});
  return write;
}

/// Replaces the whole record: a project import's job.
export async function replaceSettings(settings) {
  const next = settingsOf(settings);
  try {
    validateSettings(next);
  } catch (error) {
    throw new Error(`${error.message}, so it is not saved`);
  }
  await settingsWrites;
  await withStore(SETTINGS_STORE, 'readwrite', (store) =>
    store.put({ id: SETTINGS, ...next, savedAt: Date.now() }));
}

// --- Run history -------------------------------------------------------
//
// One record per measurement, plus one per event worth remembering (a
// run starting, a learning-rate cut, a corpus change). Rows are keyed
// so that a plain `getAll` comes back in order: run id, then a
// zero-padded step, then a counter for records that share a step.
//
// This is the thing that makes a training run reviewable. Everything
// else on the page shows the present moment; a run is six hours long and
// the question is almost always "what did it do between then and now".

let historySequence = 0;

function historyKey(runId, step) {
  historySequence = (historySequence + 1) % 1000;
  const paddedStep = String(Math.max(0, Math.round(step))).padStart(10, '0');
  const paddedSeq = String(historySequence).padStart(3, '0');
  return `${runId}:${paddedStep}:${paddedSeq}`;
}

export async function appendHistory(record) {
  const stored = { ...record, id: historyKey(record.runId, record.step || 0) };
  await withStore(HISTORY_STORE, 'readwrite', (store) => store.put(stored));
  return stored;
}

/// Every record, oldest first. The store is keyed to sort this way, so
/// no sort is needed and none is done — a run of 50,000 steps writes a
/// few hundred rows, and reading them all is the point.
export async function listHistory() {
  return (await withStore(HISTORY_STORE, 'readonly', (store) => store.getAll())) || [];
}

export async function clearHistory() {
  await withStore(HISTORY_STORE, 'readwrite', (store) => store.clear());
}

/// Replace the whole run history with `rows` — a project import's job.
/// Rows keep the ids they were exported with, so ordering (run id, then
/// zero-padded step) survives the round trip untouched. A row exported
/// without one (a project file saved before the in-memory copy backfilled
/// it from appendHistory's return value) gets a fresh id here rather than
/// failing the whole import — the store's keyPath requires one on every
/// put, and a project file otherwise intact shouldn't be unrecoverable
/// over rows whose only fault is a missing id.
export async function replaceAllHistory(rows) {
  await clearHistory();
  for (const row of rows) {
    const stored = row.id ? row : { ...row, id: historyKey(row.runId || 'imported', row.step || 0) };
    await withStore(HISTORY_STORE, 'readwrite', (store) => store.put(stored));
  }
}
