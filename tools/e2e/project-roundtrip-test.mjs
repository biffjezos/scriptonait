// The project file: what goes in comes out, and only the current version opens.
//
//   node tools/e2e/project-roundtrip-test.mjs
//
// Prints one line per check; exit code 1 if any check fails.

import * as db from '../../frontend/db.js';
import { buildProjectFile, parseProjectFile, MAX_SETTING_CHARS } from '../../frontend/project.js';

let failures = 0;
const check = (name, ok, detail = '') => {
  if (!ok) failures += 1;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`);
};
const bytesOf = (...values) => new Uint8Array(values).buffer;
const read = async (blob) => parseProjectFile(await blob.arrayBuffer());

const sources = [
  { id: 'a', title: 'multi-byte', rawText: 'héllo ✓ 日本語'.repeat(500) },
  { id: 'b', title: 'plain', rawText: 'x' },
  { id: 'c', title: 'empty', rawText: '' },
];
const full = await read(buildProjectFile({
  checkpointBytes: bytesOf(1, 2, 3), optimizerBytes: bytesOf(9, 9), sources, history: [{ step: 1 }], settings: { controls: { k: 1, flag: true, name: 'x' }, state: { stageStartStep: 5 } },
}));
check('every source text comes back unchanged', sources.every((s, i) => full.header.sources[i].rawText === s.rawText));
check('source fields other than the text are kept', full.header.sources[0].title === 'multi-byte');
check('the checkpoint comes back', [...new Uint8Array(full.checkpointBytes)].join() === '1,2,3');
check('the optimizer comes back', [...new Uint8Array(full.optimizerBytes)].join() === '9,9');
check('no second model when the optimizer matches it', full.optimizerModelBytes === null);
const moved = await read(buildProjectFile({
  checkpointBytes: bytesOf(1, 2, 3), optimizerBytes: bytesOf(9, 9), optimizerModelBytes: bytesOf(4, 5),
  sources, history: [], settings: { controls: {}, state: {} },
}));
check('the optimizer\'s own model comes back', [...new Uint8Array(moved.optimizerModelBytes)].join() === '4,5');
check('the sources still read beside it', moved.header.sources[0].rawText === sources[0].rawText);
check('history and settings come back', full.header.history[0].step === 1 && full.header.settings.controls.k === 1 && full.header.settings.state.stageStartStep === 5);

const empty = await read(buildProjectFile({ checkpointBytes: null, optimizerBytes: null, sources: [], history: [], settings: { controls: {}, state: {} } }));
check('an empty project has no model and no sources', empty.checkpointBytes === null && empty.header.sources.length === 0);

const noText = await read(buildProjectFile({
  checkpointBytes: null, optimizerBytes: null, sources: [{ id: 'z', title: 'no text' }], history: [], settings: { controls: {}, state: {} },
}));
check('a source with no text stays without one', noText.header.sources[0].rawText === undefined);

const raw = new Uint8Array(await buildProjectFile({
  checkpointBytes: null, optimizerBytes: null, sources: [], history: [], settings: { controls: {}, state: {} },
}).arrayBuffer());
const refusedVersion = (version) => {
  const copy = new Uint8Array(raw);
  new DataView(copy.buffer).setUint32(4, version, true);
  try { parseProjectFile(copy.buffer); } catch (error) { return error; }
  return null;
};
check('version 1 is refused', /version 1/.test((refusedVersion(1) || {}).message || ''));
check('version 2 is refused', /version 2, expected 3/.test((refusedVersion(2) || {}).message || ''));

// A file written by hand, so the reader's own checks are tested and not only the writer's.
const forge = (version, settings) => {
  const header = new TextEncoder().encode(JSON.stringify({ settings, sources: [], history: [], checkpoint: null, optimizer: null }));
  const out = new Uint8Array(12 + header.length);
  out.set(new TextEncoder().encode('SNPJ'), 0);
  const view = new DataView(out.buffer);
  view.setUint32(4, version, true);
  view.setUint32(8, header.length, true);
  out.set(header, 12);
  return out.buffer;
};
const readRefuses = (settings) => {
  try { parseProjectFile(forge(3, settings)); } catch (error) { return error; }
  return null;
};
const state = { stageStartStep: 1 };
check('a real old version-2 file gets the version message', /version 2, expected 3/.test((() => {
  try { parseProjectFile(forge(2, { autosaveConfig: { enabled: true }, devicePreference: {} })); } catch (error) { return error.message; }
  return '';
})()));
check('a well-formed version-3 file reads', Boolean(parseProjectFile(forge(3, { controls: { a: 1 }, state }))));
check('controls as a string are refused', Boolean(readRefuses({ controls: 'abc', state })));
check('controls as an array are refused', Boolean(readRefuses({ controls: [1], state })));
check('controls as a number are refused', Boolean(readRefuses({ controls: 5, state })));
check('settings as a string are refused', Boolean(readRefuses('abc')));
check('settings of the old shape are refused', Boolean(readRefuses({ autosaveConfig: {} })));
check('an object-valued control is refused', Boolean(readRefuses({ controls: { a: {} }, state })));
check('a huge control value is refused on read', Boolean(readRefuses({ controls: { a: 'x'.repeat(MAX_SETTING_CHARS + 1) }, state })));
check('an unknown state key is refused on read', Boolean(readRefuses({ controls: {}, state: { evil: 1 } })));
check('a state value of the wrong type is refused on read', Boolean(readRefuses({ controls: {}, state: { stageStartStep: '5' } })));
check('an unknown settings entry is refused on read', Boolean(readRefuses({ controls: {}, state: {}, extra: 1 })));

const writeRefuses = (settings) => {
  try { buildProjectFile({ checkpointBytes: null, optimizerBytes: null, sources: [], history: [], settings }); } catch (error) { return error; }
  return null;
};
check('export refuses a 100001-character control', /control a is longer/.test((writeRefuses({ controls: { a: 'x'.repeat(MAX_SETTING_CHARS + 1) }, state }) || {}).message || ''));
check('export refuses a state key that import would refuse', /unknown key: newKey/.test((writeRefuses({ controls: {}, state: { newKey: 1 } }) || {}).message || ''));
check('export accepts a control of exactly the limit', writeRefuses({ controls: { a: 'x'.repeat(MAX_SETTING_CHARS) }, state }) === null);

// The stored record refuses what the file refuses, before it is written.
const dbRefuses = async (run) => { try { await run(); return null; } catch (error) { return error; } };
const long = 'x'.repeat(MAX_SETTING_CHARS + 1);
check('patch refuses a 100001-character control', /^control prompt-input is longer than 100000 characters, so it is not saved$/.test(((await dbRefuses(() => db.patchSettings({ controls: { 'prompt-input': long } }))) || {}).message || ''));
check('patch refuses an unknown state key', /unknown key: newKey, so it is not saved/.test(((await dbRefuses(() => db.patchSettings({ state: { newKey: 1 } }))) || {}).message || ''));
check('patch refuses a control that is not a string, number or boolean', Boolean(await dbRefuses(() => db.patchSettings({ controls: { a: { x: 1 } } }))));
check('replace refuses a 100001-character control', /control a is longer.*not saved/.test(((await dbRefuses(() => db.replaceSettings({ controls: { a: long }, state: {} }))) || {}).message || ''));
check('replace refuses an unknown state key', /unknown key: newKey/.test(((await dbRefuses(() => db.replaceSettings({ controls: {}, state: { newKey: 1 } }))) || {}).message || ''));

if (failures) { console.log(`\n${failures} check(s) failed`); process.exit(1); }
console.log('\nall checks passed');
