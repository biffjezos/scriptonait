// The project file: what goes in comes out, and only the current version opens.
//
//   node tools/e2e/project-roundtrip-test.mjs
//
// Prints one line per check; exit code 1 if any check fails.

import { buildProjectFile, parseProjectFile } from '../../frontend/project.js';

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
  checkpointBytes: bytesOf(1, 2, 3), optimizerBytes: bytesOf(9, 9), sources, history: [{ step: 1 }], settings: { k: 1 },
}));
check('every source text comes back unchanged', sources.every((s, i) => full.header.sources[i].rawText === s.rawText));
check('source fields other than the text are kept', full.header.sources[0].title === 'multi-byte');
check('the checkpoint comes back', [...new Uint8Array(full.checkpointBytes)].join() === '1,2,3');
check('the optimizer comes back', [...new Uint8Array(full.optimizerBytes)].join() === '9,9');
check('history and settings come back', full.header.history[0].step === 1 && full.header.settings.k === 1);

const empty = await read(buildProjectFile({ checkpointBytes: null, optimizerBytes: null, sources: [], history: [], settings: {} }));
check('an empty project has no model and no sources', empty.checkpointBytes === null && empty.header.sources.length === 0);

const noText = await read(buildProjectFile({
  checkpointBytes: null, optimizerBytes: null, sources: [{ id: 'z', title: 'no text' }], history: [], settings: {},
}));
check('a source with no text stays without one', noText.header.sources[0].rawText === undefined);

const raw = new Uint8Array(await buildProjectFile({
  checkpointBytes: null, optimizerBytes: null, sources: [], history: [], settings: {},
}).arrayBuffer());
new DataView(raw.buffer).setUint32(4, 1, true);
let refused = null;
try { parseProjectFile(raw.buffer); } catch (error) { refused = error; }
check('another version is refused', Boolean(refused && /version 1/.test(refused.message)));

if (failures) { console.log(`\n${failures} check(s) failed`); process.exit(1); }
console.log('\nall checks passed');
