// The machine check's rules, under plain Node: node tools/e2e/machine-test.mjs
import assert from 'node:assert/strict';
import { browserReport, cleanReport, migrateControls, options, populate, unreachableReport } from '../../frontend/machine.js';

const select = () => {
  const doc = { createElement: () => ({ value: '', disabled: false, textContent: '' }) };
  return { ownerDocument: doc, value: '', children: [], textContent: '', appendChild(c) { this.children.push(c); } };
};

const hardware = browserReport({ info: { description: 'GTX 1080' }, isFallbackAdapter: false });
assert.ok(options(hardware, 'train').find((o) => o.value === 'wgpu').supported);
assert.ok(!options(hardware, 'train').find((o) => o.value === 'cpu').supported, 'the CPU cannot train');
assert.ok(options(hardware, 'infer').find((o) => o.value === 'cpu').supported);

const none = browserReport(null);
const sel = select();
sel.value = 'wgpu';
assert.equal(populate(sel, options(none, 'infer')), 'cpu', 'no adapter: the choice moves to what is allowed');
assert.equal(sel.value, 'cpu');
assert.ok(sel.children.find((c) => c.value === 'wgpu').disabled);
assert.match(sel.children.find((c) => c.value === 'wgpu').textContent, /no WebGPU adapter/);
assert.equal(populate(select(), options(none, 'train')), null, 'nothing can train here');

const software = browserReport({ info: {}, isFallbackAdapter: true });
assert.equal(options(software, 'train')[0].supported, false);

const down = unreachableReport('connection refused');
assert.ok(options(down, 'infer').every((o) => !o.supported && o.reason === 'connection refused'));

assert.deepEqual(migrateControls({ 'inference-device': 'cpu' }), { 'inference-device': 'local', 'inference-backend': 'cpu' });
assert.equal(migrateControls({ 'inference-device': 'gpu' })['inference-backend'], 'wgpu');
assert.deepEqual(migrateControls({ 'inference-device': 'remote' }), { 'inference-device': 'remote' });
const clean = cleanReport({ backends: [{ backend: 'cuda', train: { supported: false, reason: { code: 'x', text: '<b>'.repeat(200) } }, infer: { supported: true }, devices: 'nope' }] });
assert.equal(clean.backends[0].train.reason.text.length, 200, 'server text is clipped');
assert.deepEqual(clean.backends[0].devices, []);
assert.throws(() => cleanReport({ backends: [{ backend: 'cuda', train: {}, infer: { supported: true } }] }));
assert.throws(() => cleanReport(null));
console.log('machine rules hold');
