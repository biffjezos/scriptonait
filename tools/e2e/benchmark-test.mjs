// The Benchmark tab, under plain Node: node tools/e2e/benchmark-test.mjs
import assert from 'node:assert/strict';
import { createBenchmarkTab, renderRows } from '../../frontend/benchmark.js';

// A table stand-in: enough of the DOM for renderRows.
const doc = {
  createElement: (tag) => ({ tag, children: [], className: '', textContent: '', appendChild(c) { this.children.push(c); } }),
};
const table = { ownerDocument: doc, children: [], textContent: '', appendChild(c) { this.children.push(c); } };
const row = (variant, selected) => ({
  benchmark: 'linear_fwd', option: variant, device: { backend: 'cuda' }, shape: [1, 1, 1],
  median_ms: 2, throughput: { gflops: 10 }, parity_error: 1e-6, selected,
});

renderRows(table, [row('a', false), row('b', true)]);
assert.equal(table.children.length, 3, 'a header and two rows');
assert.equal(table.children[2].className, 'bench-fastest', 'the selected row is marked');
assert.equal(table.children[1].className, '');

const notes = [];
const button = { handler: null, addEventListener(_, f) { this.handler = f; } };
let saved = null;
const tab = createBenchmarkTab({
  table,
  notice: (text, level) => notes.push(level),
  targets: { here: { button, run: async () => [row('a', true)], load: async () => null, save: async (r) => { saved = r; } } },
});
await button.handler();
assert.deepEqual(notes, ['info', 'success']);
assert.equal(saved.length, 1);
assert.equal(tab.rows().length, 1);

const failing = createBenchmarkTab({
  table,
  notice: (text, level) => notes.push(level),
  targets: { here: { button, run: async () => { throw new Error('no GPU'); }, load: async () => null, save: async () => {} } },
});
await button.handler();
assert.equal(notes.at(-1), 'error', 'a failure is reported, not swallowed');
assert.equal(failing.rows().length, 0);
console.log('benchmark tab holds');
