// The Benchmark tab's choice rules, under plain Node: node tools/e2e/benchmark-test.mjs
import assert from 'node:assert/strict';
import { chosenVariant, fastest } from '../../frontend/benchmark.js';

const row = (variant, shape, medianMs, maxError = 1e-5) => ({
  backend: 'cuda', id: 'linear_fwd', variant, shape, medianMs, rate: 1, unit: 'GFLOP/s', maxError,
});

const rows = [
  row('default', 'a', 4), row('tile_128x128_8x8_bk8', 'a', 2), row('wrong', 'a', 1, 5),
  row('default', 'b', 4), row('tile_128x128_8x8_bk8', 'b', 3), row('wrong', 'b', 1, 5),
  { backend: 'cpu', id: 'linear_fwd', variant: null, shape: 'a', medianMs: 9, rate: 1, unit: 'x', maxError: null },
];
const marked = fastest(rows);
assert.equal(marked.size, 2, 'one winner per shape, none of them the wrong result or the variantless row');
assert.ok([...marked].every((r) => r.variant === 'tile_128x128_8x8_bk8'));
assert.equal(chosenVariant(rows, 'cuda', 'linear_fwd'), 'tile_128x128_8x8_bk8');
assert.equal(chosenVariant(rows, 'cuda', 'attention'), null);

const nan = [row('x', 'a', 1, NaN), row('y', 'a', 2)];
assert.equal(chosenVariant(nan, 'cuda', 'linear_fwd'), 'y', 'a NaN error is not a match');
console.log('benchmark rules hold');
