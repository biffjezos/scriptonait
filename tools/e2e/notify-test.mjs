// The notification rules, under plain Node: node tools/e2e/notify-test.mjs
import assert from 'node:assert/strict';
import { createNotifier } from '../../frontend/notify.js';

const bar = { hidden: true, textContent: '', className: '' };
const timers = [];
const n = createNotifier({
  bar,
  setTimer: (fn) => { timers.push(fn); return timers.length; },
  clearTimer: () => {},
});

n.notice('Training…', 'info');
assert.equal(bar.textContent, 'Training…');
assert.equal(bar.hidden, false);
timers.pop()();
assert.equal(bar.hidden, true, 'info clears itself');

n.notice('out of memory', 'error', 'Remote');
assert.equal(bar.textContent, 'Remote: out of memory');
n.notice('Saved.', 'success');
assert.equal(bar.textContent, 'Remote: out of memory', 'success must not replace a showing error');
assert.equal(timers.length, 0, 'no timer started over an error');
n.notice('lost connection', 'error', 'Remote');
assert.equal(bar.textContent, 'Remote: lost connection', 'a newer error replaces an older one');

n.dismiss();
assert.equal(bar.hidden, true);
n.notice('Saved.', 'success');
assert.equal(bar.hidden, false, 'after dismissal the bar is free again');

const log = n.history();
assert.deepEqual(log.map((e) => e.level), ['info', 'error', 'success', 'error', 'success']);
assert.equal(log[2].text, 'Saved.', 'a suppressed notice is still logged');
console.log('notify rules hold');
