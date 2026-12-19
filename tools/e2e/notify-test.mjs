// The notification rules, under plain Node: node tools/e2e/notify-test.mjs
import assert from 'node:assert/strict';
import { createNotifier } from '../../frontend/notify.js';

const bar = { hidden: true, textContent: '', className: '' };
const close = { hidden: true, addEventListener: (_, fn) => { close.click = fn; } };
const timers = [];
const n = createNotifier({
  bar,
  close,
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

n.notice('server refused the token', 'error', 'Remote', '', 'machine-remote');
assert.equal(close.hidden, false, 'an error has a close button');
n.resolve('machine-other');
assert.equal(bar.hidden, false, 'another key leaves the error');
n.resolve('machine-remote');
assert.equal(bar.hidden, true, 'resolving its key takes the error down');
assert.equal(close.hidden, true);
n.notice('lost connection', 'error', 'Remote');
close.click();
assert.equal(bar.hidden, true, 'the close button dismisses');
n.notice('Saved.', 'success');
timers.pop()();

const log = n.history();
assert.deepEqual(log.map((e) => e.level), ['info', 'error', 'success', 'error', 'success', 'error', 'error', 'success']);
assert.equal(log[2].text, 'Saved.', 'a suppressed notice is still logged');
console.log('notify rules hold');
