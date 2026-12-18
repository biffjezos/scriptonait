// The Server tab against a stand-in server that sends hostile lists.
//
//   node tools/e2e/server-tab-test.mjs [site-dir]
//
// Without a site directory it checks the cleaning of the server's lists. With
// one (the frontend plus its built pkg/ folder, and Playwright installed) it
// also loads the page, opens the tab, and checks that no markup from the
// server reaches the page. Exit code 1 if any check fails.

import http from 'node:http';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { createRequire } from 'node:module';
import {
  MAX_DRAWS, MAX_EXCERPT_CHARS, MAX_GENERATED_CHARS, RemoteBackend, cleanDraws, cleanGenerationResult,
  cleanGenerationStatus, cleanLibrary, cleanRuns,
} from '../../frontend/backend/remote-backend.js';

let failures = 0;
const check = (name, ok, detail = '') => {
  if (!ok) failures += 1;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`);
};

const payload = '<img src=x onerror="window.__injected = 1">';
const hostileLibrary = [
  { id: '0123456789abcdef', url: `https://example.org/${payload}`, bytes: payload, plain: payload },
  { id: payload, url: 'https://example.org/bad-id', bytes: 10, plain: true },
  { id: 'fedcba9876543210', url: 'https://example.org/ok', bytes: 2048, plain: true },
  { id: 'aaaaaaaaaaaaaaaa', url: 7, bytes: 1, plain: true },
  null,
];
const hostileRuns = [
  { id: payload, state: payload, step: payload, reason: payload },
  { id: 'run-2', state: 'finished', step: 12, reason: 'stopped' },
  { id: 5, state: 'training' },
  { id: '../x?y', state: 'training', step: 1 },
];

// --- the cleaning ----------------------------------------------------------
const library = cleanLibrary(hostileLibrary);
check('a library entry with a bad id or url is dropped', library.length === 2 && library.every((d) => /^[0-9a-f]{16}$/.test(d.id)), JSON.stringify(library.map((d) => d.id)));
check('bytes that are not a number become 0, and plain only when true', library[0].bytes === 0 && library[0].plain === false && library[1].bytes === 2048 && library[1].plain === true);
const draws = cleanDraws([{ id: 'a', excerpt: 'text', extra: 1 }, { id: 3, excerpt: 'x' }, { id: 'b' }, null]);
const huge = cleanDraws(Array.from({ length: 10000 }, () => ({ id: 'a', excerpt: 'x'.repeat(100000) })));
check('a batch is cut to a fixed number of windows and excerpt length', huge.length === MAX_DRAWS && huge.every((d) => d.excerpt.length === MAX_EXCERPT_CHARS));
check('a batch keeps only windows with an id and an excerpt', draws.length === 1 && draws[0].id === 'a' && !('extra' in draws[0]));
check('anything that is not a list is an empty list', cleanLibrary({ a: 1 }).length === 0 && cleanRuns('x').length === 0);
const runs = cleanRuns(hostileRuns);
check('a run without a string id and state is dropped; its step is a number', runs.length === 3 && runs.every((r) => typeof r.step === 'number'), JSON.stringify(runs.map((r) => r.step)));


// --- the page --------------------------------------------------------------
const siteDir = process.argv[2];
const requested = [];
if (siteDir) {
  const { chromium } = createRequire(import.meta.url)('playwright');
  const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.wasm': 'application/wasm' };
  const cors = { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': '*', 'Access-Control-Allow-Methods': '*' };
  const web = http.createServer(async (req, res) => {
    const u = new URL(req.url, 'http://x').pathname;
    if (req.method === 'OPTIONS') { res.writeHead(204, cors); return res.end(); }
    const json = (body) => { res.writeHead(200, { ...cors, 'Content-Type': 'application/json' }); res.end(JSON.stringify(body)); };
    requested.push(`${req.method} ${req.url}`);
    if (u === '/api/library') return json(hostileLibrary);
    if (u === '/api/sessions') return json(hostileRuns);
    const file = path.join(siteDir, decodeURIComponent(u).replace(/\/$/, '/index.html'));
    try { const b = await readFile(file); res.writeHead(200, { 'Content-Type': types[path.extname(file)] || 'application/octet-stream' }); res.end(b); }
    catch { res.writeHead(404); res.end(); }
  });
  await new Promise((r) => web.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${web.address().port}`;
  const browser = await chromium.launch();
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto(`${base}/`);
  await page.waitForTimeout(2500);
  await page.evaluate((url) => {
    const el = document.getElementById('remote-server-url');
    el.value = url;
    el.dispatchEvent(new Event('change'));
  }, `${base}/api`);
  await page.click('[data-tab="server"]');
  await page.waitForTimeout(1500);
  const seen = await page.evaluate(() => ({
    injected: window.__injected === 1,
    images: document.querySelectorAll('#tab-server img').length,
    rows: document.querySelectorAll('#tab-server .server-row').length,
    jobs: document.querySelectorAll('#tab-server .server-job').length,
    summary: document.getElementById('server-summary').textContent,
  }));
  check('no markup from the server reaches the page', !seen.injected && seen.images === 0, JSON.stringify(seen));
  check('the clean entries are drawn', seen.rows === 2 && seen.jobs === 3, `${seen.rows} documents, ${seen.jobs} jobs`);
  page.on('dialog', (dialog) => dialog.accept());
  await page.click('.server-job-stop[data-id="../x?y"]');
  await page.click('.server-job-delete[data-id="../x?y"]');
  await page.waitForTimeout(800);
  const paths = requested.filter((r) => r.startsWith('POST') || r.startsWith('DELETE'));
  check('an id with / and ? stays one encoded path segment', paths.length === 2 && paths.every((r) => /\/api\/session\/\.\.%2Fx%3Fy(\/train\/stop)?$/.test(r.split(' ')[1])), paths.join(' | '));
  check('no page error', errors.length === 0, errors.join(' | '));
  await browser.close();
  web.close();
}

// --- a generation's status and result ---------------------------------------
const status = { text: 'once', done: 1, total: 2, elapsed_seconds: 0.5 };
const result = { text: 'once upon', word_count: 2, tokens_generated: 3, stop_reason: 'length', elapsed_seconds: 1, tokens_per_second: 3 };
const lacks = (clean, answer, field) => {
  try { clean(answer); } catch (error) { return error.message.includes(`lacks ${field}`); }
  return false;
};
check('a complete generation status is read', cleanGenerationStatus(status).words === 1 && cleanGenerationStatus(status).tokens === 2);
check('a status without text is an error naming text', lacks(cleanGenerationStatus, { ...status, text: undefined }, 'text'));
check('a status without done is an error naming done', lacks(cleanGenerationStatus, { ...status, done: undefined }, 'done'));
check('a status with a non-number total is an error naming total', lacks(cleanGenerationStatus, { ...status, total: '2' }, 'total'));
check('a status with a negative elapsed time is an error', lacks(cleanGenerationStatus, { ...status, elapsed_seconds: -1 }, 'elapsed_seconds'));
check('no status at all is an error', lacks(cleanGenerationStatus, null, 'text'));
check('status text is cut at the cap', cleanGenerationStatus({ ...status, text: 'x'.repeat(MAX_GENERATED_CHARS + 5) }).text.length === MAX_GENERATED_CHARS);
check('a complete generation result is read in the worker\'s shape', cleanGenerationResult(result).wordCount === 2 && cleanGenerationResult(result).stopReason === 'length');
check('a result with an unknown stop reason is an error', lacks(cleanGenerationResult, { ...result, stop_reason: 'busy' }, 'stop_reason'));
check('a result without tokens_per_second is an error', lacks(cleanGenerationResult, { ...result, tokens_per_second: undefined }, 'tokens_per_second'));
check('result text is cut at the cap', cleanGenerationResult({ ...result, text: 'x'.repeat(MAX_GENERATED_CHARS + 5) }).text.length === MAX_GENERATED_CHARS);

// --- Stop names its target ----------------------------------------------------
const remote = new RemoteBackend({ baseUrl: 'http://127.0.0.1:1', token: '' });
const stopError = async (payload) => { try { await remote.call('stop', payload); } catch (error) { return error.message; } return ''; };
check('stop without a target is refused', (await stopError({})) === 'stop needs a target: train or generate');
check('stop with an unknown target is refused', (await stopError({ target: 'everything' })) === 'stop needs a target: train or generate');
check('stop of a generation with none running stops nothing', (await remote.call('stop', { target: 'generate' })).stopping === false);

process.exit(failures ? 1 : 0);
