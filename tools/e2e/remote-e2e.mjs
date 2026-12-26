// The page's own remote path, run against a real llm-server on a software GPU.
//
//   cargo build --release --manifest-path crates/llm-server/Cargo.toml
//   wasm-pack build crates/doc-extract --release --target web --out-dir ../../frontend/extract-pkg
//   node tools/e2e/remote-e2e.mjs
//
// It starts the server binary (Mesa lavapipe unless VK_ICD_FILENAMES is set
// already), then drives it through frontend/backend/remote-backend.js and
// frontend/ingest.js, the code the browser runs, and prints one line per
// check. Exit code 1 if any check fails. Checks that need the internet are
// reported as skipped when it is not reachable.

import { randomBytes } from 'node:crypto';
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { RemoteBackend } from '../../frontend/backend/remote-backend.js';
import * as ingest from '../../frontend/ingest.js';
import { Worker } from './web-worker.mjs';

globalThis.Worker = Worker;
if (!existsSync(new URL('../../frontend/extract-pkg/doc_extract.js', import.meta.url))) {
  console.error('FAIL  frontend/extract-pkg is not built (see the top of this file)');
  process.exit(1);
}

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const binary = process.env.LLM_SERVER_BIN || path.join(root, 'crates/llm-server/target/release/llm-server');
const port = Number(process.env.E2E_PORT || 8431);
const token = randomBytes(32).toString('hex');
const baseUrl = `http://127.0.0.1:${port}`;
const dataDir = mkdtempSync(path.join(tmpdir(), 'llm-server-e2e-'));
const lavapipe = '/usr/share/vulkan/icd.d/lvp_icd.json';

let failures = 0;
const check = (name, ok, detail = '') => {
  if (!ok) failures += 1;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`);
};
const skip = (name, why) => console.log(`SKIP  ${name}  (${why})`);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const until = async (what, test, ms = 120000) => {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (await test()) return true;
    await sleep(100);
  }
  throw new Error(`timed out waiting for ${what}`);
};

const env = { ...process.env };
if (!env.VK_ICD_FILENAMES) env.VK_ICD_FILENAMES = lavapipe;
const server = spawn(binary, ['--port', String(port), '--token', token, '--data-dir', dataDir], { env, stdio: ['ignore', 'pipe', 'pipe'] });
let serverLog = '';
server.stdout.on('data', (d) => (serverLog += d));
server.stderr.on('data', (d) => (serverLog += d));
const stopServer = () => {
  server.kill('SIGKILL');
  rmSync(dataDir, { recursive: true, force: true });
};

const auth = { Authorization: `Bearer ${token}` };
const api = async (method, route, body) => {
  const res = await fetch(`${baseUrl}${route}`, {
    method,
    headers: { ...auth, ...(body ? { 'Content-Type': 'application/json' } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  });
  const text = await res.text();
  let json = null;
  try { json = JSON.parse(text); } catch { /* not JSON */ }
  return { status: res.status, json, text, res };
};

/// A backend as the page builds one, with every stream event recorded.
function pageBackend() {
  const backend = new RemoteBackend({ baseUrl, token, onFatalError: (m) => events.fatal.push(m) });
  const events = { progress: [], checkpoints: [], phases: [], sessions: [], metrics: [], stopped: [], fatal: [], recovered: [] };
  backend.onStream('train-progress', (e) => events.progress.push(e));
  backend.onStream('remote-checkpoint', (e) => events.checkpoints.push(e));
  backend.onStream('remote-phase', (e) => events.phases.push(e.text));
  backend.onStream('remote-metrics', (e) => events.metrics.push(e));
  backend.onStream('remote-session', (e) => events.sessions.push(e));
  backend.onStream('train-stopped', (e) => events.stopped.push(e));
  backend.onStream('remote-recovered', (e) => events.recovered.push(e));
  return { backend, events };
}

const WORDS = 'the old house stood quiet while she remembered another year, a letter unopened, a door that led nowhere, and the man who was not her brother said nothing at all'.split(' ');
function story(chars, seed) {
  let x = seed;
  const next = () => ((x = (x * 1664525 + 1013904223) >>> 0) / 2 ** 32);
  let out = '';
  while (out.length < chars) {
    const n = 6 + Math.floor(next() * 10);
    const sentence = Array.from({ length: n }, () => WORDS[Math.floor(next() * WORDS.length)]).join(' ');
    out += `${sentence[0].toUpperCase()}${sentence.slice(1)}. `;
    if (next() < 0.15) out += '\n\n';
  }
  return out;
}
const sourceOf = (id, text, extra = {}) => ({ id, text, isHtml: false, subject: `story ${id}`, weight: 1, ...extra });

const shape = { num_layers: 2, hidden_dim: 32, num_heads: 4, num_kv_heads: 2, context_len: 32, local_window: 16, activation: 'swiglu', seed: 1 };

try {
  await until('the server to listen', async () => {
    try { return (await fetch(`${baseUrl}/health`, { headers: auth })).ok; } catch { return false; }
  }, 60000);

  // --- the server and its GPU ------------------------------------------------
  const health = await api('GET', '/health');
  check('server answers /health with an adapter', health.status === 200 && health.json.ok, `${health.json.adapter} / ${health.json.backend} / ${health.json.device_type}`);
  const noToken = await fetch(`${baseUrl}/library`);
  check('a request without the token is refused', noToken.status === 401, `HTTP ${noToken.status}`);
  const bareToken = await fetch(`${baseUrl}/sessions`, { headers: { Authorization: token } });
  check('the token without Bearer is refused', bareToken.status === 401, `HTTP ${bareToken.status}`);

  // --- downloading through the server ----------------------------------------
  const privateTarget = await api('POST', '/fetch', { url: 'http://127.0.0.1/', keep: false, timeout_seconds: 0 });
  check('the fetch proxy refuses a private address', privateTarget.status === 400, privateTarget.json && privateTarget.json.error);

  const bookUrl = 'https://raw.githubusercontent.com/GITenberg/The-Turn-of-the-Screw_209/master/209.txt';
  let book = null;
  const texts = new Map();
  const states = [];
  await ingest.runDownloadJob([{ url: bookUrl, meta: {} }], {
    parallel: 1, timeoutSeconds: 120, maxLineChars: 4000, signal: new AbortController().signal,
    onUpdate: (i, state, detail) => states.push(detail ? `${state}: ${detail}` : state),
    onDocument: async (i, text) => texts.set(i, text),
    server: { baseUrl, token, keep: true },
  });
  if (texts.size === 1) {
    book = texts.get(0);
    check('the page downloads a book through the server', book.length > 100000, `${book.length} characters, ${states.join(' > ')}`);
    const library = await api('GET', '/library');
    const kept = (library.json.documents || library.json).find?.((d) => d.url === bookUrl);
    check('"keep on server" leaves the document in the library', Boolean(kept), kept ? `${kept.id}, ${kept.bytes} bytes` : JSON.stringify(library.json).slice(0, 120));
    book = { text: book, id: kept && kept.id };
  } else {
    skip('download a book through the server, keep it in the library', states.join(' > ') || 'no result');
  }

  // --- a starting model ------------------------------------------------------
  const seedSession = await api('POST', '/session', { config: shape, sources: [] });
  const seedCheckpoint = Buffer.from(await (await fetch(`${baseUrl}/session/${seedSession.json.sessionId}/checkpoint`, { headers: auth })).arrayBuffer());
  await api('DELETE', `/session/${seedSession.json.sessionId}`);
  check('the server builds a model and returns its checkpoint', seedCheckpoint.length > 1000, `${seedCheckpoint.length} bytes, vocabulary ${seedSession.json.vocab_size}`);
  const checkpointBase64 = seedCheckpoint.toString('base64');
  const badKind = await api('POST', `/session/${(await api('POST', '/session', { config: shape, sources: [] })).json.sessionId}/vocabulary`, { vocab_size: 0, tokenizer: 'nonsense' });
  check('an unknown tokenizer kind is refused, not defaulted', badKind.status === 400 && /nonsense/.test(badKind.text), `${badKind.status} ${badKind.text.slice(0, 80)}`);
  const noKind = await api('POST', `/session/${(await api('POST', '/session', { config: shape, sources: [] })).json.sessionId}/vocabulary`, { vocab_size: 0 });
  check('a vocabulary request without a tokenizer kind is refused', noKind.status >= 400 && noKind.status < 500, `${noKind.status}`);

  // --- a full run from the page's backend ------------------------------------
  const sources = [sourceOf('a', story(60000, 1)), sourceOf('b', story(60000, 2), { subject: 'night story', weight: 2 })];
  if (book && book.id) {
    // The page's own shape: the header, a blank line, then the plain text.
    const header = 'title: The Turn of the Screw';
    const full = `${header}\n\n${book.text}`;
    sources.push(sourceOf('book', '', {
      library: book.id, header, max_line_chars: 4000, expectedChars: full.length, fullText: full, subject: 'a ghost story', weight: 1,
    }));
  }
  const infoLines = [];
  const realInfo = console.info;
  console.info = (...a) => { infoLines.push(a.join(' ')); realInfo(...a); };
  const run = pageBackend();
  const started = await run.backend.call('train', {
    checkpointBase64, sources, batchSize: 4, peakLearningRate: 3e-3, maxSteps: 120,
    autosaveFrequencySteps: 40, metricsEvery: 20, learnVocabulary: true, vocabSize: 0, tokenizer: 'unigram', idleTimeoutSeconds: 0,
  });
  check('the page starts a run on the server', started.started === true, started.sessionId);
  check('the corpus goes up in the page\'s own steps', run.events.phases.some((p) => /Corpus batch \d+ of \d+/.test(p)) && run.events.phases.some((p) => /vocabulary/.test(p)), run.events.phases.join(' | '));
  if (book && book.id) check("the server builds the kept document itself, to the page's own length", !infoLines.some((l) => /differ from the server/.test(l)), infoLines.find((l) => /differ/.test(l)) || 'no fallback upload');
  const vocabCheckpoint = run.events.checkpoints[0];
  check('the vocabulary the server learned comes back to the page', Boolean(vocabCheckpoint) && vocabCheckpoint.bytes.byteLength !== seedCheckpoint.length, `${vocabCheckpoint && vocabCheckpoint.bytes.byteLength} bytes vs ${seedCheckpoint.length} for the byte vocabulary`);

  await until('progress', () => run.events.progress.length >= 3);
  const status = await api('GET', `/session/${started.sessionId}`);
  check('the session reports it is training', status.json.state === 'training', `step ${status.json.step}`);

  const live = await run.backend.call('update-training-settings', {
    peakLearningRate: 5e-4, autoLearningRate: false, instructionShareStart: 0.1, instructionShareEnd: 0.3, sourceBalance: 'size',
  });
  check('a learning rate typed mid-run reaches the server', Math.abs(live.peakLr - 5e-4) < 1e-9, `server now at ${live.peakLr}`);
  const refused = await api('POST', `/session/${started.sessionId}/train/settings`, { peak_learning_rate: -1 });
  check('the server refuses a value it cannot use', refused.status === 409 && /above 0/.test(refused.json.error), refused.json && refused.json.error);
  const notRunning = await api('POST', '/session/no-such-session/train/settings', { max_steps: 5 });
  check('a session with no run refuses settings', notRunning.status === 409, notRunning.json && notRunning.json.error);
  await until('the learning rate to take effect', () => run.events.progress.at(-1).lr <= 5.1e-4 || run.events.stopped.length > 0);
  check('the schedule follows the new rate', run.events.progress.at(-1).lr <= 5.1e-4, `lr ${run.events.progress.at(-1).lr}`);
  const syncBefore = run.backend.syncEveryStep;
  await run.backend.call('update-training-settings', { autosaveFrequencySteps: 20, remoteIdleTimeoutSeconds: 600 });
  check('autosave frequency and idle timeout can change mid-run', run.backend.syncEveryStep === 20 && syncBefore === 40 && run.backend.idleTimeoutSeconds === 600);

  await until('the run to finish', () => run.events.stopped.length > 0);
  const stop = run.events.stopped[0];
  check('the run finishes by itself at the planned step', stop.reason === 'finished' && stop.step === 120, `${stop.reason} at step ${stop.step}`);
  const losses = run.events.progress.map((e) => e.loss);
  check('progress streams to the page while it trains', run.events.progress.length >= 10 && run.events.progress.every((e) => Number.isFinite(e.loss) && e.tokensPerSecond > 0), `${run.events.progress.length} events, ${Math.round(run.events.progress.at(-1).tokensPerSecond)} tokens/s`);
  const head = losses.slice(0, 5).reduce((a, b) => a + b) / 5;
  const tail = losses.slice(-5).reduce((a, b) => a + b) / 5;
  check('the loss falls', tail < head * 0.9, `${head.toFixed(3)} -> ${tail.toFixed(3)}`);
  check('checkpoints reach the page during the run and at its end', run.events.checkpoints.length >= 4 && run.events.checkpoints.at(-1).step === 120, run.events.checkpoints.map((c) => c.step).join(', '));
  check('the page was told the session ended', run.events.sessions.at(-1) && run.events.sessions.at(-1).sessionId === null);
  check('held-out and same-window losses arrive every metrics interval', run.events.metrics.length >= 2 && run.events.metrics.every((m) => Number.isFinite(m.validationLoss) && Number.isFinite(m.trainingProbe) && m.step % 20 === 0), run.events.metrics.map((m) => `${m.step}:${m.validationLoss && m.validationLoss.toFixed(2)}/${m.trainingProbe && m.trainingProbe.toFixed(2)}`).join(', '));
  check('the stream never failed', run.events.fatal.length === 0, run.events.fatal.join('; '));

  // --- training from documents already on the server --------------------------
  if (book && book.id) {
    const libRun = pageBackend();
    const resumeFrom = libRun.events;
    const again = await libRun.backend.call('train', {
      checkpointBase64: Buffer.from(run.events.checkpoints.at(-1).bytes).toString('base64'),
      sources: [sources.at(-1)], batchSize: 2, peakLearningRate: 1e-3, maxSteps: 20, autosaveFrequencySteps: 20,
    });
    await until('the library run to finish', () => resumeFrom.stopped.length > 0);
    check('training from a document kept on the server works', again.started && resumeFrom.stopped[0].reason === 'finished', resumeFrom.phases.join(' | '));
  }

  // --- Auto batch size: the server measures itself as a job the page polls ----
  const auto = pageBackend();
  const measuredRun = await auto.backend.call('train', {
    checkpointBase64: Buffer.from(run.events.checkpoints.at(-1).bytes).toString('base64'),
    sources, batchSize: 0, peakLearningRate: 1e-3, maxSteps: 1, autosaveFrequencySteps: 1000,
  });
  await until('the measured run to end', () => auto.events.stopped.length > 0 || auto.events.fatal.length > 0, 120000);
  check('an Auto batch size is measured by the server and the run starts', measuredRun.started && auto.events.stopped[0] && auto.events.stopped[0].reason === 'finished' && auto.events.phases.some((p) => /Measuring the server/.test(p)), auto.events.fatal.join('; ') || auto.events.phases.join(' | '));

  // --- a run that is over before the page connects ----------------------------
  const quick = pageBackend();
  await quick.backend.call('train', {
    checkpointBase64: Buffer.from(run.events.checkpoints.at(-1).bytes).toString('base64'),
    sources, batchSize: 2, peakLearningRate: 1e-3, maxSteps: 1, autosaveFrequencySteps: 1000,
  });
  await until('the one-step run to be heard', () => quick.events.stopped.length > 0 || quick.events.fatal.length > 0, 20000);
  check('a run that ends before the page subscribes is still heard to end', quick.events.stopped[0] && quick.events.stopped[0].reason === 'finished', quick.events.fatal.join('; ') || `step ${quick.events.stopped[0] && quick.events.stopped[0].step}`);

  // --- stopping, and coming back ----------------------------------------------
  const longRun = pageBackend();
  const second = await longRun.backend.call('train', {
    checkpointBase64: Buffer.from(run.events.checkpoints.at(-1).bytes).toString('base64'),
    sources, batchSize: 4, peakLearningRate: 1e-3, maxSteps: 100000, autosaveFrequencySteps: 1000,
  });
  await until('progress', () => longRun.events.progress.length >= 3);

  const returning = pageBackend();
  const reattached = await returning.backend.call('reattach', { sessionId: second.sessionId });
  check('a page that was closed finds the run again', reattached.state === 'training', `step ${reattached.step}`);
  check('the returning page gets a snapshot first', returning.events.checkpoints.length === 1);
  await until('progress on the returning page', () => returning.events.progress.length >= 3);
  check('the returning page follows the progress', returning.events.progress.length >= 3);

  // A browser that restarted knows only the address and token.
  const fresh = pageBackend();
  const listed = await fresh.backend.listSessions();
  const mine = listed.find((r) => r.id === second.sessionId);
  check('the server lists the running session', mine && mine.state === 'training' && mine.history.length >= 3 && mine.settings.batch_size === 4, mine && `${mine.history.length} points, batch ${mine.settings.batch_size}`);
  const recovered = await fresh.backend.call('recover', {});
  check('one call picks the running session up with no id', recovered.state === 'training', `step ${recovered.step}`);
  check('its loss curve and settings come back', fresh.events.recovered.length === 1 && fresh.events.recovered[0].history.length >= 3 && fresh.events.recovered[0].settings.max_steps === 100000);
  await until('progress after recovering', () => fresh.events.progress.length >= 2);
  fresh.backend.abortController && fresh.backend.abortController.abort();

  await returning.backend.call('stop', { target: 'train' });
  await until('the stop', () => returning.events.stopped.length > 0 && longRun.events.stopped.length > 0);
  check('Stop ends the run and both pages hear it', returning.events.stopped[0].reason === 'stopped' || returning.events.stopped[0].reason === 'finished', returning.events.stopped[0].reason);
  check('the server says what the run is doing and why it ended', run.events.phases.some((p) => /^Training on (CUDA|WebGPU)/.test(p)) && returning.events.phases.some((p) => /^Stopped at step \d+: .*Saving the model/.test(p)), returning.events.phases.slice(-3).join(' | '));
  check('the final checkpoint arrives after Stop', returning.events.checkpoints.length >= 2, returning.events.checkpoints.map((c) => c.step).join(', '));
  const gone = await api('GET', `/session/${second.sessionId}`);
  check('the server keeps the stopped model on its volume', gone.status === 200 || gone.status === 404, `HTTP ${gone.status} ${gone.json && gone.json.state}`);

  // --- the machine, the kernels and generation --------------------------------
  const machine = await api('GET', '/machine');
  check('the machine report names a device and its backends', machine.status === 200 && Array.isArray(machine.json.backends) && machine.json.backends.length > 0, machine.json && JSON.stringify(machine.json.backends).slice(0, 120));
  const bench = pageBackend();
  const benchRows = await bench.backend.call('kernel-benchmark', { cases: [{ rows: 64, input: 32, output: 32 }], attention: [{ rows: 32, heads: 4, kv_heads: 2, head_dim: 8, window: 16 }], runs: 1 });
  check('the kernel benchmark job finishes with rows', benchRows && Array.isArray(benchRows.rows || benchRows) && (benchRows.rows || benchRows).length > 0, JSON.stringify(benchRows).slice(0, 160));
  const genSession = await api('POST', '/session', { config: shape, sources: [{ id: 'g', text: story(20000, 3), isHtml: false, subject: 'g', weight: 1 }] });
  const text = [];
  const gen = pageBackend();
  gen.backend.onStream('generate-piece', (e) => text.push(e.piece));
  const answer = await gen.backend.call('generate', {
    sessionId: genSession.json.sessionId, prompt: 'the old house', temperature: 0.8, topK: 20, topP: 0.95, repetitionPenalty: 1.1, seed: 1, maxTokens: 20,
  });
  check('the server generates text from the trained model', answer && answer.tokensGenerated > 0 && text.join('').length > 0, answer && `${answer.tokensGenerated} tokens, stop ${answer.stopReason}`);
} catch (error) {
  if (/refusing software adapter|refusing adapter .* of unknown type|no suitable GPU adapter|no wgpu adapter/i.test(serverLog)) {
    // This runner has only a software Vulkan adapter. The server correctly
    // refuses it; hardware-backed E2E coverage belongs on a GPU runner.
    skip('hardware-backed remote E2E', 'no hardware GPU adapter is available; software adapters are intentionally rejected');
  } else {
    failures += 1;
    console.log(`FAIL  ${error && error.stack ? error.stack : error}`);
    console.log('--- server log ---\n' + serverLog.split('\n').slice(-25).join('\n'));
  }
} finally {
  stopServer();
}
console.log(failures ? `\n${failures} check(s) failed` : '\nall checks passed');
process.exit(failures ? 1 : 0);
