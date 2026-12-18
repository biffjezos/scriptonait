// The page's remote progress stream through a bad connection, against a
// stand-in for llm-server (no GPU needed).
//
//   node tools/e2e/reconnect-test.mjs
//
// The stand-in answers the routes remote-backend.js uses for following a run.
// It can cut every open stream, go silent, or end the run while no page is
// connected. Prints one line per check; exit code 1 if any check fails.

import http from 'node:http';
import { RemoteBackend } from '../../frontend/backend/remote-backend.js';

let failures = 0;
const check = (name, ok, detail = '') => {
  if (!ok) failures += 1;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`);
};
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const until = async (what, test, ms = 20000) => {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (await test()) return true;
    await sleep(25);
  }
  throw new Error(`timed out waiting for ${what}`);
};

// --- the stand-in server ------------------------------------------------------
const run = { id: 'job-1', state: 'training', step: 0, history: [], finished: null };
const streams = new Set();
let streamOpens = 0;
let refuse = false;
let revoked = false;
const server = http.createServer((req, res) => {
  if (refuse) { req.socket.destroy(); return; }
  if (revoked) {
    res.writeHead(401, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ error: 'missing or invalid bearer token' }));
    return;
  }
  const send = (status, body) => {
    res.writeHead(status, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify(body));
  };
  if (req.url === '/sessions') {
    return send(200, run.state === 'deleted' ? [] : [{
      id: run.id, state: run.state, step: run.step, history: run.history,
      settings: { batch_size: 4, max_steps: 1000 }, latest: null,
    }]);
  }
  if (req.url === `/session/${run.id}`) {
    if (run.state === 'deleted') return send(404, { error: 'no such session' });
    return send(200, { state: run.state === 'training' ? 'training' : 'snapshot', step: run.step });
  }
  if (req.url === `/session/${run.id}/checkpoint`) {
    res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
    return res.end(Buffer.alloc(16));
  }
  if (req.url === `/session/${run.id}/train/events`) {
    if (run.finished) {
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      return res.end(`data: ${JSON.stringify(run.finished)}\n\n`);
    }
    if (run.state !== 'training') return send(404, { error: 'no training run has started for this session yet' });
    streamOpens += 1;
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    res.write(': open\n\n');
    streams.add(res);
    req.on('close', () => streams.delete(res));
    return undefined;
  }
  if (req.method === 'POST' || req.method === 'DELETE') return send(200, {});
  return send(404, { error: 'unknown route' });
});
await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
const baseUrl = `http://127.0.0.1:${server.address().port}`;

const step = () => {
  run.step += 1;
  const loss = 5 - run.step * 0.01;
  run.history.push({ step: run.step, loss });
  const event = { type: 'train-progress', step: run.step, loss, lr: 1e-3, gradNorm: 1, elapsedSeconds: run.step, tokensPerSecond: 100, fractionDone: run.step / 1000, sources: [{ id: 'a', excerpt: 'text' }] };
  for (const res of streams) res.write(`data: ${JSON.stringify(event)}\n\n`);
};
const cutStreams = () => { for (const res of streams) res.socket.destroy(); streams.clear(); };

// --- the page -------------------------------------------------------------------
const backend = new RemoteBackend({ baseUrl, token: 't', onFatalError: (m) => events.fatal.push(m) });
const events = { progress: [], stopped: [], connection: [], recovered: [], fatal: [], checkpoints: [] };
backend.onStream('train-progress', (e) => events.progress.push(e));
backend.onStream('train-stopped', (e) => events.stopped.push(e));
backend.onStream('remote-connection', (e) => events.connection.push(e));
backend.onStream('remote-recovered', (e) => events.recovered.push(e));
backend.onStream('remote-checkpoint', (e) => events.checkpoints.push(e));

try {
  const picked = await backend.call('recover', { sessionId: run.id, remoteOnly: true });
  check('a job is resumed by its id', picked.state === 'training' && backend.sessionId === run.id, JSON.stringify(picked));
  const missing = await new RemoteBackend({ baseUrl, token: 't' }).call('recover', { sessionId: 'no-such-job' });
  check('an unknown job id is reported, not swapped for another run', missing.state === 'gone', missing.state);

  await until('the stream to open', () => streams.size === 1);
  step(); step();
  await until('progress', () => events.progress.length === 2);

  // A dropped connection, then the run moves on while the page is away.
  cutStreams();
  await until('the drop to be noticed', () => events.connection.some((e) => e.state === 'lost'));
  step(); step(); step();
  await until('the stream to reopen', () => streams.size === 1);
  check('a dropped stream is reopened', streamOpens === 2, `${streamOpens} opens`);
  check('the loss curve missed while away comes back', events.recovered.at(-1) && events.recovered.at(-1).history.length === 5, `${events.recovered.at(-1) && events.recovered.at(-1).history.length} points`);
  step();
  await until('progress after reconnecting', () => events.progress.at(-1).step === 6);
  check('progress continues after reconnecting', events.progress.at(-1).step === 6);

  // The server unreachable for a while: retries continue until it answers.
  refuse = true;
  cutStreams();
  await sleep(2500);
  const lostWhileDown = events.connection.filter((e) => e.state === 'lost').length;
  check('the page keeps retrying while the server is unreachable', lostWhileDown >= 2, `${lostWhileDown} lost reports`);
  refuse = false;
  await until('the stream to reopen after the outage', () => streams.size === 1, 40000);
  check('the page reconnects once the server answers again', true, `${streamOpens} opens`);

  // The run finishes while the page is disconnected.
  cutStreams();
  run.state = 'finished';
  run.finished = { type: 'train-stopped', step: run.step, reason: 'finished' };
  await until('the end of the run', () => events.stopped.length > 0, 40000);
  check('a run that finished while away is still heard to end', events.stopped[0].reason === 'finished' && events.stopped[0].step === run.step, JSON.stringify(events.stopped[0]));
  const last = events.checkpoints.at(-1);
  check('a server-built model is downloaded at the end, marked final', last && last.serverModel === true && last.final === true && last.bytes.byteLength === 16, JSON.stringify(last && { step: last.step, serverModel: last.serverModel, final: last.final }));
  const opensAtEnd = streamOpens;
  await sleep(1500);
  check('nothing reconnects after the run ended', streamOpens === opensAtEnd && streams.size === 0);
  check('no fatal error was raised', events.fatal.length === 0, events.fatal.join('; '));
  const bare = [];
  const old = new RemoteBackend({ baseUrl, token: 't', onFatalError: (m) => bare.push(m) });
  const seen = [];
  old.onStream('train-progress', (e) => seen.push(e));
  for (let i = 0; i < 3; i++) old.handleProgress({ type: 'train-progress', step: i, loss: 1, lr: 1, gradNorm: 1, elapsedSeconds: 1, tokensPerSecond: 1, fractionDone: 0 }, 'x');
  check('a progress event without its batch is reported once, not padded', bare.length === 1 && seen.length === 0, `${bare.length} report(s), ${seen.length} event(s)`);

  // A backend the page replaces while it is still finding the run never
  // starts following it.
  run.state = 'training';
  run.finished = null;
  const replaced = new RemoteBackend({ baseUrl, token: 't' });
  const opensBefore = streamOpens;
  const finding = replaced.call('recover', { sessionId: run.id, remoteOnly: true });
  replaced.close();
  await finding.catch(() => {});
  await sleep(500);
  check('a replaced backend does not follow the run', streamOpens === opensBefore && replaced.sessionId === null, `${streamOpens - opensBefore} opens`);

  // The token stops being accepted mid-run: reported once, never retried.
  run.state = 'training';
  run.finished = null;
  const second = new RemoteBackend({ baseUrl, token: 't', onFatalError: (m) => refused.push(m) });
  const refused = [];
  const secondLost = [];
  second.onStream('remote-connection', (e) => { if (e.state === 'lost') secondLost.push(e); });
  await second.call('recover', { sessionId: run.id, remoteOnly: true });
  await until('the second page to follow', () => streams.size === 1);
  revoked = true;
  cutStreams();
  await until('the refusal to be reported', () => refused.length > 0);
  const opensAtRefusal = streamOpens;
  await sleep(2500);
  check('a refused token is reported once and not retried', refused.length === 1 && streamOpens === opensAtRefusal && /refused the token/.test(refused[0]), `${refused.length} report(s), ${secondLost.length} retry wait(s): ${refused[0]}`);
  second.abortController && second.abortController.abort();
} catch (error) {
  failures += 1;
  console.log(`FAIL  ${error && error.stack ? error.stack : error}`);
} finally {
  backend.abortController && backend.abortController.abort();
  for (const res of streams) res.socket.destroy();
  server.close();
}
console.log(failures ? `\n${failures} check(s) failed` : '\nall checks passed');
process.exit(failures ? 1 : 0);
