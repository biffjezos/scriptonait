import { Backend } from './backend.js';

/// Speaks to `llm-server` (a native binary the user runs on their own
/// GPU machine — see crates/llm-server) over HTTP + Server-Sent Events.
/// Fresh models can be constructed remotely from a small architecture
/// manifest; existing local models can be uploaded as checkpoints. Training
/// progress is streamed back, while remote-only weights stay on the server
/// rather than being downloaded into a browser that may not fit them.
///
/// Job-based, not per-step: `call('train', ...)` uploads a checkpoint
/// snapshot and the corpus once, the server runs its own training loop,
/// and progress comes back over one long-lived SSE connection — a
/// network round trip per step would be far slower than the in-process
/// dispatch this codebase already treats training overhead as a
/// first-order cost to minimize.
///
/// `EventSource` can't attach a bearer token to its request (no custom
/// headers), so the SSE stream is read by hand: a plain `fetch` whose
/// body is a `ReadableStream`, split on blank lines the way the
/// text/event-stream format itself delimits events.
/// Characters of source text in one upload request. The server accepts
/// 64 MiB a request; this stays far below that, and below what a proxy
/// in between is likely to allow.
const SOURCE_UPLOAD_CHARS = 8_000_000;

/// The server sends a keep-alive every 15 s; a stream silent for three of
/// those is dropped and reopened.
const STREAM_SILENCE_MS = 45_000;
/// A stream quiet for this long is read from the server's record instead,
/// checked this often.
const STREAM_QUIET_MS = 8_000;
const STREAM_POLL_MS = 4_000;
const JOB_POLL_MS = 1000;
const JOB_POLL_FAILURES = 30;

function elapsedText(elapsed) {
  const seconds = Math.round(elapsed);
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
}

/// Where a kernel benchmark on the server is: what it times, how many of the
/// measurements are done, and how long it has run.
export function kernelBenchmarkText({ phase, label, done, total, elapsed_seconds: elapsed }) {
  const what = label || phase;
  const count = total > 0 ? ` · ${Math.min(done + 1, total)} of ${total}` : '';
  return `${what}${count} · ${elapsedText(elapsed)}`;
}

function benchmarkPhaseText({ done, total, elapsed_seconds: elapsed }) {
  return `Measuring the server: batch size ${done + 1} of ${total} · ${elapsedText(elapsed)}`;
}

function vocabularyPhaseText({ phase, done, total, elapsed_seconds: elapsed }) {
  const time = elapsedText(elapsed);
  const what = phase === 'counting' ? 'Counting words: document' : 'Learning the vocabulary: token';
  return `${what} ${done.toLocaleString()} of ${total.toLocaleString()} · ${time}`;
}
/// The loss curve's smoothing, the one definition: each point keeps 90% of the
/// curve so far.
const smoothLoss = (previous, loss) => (previous === null ? loss : previous * 0.9 + loss * 0.1);

const RETRY_BASE_MS = 1_000;
const RETRY_MAX_MS = 30_000;

const RUN_GONE = 'the server no longer has this run';

/// 401 and 403: the server rejected the token.
const refusedAccess = (error) => Boolean(error && (error.status === 401 || error.status === 403));

/// `sources` cut into groups of about `limit` characters, in order. A
/// source larger than `limit` is a group of its own.
function splitSources(sources, limit) {
  const groups = [];
  let group = [];
  let size = 0;
  for (const source of sources) {
    const length = source.text.length;
    if (group.length && size + length > limit) {
      groups.push(group);
      group = [];
      size = 0;
    }
    group.push(source);
    size += length;
  }
  if (group.length) groups.push(group);
  return groups;
}

/// What the server is sent for one source: a document it already holds is
/// named, not carried, and the page's own copy of the text stays here.
function wire(source) {
  const { fullText, expectedChars, ...rest } = source;
  return rest;
}

/// The length the server should end up holding for `source`.
function expectedLength(source) {
  return source.library ? source.expectedChars : source.text.length;
}

/// What the Server tab reads from the server, cleaned before anything is drawn:
/// whatever a server (a wrong or hostile address included) sends is coerced to
/// the shapes the page expects, and an entry that cannot be is dropped.
const LIBRARY_ID = /^[0-9a-f]{16}$/;
const finiteNumber = (value) => (typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : 0);

export function cleanLibrary(list) {
  if (!Array.isArray(list)) return [];
  return list
    .filter((d) => d && typeof d.id === 'string' && LIBRARY_ID.test(d.id) && typeof d.url === 'string')
    .map((d) => ({ id: d.id, url: d.url, bytes: finiteNumber(d.bytes), plain: d.plain === true }));
}

/// What a progress event may carry of a batch, however much a server sends:
/// the first `MAX_DRAWS` windows (the server reports no more, and so does a
/// local run), each id cut at `MAX_ID_CHARS` and each excerpt at
/// `MAX_EXCERPT_CHARS` (the producer cuts at 48 tokens).
export const MAX_DRAWS = 8;
export const MAX_ID_CHARS = 128;
export const MAX_EXCERPT_CHARS = 1024;

/// A step's batch as the server reports it: `{id, excerpt}` per window, the
/// same as a local run, bounded. Entries without both are dropped; the caller
/// has already checked that `list` is an array.
export function cleanDraws(list) {
  return list
    .filter((d) => d && typeof d.id === 'string' && typeof d.excerpt === 'string')
    .slice(0, MAX_DRAWS)
    .map((d) => ({ id: d.id.slice(0, MAX_ID_CHARS), excerpt: d.excerpt.slice(0, MAX_EXCERPT_CHARS) }));
}

export function cleanRuns(list) {
  if (!Array.isArray(list)) return [];
  return list
    .filter((r) => r && typeof r.id === 'string' && typeof r.state === 'string')
    .map((r) => ({
      id: r.id,
      state: r.state,
      step: finiteNumber(r.step),
      reason: typeof r.reason === 'string' ? r.reason : '',
    }));
}

/// The most a generation may produce (the server refuses a request above
/// `MAX_GENERATION_TOKENS` = 8192 tokens), and the longest text that can be:
/// a token is never longer than `MAX_TOKEN_CHARS` characters.
export const MAX_GENERATION_TOKENS = 8192;
export const MAX_TOKEN_CHARS = 32;
export const MAX_GENERATED_CHARS = MAX_GENERATION_TOKENS * MAX_TOKEN_CHARS;
export const STOP_REASONS = ['end-of-text', 'length', 'stopped'];

/// A required field of a server's answer: present and of the right type, or an
/// error that names it. Nothing is filled in for a field that is missing.
function required(what, answer, field, kind) {
  const value = answer ? answer[field] : undefined;
  const ok = kind === 'string' ? typeof value === 'string'
    : kind === 'count' ? Number.isFinite(value) && value >= 0
      : kind === 'reason' ? STOP_REASONS.includes(value) : false;
  if (!ok) throw new Error(`the server's generation ${what} lacks ${field}`);
  return value;
}

/// A generation job's status as the page uses it: the text so far (cut at
/// `MAX_GENERATED_CHARS`), words, tokens and seconds, all required.
export function cleanGenerationStatus(status) {
  return {
    text: required('status', status, 'text', 'string').slice(0, MAX_GENERATED_CHARS),
    words: required('status', status, 'done', 'count'),
    tokens: required('status', status, 'total', 'count'),
    elapsedSeconds: required('status', status, 'elapsed_seconds', 'count'),
  };
}

/// A finished generation in the shape the local worker answers with.
export function cleanGenerationResult(result) {
  return {
    text: required('result', result, 'text', 'string').slice(0, MAX_GENERATED_CHARS),
    wordCount: required('result', result, 'word_count', 'count'),
    tokensGenerated: required('result', result, 'tokens_generated', 'count'),
    stopReason: required('result', result, 'stop_reason', 'reason'),
    elapsedSeconds: required('result', result, 'elapsed_seconds', 'count'),
    tokensPerSecond: required('result', result, 'tokens_per_second', 'count'),
  };
}

/// The one place a session id becomes part of a request path, so an id
/// from anywhere (the server, a stored record, a project file) can only
/// ever be one path segment.
function sessionPath(sessionId, rest = '') {
  return `/session/${encodeURIComponent(sessionId)}${rest}`;
}

export class RemoteBackend extends Backend {
  constructor({ baseUrl, token, onFatalError } = {}) {
    super();
    this.baseUrl = (baseUrl || '').replace(/\/+$/, '');
    this.token = token || '';
    this.onFatalError = onFatalError || (() => {});
    this.streamHandlers = new Map();
    this.sessionId = null;
    this.abortController = null;
    this.smoothedLoss = null;
    this.lastSyncStep = 0;
    this.syncEveryStep = 1000;
    this.idleTimeoutSeconds = 0;
    this.pingTimer = null;
    this.remoteOnly = false;
    this.remoteModelConfig = null;
    this.remoteModelCreated = null;
    /// The session a generation is running on, for Stop.
    this.generatingSession = null;
    /// A client-side guard: true while the server has a run going on this
    /// session. Written only by startTraining, reattach, setSession(null) and
    /// handleStopped. It goes away with the shared session state machine
    /// (consolidation plan, phase 3), which owns the run state.
    this.running = false;
  }

  call(type, payload = {}) {
    switch (type) {
      case 'train':
        return this.startTraining(payload);
      case 'stop':
        if (payload.target === 'train') return this.stopTraining();
        if (payload.target === 'generate') return this.stopGenerating();
        return Promise.reject(new Error('stop needs a target: train or generate'));
      case 'generate':
        return this.generate(payload);
      case 'health':
        return this.health();
      case 'machine':
        return this.getJson('/machine');
      case 'kernel-benchmark':
        return this.kernelBenchmark(payload, payload.onStatus);
      case 'reattach':
        return this.reattach(payload.sessionId);
      case 'recover':
        return this.recover(payload);
      case 'update-training-settings':
        // The server's job is fixed once started. What lives on this side:
        // how often its weights are fetched, and how long it may go
        // without hearing from this page.
        if (Number(payload.autosaveFrequencySteps) > 0) {
          this.syncEveryStep = Math.floor(Number(payload.autosaveFrequencySteps));
        }
        if (Number(payload.remoteIdleTimeoutSeconds) >= 0 && payload.remoteIdleTimeoutSeconds !== undefined) {
          this.idleTimeoutSeconds = Math.floor(Number(payload.remoteIdleTimeoutSeconds));
          if (this.sessionId) {
            this.applyIdleTimeout().catch(() => {});
            this.startPing();
          }
        }
        return this.pushLiveSettings(payload);
      default:
        return Promise.reject(
          new Error(`"${type}" is not supported by a remote training backend`),
        );
    }
  }

  /// Tells a run in flight about the settings that can change under it. Only
  /// choices the user actually made are sent: a batch size only when one was
  /// typed (the measured fallback belongs to this browser's GPU, not the
  /// server's), a learning rate only when Auto is off.
  async pushLiveSettings(payload) {
    if (!this.sessionId || !this.running) return {};
    const patch = {};
    if (payload.batchSizeTyped && payload.batchSize > 0) patch.batch_size = payload.batchSize;
    if (payload.autoLearningRate === false && payload.peakLearningRate > 0) {
      patch.peak_learning_rate = payload.peakLearningRate;
    }
    if (payload.maxSteps > 0) patch.max_steps = payload.maxSteps;
    if (payload.instructionShareStart !== undefined) patch.instruction_share_start = payload.instructionShareStart;
    if (payload.instructionShareEnd !== undefined) patch.instruction_share_end = payload.instructionShareEnd;
    if (payload.sourceBalance) patch.source_balance = payload.sourceBalance;
    if (payload.boundarySampleRate !== undefined) patch.boundary_sample_rate = payload.boundarySampleRate;
    if (payload.metricsEvery !== undefined) patch.metrics_every = Math.max(0, Math.floor(Number(payload.metricsEvery) || 0));
    if (!Object.keys(patch).length) return {};
    const applied = await this.postJson(sessionPath(this.sessionId, '/train/settings'), patch);
    return { peakLr: applied.peak_learning_rate };
  }

  onStream(type, handler) {
    this.streamHandlers.set(type, handler);
  }

  emit(type, data) {
    // A call still in flight on a replaced backend has nothing more to tell.
    if (this.closed) return;
    const handler = this.streamHandlers.get(type);
    if (handler) handler({ type, ...data });
  }

  authHeaders() {
    return this.token ? { Authorization: `Bearer ${this.token}` } : {};
  }

  /// Without this, an empty Server URL turns `fetch(\`${this.baseUrl}${path}\`)`
  /// into a same-origin relative request — against the page's own site,
  /// not a server at all — which fails with a confusing "not valid
  /// JSON" error (GitHub Pages' own 404 page starts with `<!DOCTYPE`)
  /// instead of saying what's actually wrong.
  ensureConfigured() {
    if (!this.baseUrl) throw new Error('no remote server URL is set');
  }

  /// The one place a request to the server is made: its address, its token,
  /// and the same wording when it cannot be reached (the id in the path elided).
  async request(method, path, body) {
    this.ensureConfigured();
    const headers = { ...this.authHeaders() };
    const init = { method, headers };
    if (body !== undefined) {
      headers['Content-Type'] = 'application/json';
      init.body = JSON.stringify(body);
    }
    try {
      return await fetch(`${this.baseUrl}${path}`, init);
    } catch (error) {
      const named = path.replace(/\/(session|library)\/[^/]+/, '/$1/…');
      throw new Error(`could not reach the remote server (${method} ${named}): ${(error && error.message) || error}`);
    }
  }

  async postJson(path, body) {
    return this.readJsonResponse(await this.request('POST', path, body));
  }

  async getJson(path) {
    return this.readJsonResponse(await this.request('GET', path));
  }

  async readJsonResponse(res) {
    const text = await res.text();
    let json;
    try {
      json = text ? JSON.parse(text) : {};
    } catch {
      throw new Error(
        res.ok
          ? 'the remote server sent back something that was not JSON'
          : `remote server returned HTTP ${res.status}${text ? `: ${text.slice(0, 200)}` : ''}`,
      );
    }
    if (!res.ok) {
      const refused = res.status === 401 || res.status === 403;
      const error = new Error(refused
        ? `the server refused the token (HTTP ${res.status}): check the Remote server token`
        : json.error || `remote server returned HTTP ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return json;
  }

  /// Tells the server how long it may go without hearing from this page
  /// before it stops and saves. Sent again whenever the setting changes.
  async applyIdleTimeout() {
    await this.postJson('/settings', { idle_timeout_seconds: this.idleTimeoutSeconds });
  }

  /// The pings that keep the server's idle timer from running out. Several
  /// per timeout, so one lost ping is not a stop.
  startPing() {
    this.stopPing();
    if (this.closed) return;
    if (!(this.idleTimeoutSeconds > 0)) return;
    const every = Math.max(1000, (this.idleTimeoutSeconds * 1000) / 4);
    this.pingTimer = setInterval(() => {
      fetch(`${this.baseUrl}/health`, { headers: this.authHeaders() }).catch(() => {});
    }, every);
  }

  /// Ends everything this backend does on its own: following a run's
  /// progress and the keep-alive ping. The run itself goes on on the server.
  close() {
    this.closed = true;
    if (this.abortController) this.abortController.abort();
    this.stopPing();
  }

  stopPing() {
    if (this.pingTimer) clearInterval(this.pingTimer);
    this.pingTimer = null;
  }

  /// The session this page is attached to, remembered by the project so a
  /// reload can find the run again.
  setSession(sessionId) {
    // A replaced backend must not overwrite the page's record of its session.
    if (this.closed) return;
    this.sessionId = sessionId;
    if (!sessionId) this.running = false;
    this.sourcesErrorShown = false;
    if (sessionId) this.startPing();
    else this.stopPing();
    this.emit('remote-session', {
      sessionId, url: this.baseUrl, remoteOnly: this.remoteOnly,
      remoteModelConfig: this.remoteModelConfig,
      remoteModelCreated: this.remoteModelCreated,
    });
  }

  /// The server's run was stopped or deleted from outside this page's own
  /// follow: stop following it, download nothing, and say so once.
  release(sessionId) {
    if (this.closed || this.sessionId !== sessionId) return false;
    if (this.abortController) this.abortController.abort();
    this.running = false;
    this.remoteOnly = false;
    this.remoteModelConfig = null;
    this.remoteModelCreated = null;
    this.setSession(null);
    this.emit('remote-released', { sessionId });
    return true;
  }

  async listRuns() {
    return cleanRuns(await this.listSessions());
  }

  /// Every document the server's library holds, cleaned.
  async listLibrary() {
    return cleanLibrary(await this.getJson('/library'));
  }

  /// An id from a server is one path segment, whatever it contains.
  async deleteLibraryDocument(id) {
    await this.readJsonResponse(await this.request('DELETE', `/library/${encodeURIComponent(id)}`));
  }

  async stopSession(sessionId) {
    await this.postJson(sessionPath(sessionId, '/train/stop'), {});
  }

  async removeSession(sessionId) {
    await this.readJsonResponse(await this.request('DELETE', sessionPath(sessionId)));
  }

  /// Starts a job on the server and follows it until it ends: one request
  /// starts it, short polls read how far it has got (each request is short, so a
  /// tunnel that cuts long requests cannot cut it). `onStatus` is told every
  /// status that is not the end. Returns the job's result.
  async runJob(kind, body, onStatus, sessionId = this.sessionId) {
    const followed = sessionId === this.sessionId;
    return this.pollJob(sessionPath(sessionId, `/${kind}`), kind, body, onStatus, () => followed && this.sessionId !== sessionId);
  }

  /// Time this server's kernels. A job of the device, not of a session, so
  /// it needs no model and no session. Rows come back in the shape the
  /// local CPU benchmark uses.
  async kernelBenchmark({ cases, attention, runs }, onStatus = () => {}) {
    return this.pollJob('/benchmark/kernels', 'kernel benchmark', { cases, attention, runs }, onStatus, () => false);
  }

  /// Start the job at `path` and poll it until it ends. `left` says the
  /// page no longer follows what the job is for.
  async pollJob(path, kind, body, onStatus, left) {
    await this.postJson(path, body);
    let failures = 0;
    for (;;) {
      await new Promise((resolve) => setTimeout(resolve, JOB_POLL_MS));
      if (this.closed || left()) throw new Error(`${kind} was left`);
      let status;
      try {
        status = await this.getJson(path);
        failures = 0;
      } catch (error) {
        if (++failures >= JOB_POLL_FAILURES) {
          throw new Error(`could not read the ${kind} status (GET ${path}): ${(error && error.message) || error}`);
        }
        continue;
      }
      if (status.state === 'done') return status.result;
      if (status.state === 'failed') throw new Error(status.error);
      onStatus(status);
    }
  }

  async learnVocabulary(vocabSize, tokenizer) {
    this.emit('remote-phase', { text: 'Learning the vocabulary on the server…' });
    return this.runJob('vocabulary', { vocab_size: vocabSize, tokenizer }, (status) =>
      this.emit('remote-phase', { text: vocabularyPhaseText(status) }));
  }

  /// Generates from the model a session holds, on the server's CPU, and hands
  /// the text on as it arrives in the same events the local worker sends.
  /// The answer has the local worker's shape.
  async generate({
    sessionId, prompt, extraContext = '', temperature, topK, topP, minP = 0, repetitionPenalty, seed,
    maxTokens = 0, coreLoops = 0,
  }) {
    if (!sessionId) throw new Error('the server holds no model to generate from yet — train one on it first');
    this.generatingSession = sessionId;
    let shown = 0;
    const show = (text) => {
      if (text.length > shown) this.emit('generate-piece', { piece: text.slice(shown) });
      shown = Math.max(shown, text.length);
    };
    try {
      const result = await this.runJob('generate', {
        prompt,
        extra_context: extraContext,
        temperature,
        top_k: topK,
        top_p: topP,
        min_p: minP,
        repetition_penalty: repetitionPenalty,
        seed,
        max_tokens: maxTokens,
        core_loops: coreLoops,
      }, (raw) => {
        const status = cleanGenerationStatus(raw);
        show(status.text);
        this.emit('generate-progress', {
          words: status.words,
          tokens: status.tokens,
          elapsedSeconds: status.elapsedSeconds,
          tokensPerSecond: status.elapsedSeconds > 0 ? status.tokens / status.elapsedSeconds : 0,
        });
      }, sessionId);
      const answer = cleanGenerationResult(result);
      show(answer.text);
      return answer;
    } finally {
      this.generatingSession = null;
    }
  }

  async stopGenerating() {
    if (!this.generatingSession) return { stopping: false };
    await this.postJson(sessionPath(this.generatingSession, '/generate/stop'), {});
    return { stopping: true };
  }

  async listSessions() {
    return this.getJson('/sessions');
  }

  /// The one way back to a run: asks the server what it has and follows
  /// what is there. A run still training is picked up with its settings and
  /// loss curve; a run that finished while this page was away is pulled if it
  /// is ahead of the local model (`localStep`); the session this project last
  /// used (`knownSessionId`) is reattached even when only its snapshot is left.
  async recover({
    knownSessionId = null, sessionId = null, localStep = 0, remoteOnly = false,
    remoteModelConfig = null, remoteModelCreated = null,
  } = {}) {
    this.remoteOnly = Boolean(remoteOnly);
    this.remoteModelConfig = remoteModelConfig;
    this.remoteModelCreated = remoteModelCreated;
    const sessions = await this.listSessions();
    const training = sessions.find((run) => run.state === 'training');
    const known = knownSessionId && sessions.find((run) => run.id === knownSessionId);
    const finished = sessions.find((run) => run.state === 'finished' && (run.step ?? 0) > localStep);
    const asked = sessionId && sessions.find((run) => run.id === sessionId);
    if (sessionId && !asked) return { state: 'gone' };
    const pick = asked || training || known || finished;
    if (!pick) return { state: 'none' };
    this.announceRunHistory(pick);
    return this.reattach(pick.id);
  }

  /// A page that was closed during a run comes back here. The snapshot is
  /// fetched first, whatever state the session is in: the server's memory
  /// if it is still training, its volume if it stopped for silence. A run
  /// still going is then followed again; anything else is released.
  async reattach(sessionId) {
    this.ensureConfigured();
    let res;
    try {
      res = await fetch(`${this.baseUrl}${sessionPath(sessionId)}`, { headers: this.authHeaders() });
    } catch (error) {
      throw new Error(`could not reach the remote server: ${(error && error.message) || error}`);
    }
    if (res.status === 404) {
      this.emit('remote-session', { sessionId: null, url: this.baseUrl });
      return { state: 'gone' };
    }
    const status = await this.readJsonResponse(res);
    if (!this.remoteOnly || status.state !== 'training') await this.syncCheckpoint(sessionId, status.step ?? 0, { final: status.state !== 'training' });
    if (status.state === 'training') {
      this.lastSyncStep = status.step ?? 0;
      this.running = true;
      this.setSession(sessionId);
      await this.applyIdleTimeout().catch(() => {});
      this.connectEvents(sessionId);
      return { state: 'training', step: status.step };
    }
    if (status.state === 'snapshot') {
      // Retain the checkpoint and CUDA optimizer sidecar for the next run.
      this.emit('remote-session', { sessionId: null, lastSessionId: sessionId, url: this.baseUrl });
      return { state: 'snapshot', step: status.step };
    }
    if (this.remoteOnly && status.state === 'ready') {
      this.setSession(sessionId);
      return { state: 'ready', step: status.step };
    }
    // Keep a finished session available until the next session has reused it.
    this.emit('remote-session', { sessionId: null, lastSessionId: sessionId, url: this.baseUrl });
    return { state: status.state, step: status.step };
  }

  async health() {
    this.ensureConfigured();
    let res;
    try {
      res = await fetch(`${this.baseUrl}/health`, { headers: this.authHeaders() });
    } catch (error) {
      throw new Error(`could not reach the remote server: ${(error && error.message) || error}`);
    }
    return this.readJsonResponse(res);
  }

  /// `payload.checkpointBase64` is the local model's current checkpoint
  /// (see app.js's `startRemoteTraining` — it always exports one first,
  /// since a model is guaranteed to exist locally by the time Train is
  /// pressed) and `payload.sources` the corpus snapshot, both uploaded
  /// once here — see the module doc on why this is job-based.
  async startTraining(payload) {
    const {
      checkpointBase64, config = null, remoteOnly = false, resumeRemoteOnly = false,
      sources = [], batchSize, peakLearningRate, maxSteps, autosaveFrequencySteps,
      learnVocabulary = false, vocabSize = 0, tokenizer, metricsEvery = 0, idleTimeoutSeconds = 0, reuseFrom = null,
      instructionShareStart = 0, instructionShareEnd = 0, sourceBalance = 'even', boundarySampleRate = null,
      stageStartStep = 0,
    } = payload;
    this.remoteOnly = Boolean(remoteOnly);
    if (resumeRemoteOnly && !this.sessionId) {
      throw new Error('The server-side model session is no longer available. Reconnect to the server that owns this model before continuing.');
    }
    this.idleTimeoutSeconds = Math.max(0, Math.floor(Number(idleTimeoutSeconds) || 0));
    this.syncEveryStep = Math.max(1, Number(autosaveFrequencySteps) || 1000);
    this.lastSyncStep = 0;
    this.smoothedLoss = null;
    // The session is made from the checkpoint alone; the corpus follows
    // in pieces, since a real one is far larger than one request may be.
    if (config) this.remoteModelConfig = config;
    if (!(resumeRemoteOnly && this.remoteOnly && this.sessionId)) {
      this.emit('remote-phase', { text: 'Creating the model on the server…' });
    }
    const created = resumeRemoteOnly && this.remoteOnly && this.sessionId
      ? { sessionId: this.sessionId, have: [] }
      : await this.postJson('/session', {
      ...(config ? { config } : { checkpoint_base64: checkpointBase64 }),
      sources: [],
      // The server may still hold the last run's text: it says which
      // sources it has, and only the others go up.
      reuse_from: reuseFrom,
      keep_ids: sources.map((s) => s.id),
    });
    if (config) this.remoteModelCreated = { vocab_size: created.vocab_size, params: created.params };
    if (reuseFrom) await this.deleteSession(reuseFrom, { keepCorpus: true }).catch(() => {});
    const have = new Map((created.have || []).map((h) => [h.id, h]));
    this.setSession(created.sessionId);
    try {
      await this.applyIdleTimeout();
      const missing = sources.filter((s) => {
        const there = have.get(s.id);
        return !there || there.chars !== expectedLength(s)
          || there.subject !== (s.subject || '') || there.weight !== Math.fround(s.weight ?? 1);
      });
      const pieces = splitSources(missing, SOURCE_UPLOAD_CHARS);
      if (!pieces.length) this.emit('remote-phase', { text: 'The corpus is already on the server' });
      for (let i = 0; i < pieces.length; i++) {
        const stored = pieces[i].filter((s) => s.library).length;
        this.emit('remote-phase', {
          text: `Corpus batch ${i + 1} of ${pieces.length}: ${pieces[i].length - stored} uploaded, ${stored} from the server's documents`,
        });
        const reply = await this.postJson(sessionPath(this.sessionId, '/sources'), { sources: pieces[i].map(wire) });
        // A document the server built from its own copy must come out the
        // same length as the page's text; if not, the page sends the text.
        const built = new Map(((reply && reply.built) || []).map((b) => [b.id, b.chars]));
        const wrong = pieces[i].filter((s) => s.library && built.get(s.id) !== s.expectedChars);
        if (wrong.length) {
          this.emit('remote-phase', { text: `${wrong.length} documents differ from the server's copy — uploading them` });
          for (const group of splitSources(wrong.map((s) => ({ ...s, library: undefined, text: s.fullText })), SOURCE_UPLOAD_CHARS)) {
            await this.postJson(sessionPath(this.sessionId, '/sources'), { sources: group.map(wire) });
          }
        }
      }
      // A new model has only the byte-level vocabulary. The server learns a
      // real one from the corpus it was just sent, rebuilds the model, and
      // sends it back so this page's copy has the same vocabulary.
      if (learnVocabulary) {
        const learned = await this.learnVocabulary(vocabSize, tokenizer);
        console.info('[scriptonait] vocabulary learned on the server', learned);
        created.vocab_size = learned.vocab_size;
        created.params = learned.params;
        this.remoteModelCreated = { vocab_size: learned.vocab_size, params: learned.params };
        if (this.remoteOnly) this.setSession(this.sessionId);
        else await this.syncCheckpoint(this.sessionId, 0);
      }
      // A batch size of 0 asks the server to measure its own device and
      // choose; anything else is the one the page was given.
      let batch = batchSize;
      if (!(batch > 0)) {
        this.emit('remote-phase', { text: 'Measuring the server…' });
        const measured = await this.runJob('benchmark', {}, (status) =>
          this.emit('remote-phase', { text: benchmarkPhaseText(status) }));
        batch = measured.batch_size;
        console.info('[scriptonait] server benchmark', measured);
      }
      await this.postJson(sessionPath(this.sessionId, '/train/start'), {
        batch_size: batch,
        peak_learning_rate: peakLearningRate,
        max_steps: maxSteps,
        start_step: stageStartStep,
        idle_timeout_seconds: this.idleTimeoutSeconds,
        instruction_share_start: instructionShareStart,
        instruction_share_end: instructionShareEnd,
        source_balance: sourceBalance,
        boundary_sample_rate: boundarySampleRate,
        metrics_every: metricsEvery,
      });
    } catch (error) {
      await this.deleteSession(this.sessionId).catch(() => {});
      this.remoteOnly = false;
      this.remoteModelConfig = null;
      this.remoteModelCreated = null;
      this.setSession(null);
      throw error;
    }
    this.running = true;
    this.connectEvents(this.sessionId);
    return { started: true, sessionId: this.sessionId, created };
  }

  async stopTraining() {
    // Stop is the user's own action: it is sent whenever a session is followed,
    // whatever this side believes, and the server's answer is shown.
    if (!this.sessionId) return { stopping: false };
    await this.postJson(sessionPath(this.sessionId, '/train/stop'), {});
    return { stopping: true };
  }

  /// `keepCorpus`: leave the stored text on the server, for the next run to
  /// start from.
  async deleteSession(sessionId, { keepCorpus = false } = {}) {
    await fetch(`${this.baseUrl}${sessionPath(sessionId)}${keepCorpus ? '?keep_corpus=true' : ''}`, {
      method: 'DELETE',
      headers: this.authHeaders(),
    });
  }

  /// Pulls the session's current weights and hands them to app.js as a
  /// `remote-checkpoint` event — the bridge that keeps a local, usable
  /// copy of a remotely-trained model, at the same cadence the Settings
  /// tab's own Autosave Frequency already governs for local runs (no
  /// second, hidden copy of that setting).
  /// A model built on the server is downloaded too, so it is on file; the
  /// page decides whether it also loads (`serverModel`), since it may be
  /// larger than the browser can hold. `final` marks the run's last one.
  /// The server's model for `sessionId`, written straight to `sink` (a
  /// writable file stream) as it arrives, so a model larger than this page
  /// can hold in memory still reaches a file. Without a stream, the bytes.
  /// Resolves to the number of bytes written.
  async downloadCheckpoint(sessionId, sink = null) {
    this.ensureConfigured();
    const res = await fetch(`${this.baseUrl}${sessionPath(sessionId, '/checkpoint')}`, { headers: this.authHeaders() });
    if (!res.ok) throw new Error(`could not fetch the model from the server (HTTP ${res.status})`);
    if (!sink) return res.arrayBuffer();
    let written = 0;
    const counter = new TransformStream({
      transform(chunk, controller) {
        written += chunk.byteLength;
        controller.enqueue(chunk);
      },
    });
    await res.body.pipeThrough(counter).pipeTo(sink);
    if (written === 0) throw new Error('the server sent an empty model');
    return written;
  }

  async syncCheckpoint(sessionId, step, { final = false } = {}) {
    const res = await fetch(`${this.baseUrl}${sessionPath(sessionId, '/checkpoint')}`, {
      headers: this.authHeaders(),
    });
    if (!res.ok) throw new Error(`could not fetch the remote checkpoint (HTTP ${res.status})`);
    const bytes = await res.arrayBuffer();
    if (bytes.byteLength === 0) throw new Error('the remote checkpoint was empty');
    this.emit('remote-checkpoint', { step, bytes, serverModel: this.remoteOnly, final });
  }

  /// Follows a run's progress stream and keeps following it through a bad
  /// connection: a dropped or silent stream is reopened with backoff until
  /// the run reports that it stopped, the session is gone, or this page
  /// moves on to another session. Each reopen first refills the loss curve
  /// from the server, so steps missed while away still show.
  async connectEvents(sessionId) {
    // A call still in flight when the page replaced this backend.
    if (this.closed) return;
    if (this.abortController) this.abortController.abort();
    const controller = new AbortController();
    this.abortController = controller;
    const following = () => !controller.signal.aborted && this.sessionId === sessionId;
    this.streamOpens = 0;
    this.lastEventAt = Date.now();
    // While the stream says nothing, the run is read from the server's own
    // record, so the page keeps showing its step and loss.
    const poller = setInterval(() => {
      if (following() && Date.now() - this.lastEventAt > STREAM_QUIET_MS) {
        this.readRecord(sessionId).catch(() => {});
      }
    }, STREAM_POLL_MS);
    controller.signal.addEventListener('abort', () => clearInterval(poller), { once: true });
    let attempt = 0;
    while (following()) {
      if (attempt > 0) {
        this.emit('remote-connection', { state: 'lost', attempt, reason: this.streamLostReason });
        await this.waitToRetry(attempt, controller.signal);
        if (!following()) return;
        const back = await this.refreshAfterReconnect(sessionId).catch(() => 'retry');
        if (back === 'gone' || back === 'refused') return;
        if (back === 'retry') { attempt++; continue; }
      }
      const result = await this.readEvents(sessionId, controller).catch((error) => error);
      if (!following()) return;
      if (result === 'stopped') return;
      if (refusedAccess(result)) {
        this.refuseAccess();
        return;
      }
      if (result && result.status === 404) {
        // No live stream: the run ended without a closing event this page
        // could read (a snapshot left by the idle timeout, or nothing).
        const after = await this.reattach(sessionId).catch(() => null);
        if (!after) { attempt++; continue; }
        if (after.state === 'gone') this.stopFollowing(after.step ?? 0, RUN_GONE);
        else if (after.state !== 'training') this.stopFollowing(after.step ?? 0, 'the run ended while the connection was down');
        return;
      }
      if (result === 'received') attempt = 0;
      attempt++;
    }
  }

  /// One open of the progress stream. Resolves 'stopped' once the run says it
  /// ended, 'received' if events came before the stream closed, 'closed'
  /// otherwise; rejects on a network failure. A stream that goes quiet for
  /// longer than the server's keep-alive allows is treated as dropped.
  async readEvents(sessionId, controller) {
    const attemptAbort = new AbortController();
    const onAbort = () => attemptAbort.abort();
    controller.signal.addEventListener('abort', onAbort, { once: true });
    let silence = null;
    const armSilence = () => {
      clearTimeout(silence);
      silence = setTimeout(() => {
        this.streamLostReason = `nothing arrived for ${STREAM_SILENCE_MS / 1000} s`;
        attemptAbort.abort();
      }, STREAM_SILENCE_MS);
    };
    let received = false;
    try {
      armSilence();
      const res = await fetch(`${this.baseUrl}${sessionPath(sessionId, '/train/events')}`, {
        headers: this.authHeaders(),
        signal: attemptAbort.signal,
      });
      if (!res.ok || !res.body) {
        const error = new Error(`could not open the training-progress stream (HTTP ${res.status})`);
        error.status = res.status;
        throw error;
      }
      this.emit('remote-connection', { state: 'connected', again: this.streamOpens++ > 0 });
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      for (;;) {
        armSilence();
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let sep;
        while ((sep = buffer.indexOf('\n\n')) >= 0) {
          const rawEvent = buffer.slice(0, sep);
          buffer = buffer.slice(sep + 2);
          const kind = await this.handleSseEvent(rawEvent, sessionId);
          if (kind) received = true;
          if (kind === 'train-stopped') return 'stopped';
        }
      }
      this.streamLostReason = 'the server closed the stream';
      return received ? 'received' : 'closed';
    } catch (error) {
      if (error && error.status) throw error;
      if (!attemptAbort.signal.aborted) this.streamLostReason = (error && error.message) || 'the connection closed';
      return received ? 'received' : 'closed';
    } finally {
      clearTimeout(silence);
      controller.signal.removeEventListener('abort', onAbort);
    }
  }

  /// Waits before the next reopen: doubling from one second up to half a
  /// minute, cut short when the browser reports it is back online.
  waitToRetry(attempt, signal) {
    const delay = Math.min(RETRY_MAX_MS, RETRY_BASE_MS * 2 ** Math.min(attempt - 1, 10));
    return new Promise((resolve) => {
      const done = () => {
        clearTimeout(timer);
        globalThis.removeEventListener?.('online', done);
        signal.removeEventListener('abort', done);
        resolve();
      };
      const timer = setTimeout(done, delay);
      globalThis.addEventListener?.('online', done);
      signal.addEventListener('abort', done);
    });
  }

  /// Asks the server about the run before its stream is reopened. Returns
  /// 'gone' when the server no longer has it, 'refused' when it rejects the
  /// token, 'retry' when it could not be reached, and 'ok' after refilling
  /// the loss curve.
  async refreshAfterReconnect(sessionId) {
    let sessions;
    try {
      sessions = await this.listSessions();
    } catch (error) {
      if (!refusedAccess(error)) return 'retry';
      this.refuseAccess();
      return 'refused';
    }
    const run = sessions.find((s) => s.id === sessionId);
    if (!run) {
      this.setSession(null);
      this.stopFollowing(0, RUN_GONE);
      return 'gone';
    }
    this.announceRunHistory(run);
    return 'ok';
  }

  /// The run's curve and newest step from the server's record, without its
  /// settings, which the page may be editing.
  async readRecord(sessionId) {
    const run = (await this.listSessions()).find((s) => s.id === sessionId);
    if (!run || run.state !== 'training') return;
    this.announceRunHistory({ ...run, settings: null });
  }

  /// A run's loss curve and settings, as the server reports them, go back
  /// on the page; the smoothed loss continues from its last point.
  announceRunHistory(run) {
    if (!run.history || !run.history.length) return;
    // The curve is smoothed here, once, the same way a live step is, and the
    // live smoothing carries on from its last point: a curve smoothed one way
    // and continued another shows a jump where they meet.
    let smoothed = null;
    const history = run.history.map((point) => {
      smoothed = smoothLoss(smoothed, point.loss);
      return { ...point, smoothed };
    });
    this.smoothedLoss = smoothed;
    this.emit('remote-recovered', { settings: run.settings, history, latest: run.latest });
    // The newest step, as if its event had arrived.
    if (run.latest && run.latest.step > (this.lastProgressStep ?? -1)) this.handleProgress(run.latest, this.sessionId);
    if (run.metrics) this.announceMetrics(run.metrics);
  }

  /// The server's held-out loss, and the loss on training text drawn the same
  /// way, at the step it measured them.
  announceMetrics({ step, validationLoss, trainingProbe }) {
    if (!Number.isFinite(validationLoss)) return;
    this.emit('remote-metrics', {
      step,
      validationLoss,
      trainingProbe: Number.isFinite(trainingProbe) ? trainingProbe : -1,
    });
  }

  /// The page stops following a run that ended without a closing event.
  stopFollowing(step, reason) {
    this.emit('train-stopped', { step, reason });
  }

  /// A rejected token is not a bad connection: retrying cannot fix it.
  refuseAccess() {
    this.onFatalError('the remote server refused the token — check Remote server settings');
  }

  async handleSseEvent(rawEvent, sessionId) {
    const dataLines = rawEvent
      .split('\n')
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).replace(/^ /, ''));
    this.lastEventAt = Date.now();
    if (dataLines.length === 0) return null; // a ":missed some events" comment line
    let event;
    try {
      event = JSON.parse(dataLines.join('\n'));
    } catch {
      return null;
    }
    if (event.type === 'train-progress') this.handleProgress(event, sessionId);
    else if (event.type === 'train-phase') this.emit('remote-phase', { text: String(event.text || '') });
    else if (event.type === 'train-metrics') this.announceMetrics(event);
    else if (event.type === 'train-stopped') await this.handleStopped(event, sessionId);
    return event.type || null;
  }

  /// Fills in the field `app.js`'s existing `onStream('train-progress',
  /// ...)` handler reads that the server doesn't send (`smoothedLoss` — the
  /// same 0.9/0.1 EMA worker.js itself uses; the batch's `sources` come from
  /// the server, as they do from a local run)
  /// so that handler runs unmodified whether the event came from the
  /// worker or from here.
  handleProgress(event, sessionId) {
    if (!Array.isArray(event.sources)) {
      if (!this.sourcesErrorShown) {
        this.sourcesErrorShown = true;
        this.onFatalError('the remote server sent a progress event without its batch — it is older than this page');
      }
      return;
    }
    this.lastProgressStep = event.step;
    this.smoothedLoss = smoothLoss(this.smoothedLoss, event.loss);
    this.emit('train-progress', {
      step: event.step,
      loss: event.loss,
      smoothedLoss: this.smoothedLoss,
      lr: event.lr,
      gradNorm: event.gradNorm,
      elapsedSeconds: event.elapsedSeconds,
      tokensPerSecond: event.tokensPerSecond,
      fractionDone: event.fractionDone,
      sources: cleanDraws(event.sources),
    });
    if (event.step - this.lastSyncStep >= this.syncEveryStep) {
      this.lastSyncStep = event.step;
      this.syncCheckpoint(sessionId, event.step).catch((error) => {
        console.warn('[scriptonait] periodic remote checkpoint sync failed', error);
      });
    }
  }

  async handleStopped(event, sessionId) {
    if (this.sessionId === sessionId) this.running = false;
    this.emit('remote-phase', {
      text: `Stopped at step ${Number(event.step).toLocaleString()}: ${event.reason}. Downloading the model from the server…`,
    });
    try {
      await this.syncCheckpoint(sessionId, event.step, { final: true });
    } catch (error) {
      console.warn('[scriptonait] could not pull the final remote checkpoint', error);
      this.emit('remote-download-failed', { step: event.step, error: (error && error.message) || String(error) });
    }
    this.emit('train-stopped', { step: event.step, reason: event.reason });
    if (this.remoteOnly) {
      // Keep the server-owned weights and session alive so the next run
      // can continue from this checkpoint without downloading it.
      this.setSession(sessionId);
      return;
    }
    await this.deleteSession(sessionId, { keepCorpus: true }).catch(() => {});
    this.emit('remote-session', { sessionId: null, lastSessionId: sessionId, url: this.baseUrl });
    if (this.sessionId === sessionId) this.setSession(null);
  }
}
