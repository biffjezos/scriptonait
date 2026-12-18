/// The one shape every compute backend speaks: a `{type, ...}` request in,
/// a response or a stream of `{type, ...}` events out. `app.js` depends
/// only on this — never on a `Worker`, a wasm binding, or a network call
/// directly — so which backend actually runs a request (this browser's
/// own WASM+WebGPU today; a remote machine running the same code
/// natively, later) is a setting, not a rewrite.
///
/// `LocalWasmBackend` wraps the existing Worker/postMessage plumbing.
/// `RemoteBackend` speaks the same shape over HTTP + Server-Sent Events
/// to a remote `llm-server` process instead.
export class Backend {
  /// Send one request, get one response. `transfer` names objects (an
  /// ArrayBuffer, say) to move rather than copy, exactly like
  /// `Worker.postMessage`'s own transfer list — a backend that has no
  /// such concept (a network call) is free to ignore it.
  async call(type, payload, transfer) {
    throw new Error('not implemented');
  }

  /// Register `handler` for every unsolicited `{type, ...}` event this
  /// backend delivers outside the request/response flow — training
  /// progress, log lines, GPU status. One handler per type; a second
  /// registration replaces the first, matching `call`'s single-flight
  /// shape.
  onStream(type, handler) {
    throw new Error('not implemented');
  }

  /// Stop following the run `sessionId`. Only a backend that follows a
  /// server-side run has one; every other backend has nothing to release.
  release(sessionId) {
    return false;
  }
}
