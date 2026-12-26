// The browser's Worker for the page code run under Node: the same worker
// script, on a Node thread.
import { Worker as Thread } from 'node:worker_threads';

const BOOT = `
  const { parentPort, workerData } = require('node:worker_threads');
  const { readFile } = require('node:fs/promises');
  const network = globalThis.fetch;
  // wasm-bindgen loads its module by a file: URL, which Node's fetch refuses.
  globalThis.fetch = async (url, init) => (String(url).startsWith('file:')
    ? new Response(await readFile(new URL(url)), { headers: { 'Content-Type': 'application/wasm' } })
    : network(url, init));
  globalThis.self = { postMessage: (message) => parentPort.postMessage(message) };
  const queued = [];
  const deliver = (data) => (self.onmessage ? self.onmessage({ data }) : queued.push(data));
  parentPort.on('message', deliver);
  import(workerData.url).then(() => queued.splice(0).forEach(deliver));
`;

export class Worker {
  constructor(url) {
    this.thread = new Thread(BOOT, { eval: true, workerData: { url: String(url) } });
    this.thread.on('message', (data) => this.onmessage?.({ data }));
    this.thread.on('error', (error) => this.onerror?.(error));
    this.thread.unref();
  }

  postMessage(message) {
    this.thread.postMessage(message);
  }

  terminate() {
    this.thread.terminate();
  }
}
