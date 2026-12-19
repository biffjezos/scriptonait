/// What a machine can run, as the page reads it. A server reports the same
/// shape (`GET /machine`, see llm-server's machine.rs); this builds it for
/// the browser the page is open in, and turns either into the options of a
/// Backend select, so Local and Remote go through one check.
///
/// Report: `{host, backends: [{backend, train: Role, infer: Role,
/// devices: [{name, adapter}], compute_class}]}`, a Role being
/// `{supported, reason: {code, text} | null}`.

export const LABELS = { wgpu: 'WebGPU', cuda: 'CUDA', cpu: 'CPU' };

const yes = () => ({ supported: true, reason: null });
const no = (code, text) => ({ supported: false, reason: { code, text } });

/// This browser: WebGPU if it handed out a hardware adapter, and the wasm
/// CPU for generation. `adapter` is what `navigator.gpu.requestAdapter()`
/// returned (or null), `userAgent` for diagnostics only.
export function browserReport(adapter, userAgent = '') {
  const info = (adapter && adapter.info) || {};
  const software = Boolean(adapter && adapter.isFallbackAdapter);
  const reason = !adapter
    ? no('webgpu_unavailable', 'this browser has no WebGPU adapter')
    : software
      ? no('software_adapter', 'the adapter is a software renderer')
      : null;
  const role = () => reason || yes();
  return {
    host: { kind: 'browser', name: 'browser', version: userAgent },
    backends: [
      {
        backend: 'wgpu',
        train: role(),
        infer: role(),
        devices: adapter ? [{ name: info.description || info.device || info.vendor || 'WebGPU adapter', adapter: software ? 'software' : 'unknown' }] : [],
        compute_class: null,
      },
      {
        backend: 'cpu',
        train: no('not_implemented', 'training runs on a GPU'),
        infer: yes(),
        devices: [],
        compute_class: null,
      },
    ],
  };
}

/// A machine that could not be asked: every backend refused, with why.
export function unreachableReport(text) {
  const refuse = () => no('unreachable', text);
  return {
    host: null,
    backends: ['cuda', 'wgpu', 'cpu'].map((backend) => ({
      backend, train: refuse(), infer: refuse(), devices: [], compute_class: null,
    })),
  };
}

/// One entry per backend in the report, for `role` ('train' or 'infer').
export function options(report, role) {
  return report.backends.map((b) => ({
    value: b.backend,
    label: LABELS[b.backend] || b.backend,
    supported: b[role].supported,
    reason: b[role].reason ? b[role].reason.text : '',
    detail: b.devices.length ? b.devices.map((d) => d.name).join(', ') : '',
  }));
}

/// Fill `select` from `opts`: unsupported entries stay listed but cannot be
/// chosen, and say why. Keeps the current value when it is still allowed,
/// otherwise takes the first allowed one. Returns the value now selected,
/// or null when nothing is allowed.
export function populate(select, opts) {
  const doc = select.ownerDocument;
  const previous = select.value;
  select.textContent = '';
  for (const o of opts) {
    const el = doc.createElement('option');
    el.value = o.value;
    el.disabled = !o.supported;
    el.textContent = o.supported ? (o.detail ? `${o.label} (${o.detail})` : o.label) : `${o.label}: ${o.reason}`;
    select.appendChild(el);
  }
  const allowed = opts.filter((o) => o.supported).map((o) => o.value);
  const next = allowed.includes(previous) ? previous : allowed[0] || null;
  select.value = next || '';
  return next;
}

/// Settings stored before Location and Backend were separate held one
/// inference device: 'gpu', 'cpu' or 'remote'.
export function migrateControls(controls) {
  const legacy = controls['inference-device'];
  if (legacy !== 'gpu' && legacy !== 'cpu') return controls;
  return {
    ...controls,
    'inference-device': 'local',
    'inference-backend': controls['inference-backend'] || (legacy === 'cpu' ? 'cpu' : 'wgpu'),
  };
}

const text = (v, max = 200) => (typeof v === 'string' ? v.slice(0, max) : '');

function cleanRole(raw) {
  if (!raw || typeof raw.supported !== 'boolean') throw new Error('a role has no supported flag');
  if (raw.supported) return yes();
  const reason = raw.reason || {};
  return no(text(reason.code, 40) || 'other', text(reason.text) || 'not available');
}

/// A server's report, checked: only the fields read here, strings clipped,
/// anything malformed refused rather than guessed at.
export function cleanReport(raw) {
  if (!raw || !Array.isArray(raw.backends)) throw new Error('the report has no backend list');
  return {
    host: raw.host ? { kind: text(raw.host.kind, 20), name: text(raw.host.name, 60), version: text(raw.host.version, 60) } : null,
    backends: raw.backends.slice(0, 8).map((b) => ({
      backend: text(b.backend, 20),
      train: cleanRole(b.train),
      infer: cleanRole(b.infer),
      devices: (Array.isArray(b.devices) ? b.devices : []).slice(0, 16).map((d) => ({
        name: text(d.name, 120),
        adapter: text(d.adapter, 20),
        memoryBytes: Number.isFinite(d.memory_bytes) && d.memory_bytes > 0 ? d.memory_bytes : null,
      })),
      compute_class: typeof b.compute_class === 'string' ? text(b.compute_class, 20) : null,
    })),
  };
}
