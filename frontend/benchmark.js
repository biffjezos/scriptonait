/// The Benchmark tab: runs on request, shows the rows, keeps the last
/// result per target. Nothing here knows about workers, servers or
/// storage; the page hands in functions for those.
///
/// A row is `{backend, id, variant, shape, medianMs, rate, unit, maxError}`,
/// the one shape every backend reports (see llm_core::bench).

const COLUMNS = [
  ['backend', (r) => r.backend],
  ['case', (r) => r.id],
  ['variant', (r) => r.variant || ''],
  ['shape', (r) => r.shape],
  ['ms', (r) => r.medianMs.toFixed(2)],
  ['rate', (r) => `${r.rate.toFixed(r.rate >= 100 ? 0 : 2)} ${r.unit}`],
  ['error', (r) => (r.maxError == null ? '' : r.maxError.toExponential(1))],
];

/// The fastest row of each (backend, case, shape) among rows whose result
/// matched the reference. A fast wrong variant is never marked.
export function fastest(rows, tolerance = 1e-2) {
  const best = new Map();
  for (const row of rows) {
    if (row.variant == null) continue;
    if (row.maxError != null && !(row.maxError <= tolerance)) continue;
    const key = `${row.backend}|${row.id}|${row.shape}`;
    const current = best.get(key);
    if (!current || row.medianMs < current.medianMs) best.set(key, row);
  }
  return new Set(best.values());
}

/// The variant that wins most shapes of one backend and case, ties going
/// to the one with the lower total time; what a device would be set to.
export function chosenVariant(rows, backend, id) {
  const wins = new Map();
  const total = new Map();
  for (const row of rows) {
    if (row.backend !== backend || row.id !== id || row.variant == null) continue;
    total.set(row.variant, (total.get(row.variant) || 0) + row.medianMs);
  }
  for (const row of fastest(rows.filter((r) => r.backend === backend && r.id === id))) {
    wins.set(row.variant, (wins.get(row.variant) || 0) + 1);
  }
  const names = [...total.keys()].filter((v) => wins.has(v));
  names.sort((a, b) => wins.get(b) - wins.get(a) || total.get(a) - total.get(b));
  return names[0] || null;
}

export function renderRows(table, rows) {
  const doc = table.ownerDocument;
  table.textContent = '';
  const head = doc.createElement('tr');
  for (const [name] of COLUMNS) {
    const th = doc.createElement('th');
    th.textContent = name;
    head.appendChild(th);
  }
  table.appendChild(head);
  const marked = fastest(rows);
  for (const row of rows) {
    const tr = doc.createElement('tr');
    if (marked.has(row)) tr.className = 'bench-fastest';
    for (const [, cell] of COLUMNS) {
      const td = doc.createElement('td');
      td.textContent = cell(row);
      tr.appendChild(td);
    }
    table.appendChild(tr);
  }
}

/// `targets` maps a name ('here', 'server') to `{button, run, load, save}`:
/// `run()` resolves to rows, `load()` to the stored rows (or null), `save(rows)`
/// stores them. `notice` reports starts, ends and failures.
export function createBenchmarkTab({ table, targets, notice, onBusy = () => {} }) {
  let busy = false;
  const byTarget = {};

  /// Every target's last rows, together, so here and the server sit side by side.
  function show(name, rows) {
    byTarget[name] = rows;
    renderRows(table, Object.values(byTarget).flat());
  }

  async function run(name) {
    if (busy) return;
    const target = targets[name];
    busy = true;
    onBusy(true);
    notice(`Benchmarking ${name}…`, 'info', name);
    try {
      const rows = await target.run();
      await target.save(rows);
      show(name, rows);
      notice(`Benchmark of ${name} done.`, 'success', name);
    } catch (error) {
      notice(`Benchmark failed: ${(error && error.message) || error}`, 'error', name);
    } finally {
      busy = false;
      onBusy(false);
    }
  }

  for (const [name, target] of Object.entries(targets)) {
    target.button.addEventListener('click', () => run(name));
  }

  /// Show what a target stored last, without measuring.
  async function restore(name) {
    const rows = await targets[name].load();
    if (rows) show(name, rows);
  }

  return { run, restore, rows: () => Object.values(byTarget).flat() };
}
