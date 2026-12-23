/// The Benchmark tab: runs on request, shows the rows, keeps the last
/// result per target. Nothing here knows about workers, servers or
/// storage; the page hands in functions for those.
///
/// A row is a benchmark result as every backend reports it (`{benchmark,
/// option, device, gpu_class, shape, median_ms, throughput, parity_error}`)
/// plus `selected`. Which option wins is decided where it is measured; this
/// only shows it.

/// `{gflops: n}` or `{gigabytes_per_second: n}` as text.
function throughput(value) {
  const [[unit, n]] = Object.entries(value);
  return `${n.toPrecision(3)} ${unit === 'gflops' ? 'GFLOP/s' : 'GB/s'}`;
}

const COLUMNS = [
  ['backend', (r) => r.device.backend],
  ['case', (r) => r.benchmark],
  ['variant', (r) => (r.option === 'default' ? '' : r.option)],
  ['shape', (r) => r.shape.join('x')],
  ['ms', (r) => r.median_ms.toFixed(2)],
  ['rate', (r) => throughput(r.throughput)],
  ['error', (r) => (r.parity_error == null ? '' : r.parity_error.toExponential(1))],
];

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
  for (const row of rows) {
    const tr = doc.createElement('tr');
    if (row.selected) tr.className = 'bench-fastest';
    for (const [, cell] of COLUMNS) {
      const td = doc.createElement('td');
      td.textContent = cell(row);
      tr.appendChild(td);
    }
    table.appendChild(tr);
  }
}

/// `targets` maps a name ('here', 'server') to `{button, run, load, save}`:
/// `run(progress)` resolves to rows (`progress(text)` shows where it is), `load()` to the stored rows (or null), `save(rows)`
/// stores them. `notice` reports starts, ends and failures.
export function createBenchmarkTab({ table, targets, notice, onBusy = () => {}, status = null }) {
  const setStatus = (text) => {
    if (!status) return;
    status.textContent = text;
    status.hidden = !text;
  };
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
      const rows = await target.run(setStatus);
      await target.save(rows);
      show(name, rows);
      notice(`Benchmark of ${name} done.`, 'success', name);
    } catch (error) {
      notice(`Benchmark failed: ${(error && error.message) || error}`, 'error', name);
    } finally {
      busy = false;
      setStatus('');
      onBusy(false);
    }
  }

  for (const [name, target] of Object.entries(targets)) {
    target.button.addEventListener('click', () => run(name));
  }

  /// Show what a target stored last, without measuring.
  async function restore(name) {
    const rows = await targets[name].load();
    // Rows stored in an earlier shape are dropped; a new run replaces them.
    if (rows) show(name, rows.filter((r) => r.benchmark));
  }

  return { run, restore, rows: () => Object.values(byTarget).flat() };
}
