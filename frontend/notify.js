/// The one notification channel: a bar for the latest thing that needs
/// attention, and a log of everything that was posted.
///
/// DOM-free apart from the two elements it is handed, and the clock and
/// timer are injected, so the rules below run under plain Node.
///
/// Rules:
///  - An error stays on the bar until dismissed, by the close button or by
///    `resolve(key)` once what it reported is no longer true.
///  - info and success never replace an error that is still showing;
///    they go to the log only, so a failure is not erased by whatever
///    happened next.
///  - info and success on an otherwise clear bar clear themselves.
///  - Every notice, shown or not, is kept in the log, newest last.
const LEVELS = { error: 'alert-danger', info: 'alert-info', success: 'alert-success' };

export function createNotifier({
  bar,
  close = null,
  list = null,
  now = () => new Date(),
  setTimer = setTimeout,
  clearTimer = clearTimeout,
  limit = 200,
  autoHideMs = 5000,
}) {
  const entries = [];
  let timer = null;
  let errorShowing = false;
  let errorKey = '';
  if (close) close.addEventListener('click', () => dismiss());

  function render() {
    if (!list) return;
    list.textContent = '';
    for (const entry of entries.slice().reverse()) {
      const item = list.ownerDocument.createElement('li');
      item.className = `log-${entry.level}`;
      const time = entry.at.toTimeString().slice(0, 8);
      item.textContent = [time, entry.source, entry.text, entry.detail].filter(Boolean).join('  ');
      list.appendChild(item);
    }
  }

  function show(text, level) {
    bar.textContent = text;
    bar.className = `notification-bar alert ${LEVELS[level]}`;
    bar.hidden = false;
    if (close) close.hidden = false;
  }

  /// `source` names where it happened (a backend, a tab); `detail` is
  /// for the log only (a stack frame, a server body); `key` names what an
  /// error is about, so `resolve(key)` can take it down.
  function notice(text, level = 'error', source = '', detail = '', key = '') {
    if (!LEVELS[level]) level = 'error';
    entries.push({ at: now(), level, source, text, detail });
    if (entries.length > limit) entries.splice(0, entries.length - limit);
    render();
    if (level !== 'error' && errorShowing) return;
    if (timer) clearTimer(timer);
    timer = null;
    errorShowing = level === 'error';
    errorKey = errorShowing ? key : '';
    show(source ? `${source}: ${text}` : text, level);
    if (!errorShowing) {
      timer = setTimer(() => { bar.hidden = true; if (close) close.hidden = true; }, autoHideMs);
    }
  }

  function dismiss() {
    if (timer) clearTimer(timer);
    timer = null;
    errorShowing = false;
    errorKey = '';
    bar.hidden = true;
    if (close) close.hidden = true;
  }

  /// Takes the bar down if it shows the error posted under `key`.
  function resolve(key) {
    if (key && errorShowing && errorKey === key) dismiss();
  }

  return { notice, dismiss, resolve, history: () => entries.slice() };
}
