// What a stored settings record may hold. db.js checks it before writing
// and project.js checks it before writing or reading a project file, so
// the record can never hold what the file format refuses.

/// Longest text a stored control value may hold.
export const MAX_SETTING_CHARS = 100000;
export const MAX_STATE_CHARS = 2048;

const isPlainObject = (value) =>
  value !== null && typeof value === 'object' && !Array.isArray(value);

/// What a stored record and a project file's settings may hold: `controls` maps control ids to
/// a string, number or boolean; `state` holds only the named keys below.
/// Anything else is refused with the reason, never kept or skipped.
export const STATE_KEYS = {
  stageStartStep: (v) => Number.isFinite(v) && v >= 0,
  autosaveFileName: (v) => typeof v === 'string' && v.length <= MAX_STATE_CHARS,
  remoteSessionId: (v) => typeof v === 'string' && v.length <= MAX_STATE_CHARS,
  remoteSessionUrl: (v) => typeof v === 'string' && v.length <= MAX_STATE_CHARS,
  remoteLastSessionId: (v) => typeof v === 'string' && v.length <= MAX_STATE_CHARS,
  remoteOnly: (v) => typeof v === 'boolean',
  remoteModelConfig: (v) => isPlainObject(v) && JSON.stringify(v).length <= MAX_SETTING_CHARS,
  remoteModelCreated: (v) => isPlainObject(v) && JSON.stringify(v).length <= MAX_SETTING_CHARS,
};

export function validateSettings(settings) {
  if (!isPlainObject(settings)) throw new Error('settings are not an object');
  const { controls, state, ...extra } = settings;
  const unknown = Object.keys(extra);
  if (unknown.length) throw new Error(`settings hold an unknown entry: ${unknown[0]}`);
  if (!isPlainObject(controls)) throw new Error('controls are not an object');
  if (!isPlainObject(state)) throw new Error('state is not an object');
  for (const [id, value] of Object.entries(controls)) {
    const kind = typeof value;
    if (kind !== 'string' && kind !== 'number' && kind !== 'boolean') {
      throw new Error(`control ${id} is not a string, number or boolean`);
    }
    if (kind === 'string' && value.length > MAX_SETTING_CHARS) {
      throw new Error(`control ${id} is longer than ${MAX_SETTING_CHARS} characters`);
    }
  }
  for (const [key, value] of Object.entries(state)) {
    if (!(key in STATE_KEYS)) throw new Error(`state holds an unknown key: ${key}`);
    if (!STATE_KEYS[key](value)) throw new Error(`state ${key} is not valid`);
  }
  return { controls, state };
}

