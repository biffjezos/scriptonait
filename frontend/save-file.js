// Saving a file the way the browser allows: the real save picker when it
// exists, a download otherwise. Every export and save in the page goes
// through here, so the picker's file types, its cancel handling and the
// download fallback are written once.

export const FILE_TYPES = {
  documents: { description: 'documents', mime: 'text/markdown', ext: '.md' },
  checkpoint: { description: 'scriptonait checkpoint', mime: 'application/octet-stream', ext: '.ckpt' },
  project: { description: 'scriptonait project', mime: 'application/octet-stream', ext: '.snp' },
};

export const saveFileSupported = () => typeof window.showSaveFilePicker === 'function';

export const isCancelled = (error) => Boolean(error && error.name === 'AbortError');

/// Opens the save picker for `type` (a FILE_TYPES entry). Resolves to the
/// file handle, or null where the browser has no picker. A cancelled picker
/// rejects with an AbortError (see isCancelled). Call before any await, or the
/// browser stops honoring the picker.
export async function pickSaveFile(suggestedName, type) {
  if (!saveFileSupported()) return null;
  return window.showSaveFilePicker({
    suggestedName,
    types: [{ description: type.description, accept: { [type.mime]: [type.ext] } }],
  });
}

/// Replaces a file's contents with `data` (a Blob or string).
export async function writeToHandle(handle, data) {
  const writable = await handle.createWritable();
  try {
    await writable.write(data);
  } finally {
    await writable.close();
  }
}

/// Writes `blob` into a handle from pickSaveFile, or, with no handle,
/// downloads it as `fallbackName`.
export async function writeSaveFile(handle, blob, fallbackName) {
  if (handle) {
    await writeToHandle(handle, blob);
    return;
  }
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = fallbackName;
  link.click();
  URL.revokeObjectURL(url);
}
