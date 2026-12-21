// Dedicated worker for OPFS writes with synchronous access handles.
self.onmessage = async (event) => {
  const { id, op, path, file, buffer } = event.data;
  try {
    if (op !== 'write') throw new Error(`unknown op ${op}`);
    let dir = await navigator.storage.getDirectory();
    for (const part of path) dir = await dir.getDirectoryHandle(part, { create: true });
    const handle = await dir.getFileHandle(file, { create: true });
    if (!handle.createSyncAccessHandle) throw new Error('createSyncAccessHandle not supported');
    const access = await handle.createSyncAccessHandle();
    try {
      const bytes = new Uint8Array(buffer);
      access.truncate(0);
      let at = 0;
      while (at < bytes.length) {
        const n = access.write(bytes.subarray(at), { at });
        if (n <= 0) throw new Error('OPFS write made no progress');
        at += n;
      }
      access.flush();
      if (access.getSize() !== bytes.length) throw new Error('OPFS size check failed');
    } finally {
      access.close();
    }
    self.postMessage({ id, ok: true });
  } catch (err) {
    self.postMessage({ id, ok: false, error: `${err?.name || 'Error'}: ${err?.message || err}` });
  }
};
