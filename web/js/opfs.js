// OPFS (Origin Private File System): every big file of a song lives under
//   songs/<song id>/<file name>
// Writes go through a dedicated worker with createSyncAccessHandle (fast, and
// the only OPFS write path Safari supports); if workers or sync handles are
// unavailable we fall back to createWritable on the main thread.

function splitPath(name) {
  const parts = String(name).split('/').filter((p) => p && p !== '.' && p !== '..');
  if (!parts.length) throw new Error(`bad file name ${name}`);
  return { dirs: parts.slice(0, -1), file: parts[parts.length - 1] };
}

export class SongFiles {
  constructor({ getRoot = () => navigator.storage.getDirectory(), workerUrl = null } = {}) {
    this.getRoot = getRoot;
    this.workerUrl = workerUrl;
    this.worker = null;
    this.pending = new Map();
    this.nextId = 1;
  }

  async _dir(path, create = true) {
    let dir = await this.getRoot();
    for (const part of path) dir = await dir.getDirectoryHandle(part, { create });
    return dir;
  }

  _getWorker() {
    if (this.worker === false || !this.workerUrl || typeof Worker === 'undefined') return null;
    if (!this.worker) {
      try {
        this.worker = new Worker(this.workerUrl, { type: 'module' });
        this.worker.onmessage = (e) => {
          const { id, ok, error } = e.data;
          const p = this.pending.get(id);
          this.pending.delete(id);
          if (p) (ok ? p.resolve() : p.reject(new Error(error)));
        };
        this.worker.onerror = () => { this.worker = false; };
      } catch {
        this.worker = false;
        return null;
      }
    }
    return this.worker;
  }

  _viaWorker(message, transfer) {
    const worker = this._getWorker();
    if (!worker) return Promise.reject(new Error('no worker'));
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      worker.postMessage({ ...message, id }, transfer);
    });
  }

  /** Write bytes (Uint8Array | ArrayBuffer | Blob) as songs/<songId>/<name>. */
  async write(songId, name, data) {
    const { dirs, file } = splitPath(name);
    const path = ['songs', songId, ...dirs];
    let bytes = data instanceof Blob ? new Uint8Array(await data.arrayBuffer())
      : data instanceof ArrayBuffer ? new Uint8Array(data) : data;
    if (this._getWorker()) {
      try {
        const copy = bytes.slice(); // keep the caller's buffer usable
        await this._viaWorker({ op: 'write', path, file, buffer: copy.buffer }, [copy.buffer]);
        return;
      } catch (err) {
        if (!/createSyncAccessHandle|not supported|no worker/i.test(String(err))) throw err;
        this.worker = false; // fall back for good
      }
    }
    const dir = await this._dir(path);
    const handle = await dir.getFileHandle(file, { create: true });
    const writable = await handle.createWritable();
    try {
      await writable.write(bytes);
      await writable.close();
    } catch (err) {
      await writable.abort?.();
      throw err;
    }
  }

  /** Return the stored File (lazy; reading it streams from disk). */
  async file(songId, name) {
    const { dirs, file } = splitPath(name);
    const dir = await this._dir(['songs', songId, ...dirs], false);
    return (await dir.getFileHandle(file)).getFile();
  }

  async has(songId, name) {
    try {
      await this.file(songId, name);
      return true;
    } catch {
      return false;
    }
  }

  async removeSong(songId) {
    try {
      const songs = await this._dir(['songs'], true);
      await songs.removeEntry(songId, { recursive: true });
    } catch (err) {
      if (err?.name !== 'NotFoundError') throw err;
    }
  }

  /** Song ids that have a folder in OPFS (used to find orphans). */
  async songIds() {
    const songs = await this._dir(['songs'], true);
    const ids = [];
    for await (const [name, handle] of songs.entries()) if (handle.kind === 'directory') ids.push(name);
    return ids;
  }
}
