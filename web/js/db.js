// IndexedDB: song records, generation jobs and saved style presets.
// The big files (audio, tokens, latents…) live in OPFS; each song record lists
// them with size, SHA-256 and CRC-32 so exports and checks need no re-reading.
export const DB_NAME = 'music-box';
export const DB_VERSION = 1;

function promisify(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

function upgrade(db, oldVersion) {
  if (oldVersion < 1) {
    const songs = db.createObjectStore('songs', { keyPath: 'id' });
    songs.createIndex('createdAt', 'createdAt');
    songs.createIndex('seed', 'seed');
    songs.createIndex('parentId', 'parentId');
    const jobs = db.createObjectStore('jobs', { keyPath: 'jobId' });
    jobs.createIndex('state', 'state');
    db.createObjectStore('presets', { keyPath: 'id' });
    db.createObjectStore('meta', { keyPath: 'key' });
  }
}

export class Database {
  constructor(db) {
    this.db = db;
  }

  static async open(factory = globalThis.indexedDB, name = DB_NAME) {
    if (!factory) throw new Error('This browser has no IndexedDB.');
    const req = factory.open(name, DB_VERSION);
    req.onupgradeneeded = (event) => upgrade(req.result, event.oldVersion);
    const db = await promisify(req);
    db.onversionchange = () => db.close(); // let a newer tab upgrade
    return new Database(db);
  }

  _store(name, mode = 'readonly') {
    return this.db.transaction(name, mode).objectStore(name);
  }

  get(store, key) { return promisify(this._store(store).get(key)); }
  getAll(store) { return promisify(this._store(store).getAll()); }
  byIndex(store, index, value) { return promisify(this._store(store).index(index).getAll(value)); }

  put(store, value) {
    return new Promise((resolve, reject) => {
      const tx = this.db.transaction(store, 'readwrite');
      tx.objectStore(store).put(value);
      tx.oncomplete = () => resolve(value);
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error);
    });
  }

  delete(store, key) {
    return new Promise((resolve, reject) => {
      const tx = this.db.transaction(store, 'readwrite');
      tx.objectStore(store).delete(key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  /** Apply fn to the current record and save it, in one transaction. */
  update(store, key, fn) {
    return new Promise((resolve, reject) => {
      const tx = this.db.transaction(store, 'readwrite');
      const os = tx.objectStore(store);
      let result;
      const req = os.get(key);
      req.onsuccess = () => {
        if (!req.result) { result = undefined; return; }
        result = fn(req.result) ?? req.result;
        os.put(result);
      };
      tx.oncomplete = () => resolve(result);
      tx.onerror = () => reject(tx.error);
    });
  }

  close() { this.db.close(); }
}
