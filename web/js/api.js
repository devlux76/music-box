// Client for the music-box local server.
export class ServerClient {
  constructor(baseUrl = '', fetchImpl = globalThis.fetch.bind(globalThis)) {
    this.base = String(baseUrl || '').replace(/\/+$/, '');
    this.fetch = fetchImpl;
  }

  url(path) { return `${this.base}${path}`; }

  async _json(path, options = {}) {
    let res;
    try {
      res = await this.fetch(this.url(path), options);
    } catch (err) {
      const e = new Error('The music-box server is not reachable. Is it running?');
      e.cause = err;
      e.offline = true;
      throw e;
    }
    const text = await res.text();
    let body = null;
    try { body = text ? JSON.parse(text) : null; } catch { body = { error: text }; }
    if (!res.ok) {
      const e = new Error(body?.error || `Server answered ${res.status}`);
      e.status = res.status;
      throw e;
    }
    return body;
  }

  info() { return this._json('/api/info'); }
  listJobs() { return this._json('/api/jobs'); }
  job(id) { return this._json(`/api/jobs/${encodeURIComponent(id)}`); }

  submit(request) {
    return this._json('/api/jobs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
  }

  decode(latentsBlob, seed) {
    return this._json(`/api/decode?seed=${encodeURIComponent(seed)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: latentsBlob,
    });
  }

  cancel(id) {
    return this._json(`/api/jobs/${encodeURIComponent(id)}/cancel`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
    });
  }

  remove(id) { return this._json(`/api/jobs/${encodeURIComponent(id)}`, { method: 'DELETE' }); }

  async fileBytes(id, name) {
    const res = await this.fetch(this.url(`/api/jobs/${encodeURIComponent(id)}/files/${name.split('/').map(encodeURIComponent).join('/')}`));
    if (!res.ok) throw new Error(`Could not download ${name} (${res.status})`);
    return new Uint8Array(await res.arrayBuffer());
  }
}
