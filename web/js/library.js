// The song library: ties the server, IndexedDB records and OPFS files together.
import { crc32 } from './crc32.js';
import { sha256Hex } from './hash.js';
import { createZip, readZip, ZIP_LIMIT } from './zip.js';
import { SEED_MAX } from './seed.js';

export const SONG_SCHEMA = 'music-box/song@1';
export const LIBRARY_SCHEMA = 'music-box/library@1';

export function slug(text, fallback = 'song') {
  const s = String(text || '').normalize('NFKD').replace(/[\u0300-\u036f]/g, '')
    .toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 48);
  return s || fallback;
}

export function defaultTitle(form) {
  const first = String(form.lyrics || '').split('\n').map((l) => l.trim())
    .find((l) => l && !/^\[.*\]$/.test(l));
  return (first || String(form.style || '').split(/[,.]/)[0] || 'Untitled').slice(0, 60);
}

function num(value) {
  if (value === '' || value === null || value === undefined) return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

/** Turn the Create form into the server's request shape. */
export function toServerRequest(form, seed) {
  if (!Number.isInteger(seed) || seed < 0 || seed > SEED_MAX) throw new RangeError('bad seed');
  const abc = String(form.abc || '').trim();
  const cot = form.cot || 'full';
  return {
    style: String(form.style || ''),
    lyrics: String(form.lyrics || ''),
    cot,
    abc: abc && cot !== 'off' ? abc : null,
    cfg_scale: num(form.cfgScale),
    steps: num(form.steps),
    max_seconds: num(form.maxSeconds),
    seed,
  };
}

function parseJson(bytes) {
  try { return JSON.parse(new TextDecoder().decode(bytes)); } catch { return null; }
}

function jobState(status) {
  return { queued: 'queued', running: 'running', done: 'importing', failed: 'failed', cancelled: 'cancelled' }[status] || status;
}

export class Library {
  constructor({ db, files, client, settings = () => ({}), now = () => Date.now(),
    uuid = () => crypto.randomUUID(), onChange = () => {} }) {
    Object.assign(this, { db, files, client, settings, now, uuid, onChange });
    this._importing = new Map();
  }

  // ── jobs ───────────────────────────────────────────────────────────────
  async startSongs(form, seeds, { parentId = null, relation = null, engine = 'server' } = {}) {
    const title = String(form.title || '').trim();
    const records = [];
    for (const [i, seed] of seeds.entries()) {
      const request = toServerRequest(form, seed);
      const job = engine === 'webgpu'
        ? { id: `local-${this.uuid()}`, status: 'queued', stage: 'queued', progress: 0 }
        : await this.client.submit(request);
      const record = {
        jobId: job.id, kind: engine === 'webgpu' ? 'webgpu' : 'generate', state: jobState(job.status), stage: job.stage, progress: job.progress,
        request, seedSource: form.seedSource || 'random',
        title: title ? (seeds.length > 1 ? `${title} (${i + 1})` : title) : defaultTitle(form),
        parentId, relation, createdAt: this.now(), serverUrl: engine === 'webgpu' ? '' : (this.client?.base || globalThis.location?.origin || ''),
      };
      await this.db.put('jobs', record);
      records.push(record);
    }
    this.onChange('jobs');
    return records;
  }

  async startRerender(song) {
    const latents = song.files.find((f) => f.role === 'latents');
    if (!latents) throw new Error('This song has no saved latents to render from.');
    const blob = await this.files.file(song.id, latents.name);
    const job = await this.client.decode(blob, song.seed);
    const record = {
      jobId: job.id, kind: 'decode', state: jobState(job.status), stage: job.stage, progress: 0,
      request: { type: 'decode', seed: song.seed, from_song: song.id },
      title: `${song.title} (re-rendered)`, parentId: song.id, relation: 'rerender', createdAt: this.now(),
      inherit: { request: song.request, seedSource: song.seedSource },
    };
    await this.db.put('jobs', record);
    this.onChange('jobs');
    return record;
  }

  jobs() { return this.db.getAll('jobs'); }

  async cancelJob(jobId) {
    const job = await this.db.get('jobs', jobId);
    if (job?.kind === 'webgpu') this.onCancelLocal?.(jobId);
    else {
      try { await this.client.cancel(jobId); } catch (err) { if (err.status !== 404) throw err; }
    }
    await this.db.update('jobs', jobId, (j) => ({ ...j, state: 'cancelled' }));
    this.onChange('jobs');
  }

  async _forget(jobId) {
    if (!jobId) return;
    const rec = (await this.db.get('meta', 'forgottenJobs')) || { key: 'forgottenJobs', ids: [] };
    if (!rec.ids.includes(jobId)) rec.ids.push(jobId);
    await this.db.put('meta', rec);
  }

  async dismissJob(jobId) {
    await this._forget(jobId);
    await this.db.delete('jobs', jobId);
    this.onChange('jobs');
  }

  /** Ask the server about one job; save the song when it is done. */
  async pollJob(jobId) {
    const record = await this.db.get('jobs', jobId);
    if (!record || ['failed', 'cancelled'].includes(record.state) || record.kind === 'webgpu') return record;
    let status;
    try {
      status = await this.client.job(jobId);
    } catch (err) {
      if (err.status === 404) {
        await this.db.update('jobs', jobId, (j) => ({ ...j, state: 'failed', error: 'The server no longer has this job.' }));
        this.onChange('jobs');
      }
      throw err;
    }
    const next = await this.db.update('jobs', jobId, (j) => ({
      ...j, state: jobState(status.status), stage: status.stage, progress: status.progress,
      message: status.message, error: status.error,
    }));
    this.onChange('jobs');
    if (status.status === 'done' && status.files?.length) return this.importJob(jobId, status);
    return next;
  }

  /** Copy every output file of a finished job into OPFS and make the song. */
  importJob(jobId, status) {
    if (!this._importing.has(jobId)) {
      const p = this._importJob(jobId, status).finally(() => this._importing.delete(jobId));
      this._importing.set(jobId, p);
    }
    return this._importing.get(jobId);
  }

  async _importJob(jobId, status) {
    let record = await this.db.get('jobs', jobId);
    if (!record) return null;
    const songId = record.songId || this.uuid();
    if (!record.songId) record = await this.db.update('jobs', jobId, (j) => ({ ...j, songId, state: 'importing' }));
    const files = [];
    let run = null;
    let effective = null;
    for (const meta of status.files) {
      const bytes = await this.client.fileBytes(jobId, meta.name);
      const sha256 = await sha256Hex(bytes);
      if (meta.sha256 && sha256 !== meta.sha256) throw new Error(`${meta.name} arrived damaged; try again.`);
      await this.files.write(songId, meta.name, bytes);
      if (meta.name === 'run.json') run = parseJson(bytes);
      if (meta.name === 'request.json') effective = parseJson(bytes);
      files.push({ name: meta.name, size: bytes.length, sha256, crc32: crc32(bytes), mime: meta.mime, role: meta.role });
    }
    const request = record.kind === 'decode' ? { ...(record.inherit?.request || {}), seed: record.request.seed } : record.request;
    return this._storeSong({ record, songId, files, run, effective, request, server: { url: record.serverUrl || '', jobId } });
  }

  /** Save a song made in this browser: files = [{ name, bytes, mime, role }]. */
  async saveLocalSong(jobId, { files: made, run, effective }) {
    let record = await this.db.get('jobs', jobId);
    if (!record) return null;
    const songId = record.songId || this.uuid();
    if (!record.songId) record = await this.db.update('jobs', jobId, (j) => ({ ...j, songId, state: 'importing' }));
    const files = [];
    for (const f of made) {
      await this.files.write(songId, f.name, f.bytes);
      files.push({ name: f.name, size: f.bytes.length, sha256: await sha256Hex(f.bytes), crc32: crc32(f.bytes), mime: f.mime, role: f.role });
    }
    return this._storeSong({ record, songId, files, run, effective, request: record.request, server: null });
  }

  async _storeSong({ record, songId, files, run, effective, request, server }) {
    const jobId = record.jobId;
    const now = this.now();
    const song = {
      schema: SONG_SCHEMA,
      id: songId,
      title: record.title,
      createdAt: now,
      updatedAt: now,
      favorite: false,
      notes: '',
      seed: record.request.seed,
      seedSource: record.inherit?.seedSource || record.seedSource || 'random',
      request,
      effectiveRequest: effective,
      parentId: record.parentId || null,
      relation: record.relation || null,
      backend: run ? {
        name: run.backend, model: run.model, base_model: run.base_model, variant: run.variant,
        revision: run.revision ?? null, vae: run.vae ?? null, engine: run.engine ?? null, versions: run.versions || {},
      } : null,
      run: run ? {
        duration_seconds: run.duration_seconds ?? null, sample_rate: run.sample_rate ?? null,
        timings_seconds: run.timings_seconds || {}, truncated: run.truncated ?? null,
      } : null,
      files,
      server,
      source: 'generated',
    };
    await this.db.put('songs', song);
    await this.db.delete('jobs', jobId);
    if (server && this.settings().deleteServerCopy) {
      try { await this.client.remove(jobId); } catch { /* the server copy is only a backup */ }
    }
    this.onChange('songs');
    return song;
  }

  /** Remember server jobs the browser does not know (e.g. made from another tab). */
  async adoptServerJobs() {
    const { jobs } = await this.client.listJobs();
    const known = new Set((await this.jobs()).map((j) => j.jobId));
    const songs = await this.songs();
    const imported = new Set(songs.map((s) => s.server?.jobId).filter(Boolean));
    for (const id of (await this.db.get('meta', 'forgottenJobs'))?.ids || []) imported.add(id);
    let added = 0;
    for (const job of jobs) {
      if (known.has(job.id) || imported.has(job.id) || job.request?.type !== 'generate') continue;
      if (!['queued', 'running', 'done'].includes(job.status)) continue;
      await this.db.put('jobs', {
        jobId: job.id, kind: 'generate', state: jobState(job.status), stage: job.stage, progress: job.progress,
        request: job.request, seedSource: 'unknown', title: defaultTitle(job.request), parentId: null,
        relation: null, createdAt: Math.round(job.created_at * 1000), serverUrl: this.client.base,
      });
      added++;
    }
    if (added) this.onChange('jobs');
    return added;
  }

  // ── songs ──────────────────────────────────────────────────────────────
  async songs() {
    const all = await this.db.getAll('songs');
    return all.sort((a, b) => b.createdAt - a.createdAt);
  }

  song(id) { return this.db.get('songs', id); }

  async updateSong(id, patch) {
    const out = await this.db.update('songs', id, (s) => ({ ...s, ...patch, updatedAt: this.now() }));
    this.onChange('songs');
    return out;
  }

  async deleteSong(id) {
    const song = await this.db.get('songs', id);
    await this._forget(song?.server?.jobId);
    await this.files.removeSong(id);
    await this.db.delete('songs', id);
    this.onChange('songs');
  }

  file(song, name) { return this.files.file(song.id, name); }

  audioMeta(song) {
    return song.files.find((f) => f.role === 'audio') || song.files.find((f) => /^audio\//.test(f.mime));
  }

  /** Quick check that every file is still in OPFS with the right size. */
  async check(song) {
    const problems = [];
    for (const meta of song.files) {
      try {
        const f = await this.files.file(song.id, meta.name);
        if (f.size !== meta.size) problems.push(`${meta.name} has the wrong size`);
      } catch {
        problems.push(`${meta.name} is missing`);
      }
    }
    return problems;
  }

  // ── export / import ────────────────────────────────────────────────────
  folderName(song) {
    return `${slug(song.title)}-${song.seed}-${song.id.slice(0, 8)}`;
  }

  async bundleEntries(song, prefix = this.folderName(song)) {
    const entries = [{ name: `${prefix}/song.json`, data: JSON.stringify(song, null, 2), mtime: song.updatedAt }];
    for (const meta of song.files) {
      entries.push({ name: `${prefix}/${meta.name}`, data: await this.files.file(song.id, meta.name),
        crc32: meta.crc32, mtime: song.createdAt });
    }
    return entries;
  }

  async exportSong(song) {
    const blob = await createZip(await this.bundleEntries(song));
    return { blob, filename: `${this.folderName(song)}.music-box.zip` };
  }

  /** Whole library as one or more ZIPs, each under the 4 GB ZIP limit. */
  async exportLibrary({ limit = ZIP_LIMIT, ids = null } = {}) {
    let songs = await this.songs();
    if (ids) songs = songs.filter((s) => ids.includes(s.id));
    const parts = [];
    let current = [];
    let size = 0;
    const flush = async () => {
      if (!current.length) return;
      const index = { schema: LIBRARY_SCHEMA, exportedAt: this.now(), songs: current.map((c) => ({ id: c.song.id, title: c.song.title, folder: c.folder })) };
      const entries = [{ name: 'library.json', data: JSON.stringify(index, null, 2) }];
      for (const c of current) entries.push(...c.entries);
      parts.push(await createZip(entries));
      current = [];
      size = 0;
    };
    for (const song of songs) {
      const folder = this.folderName(song);
      const entries = await this.bundleEntries(song, folder);
      const bytes = entries.reduce((n, e) => n + (e.data.size ?? e.data.length) + 2 * e.name.length + 80, 0);
      if (size && size + bytes > limit) await flush();
      current.push({ song, folder, entries });
      size += bytes;
    }
    await flush();
    const stamp = new Date(this.now()).toISOString().slice(0, 10);
    return parts.map((blob, i) => ({
      blob, filename: parts.length > 1 ? `music-box-library-${stamp}-part${i + 1}of${parts.length}.zip` : `music-box-library-${stamp}.zip`,
    }));
  }

  /** Import a song bundle or a library export. */
  async importArchive(blob) {
    const entries = await readZip(blob);
    const byFolder = new Map();
    for (const e of entries) {
      const slash = e.name.lastIndexOf('/');
      const folder = slash >= 0 ? e.name.slice(0, slash) : '';
      // a song folder is any folder holding a song.json; files below it belong to it
      if (e.name.endsWith('/song.json') || e.name === 'song.json') byFolder.set(folder, { record: e, files: [] });
    }
    const folders = [...byFolder.keys()].sort((a, b) => b.length - a.length);
    const recordEntries = new Set([...byFolder.values()].map((g) => g.record));
    for (const e of entries) {
      if (recordEntries.has(e)) continue;
      const owner = folders.find((f) => f === '' || e.name.startsWith(`${f}/`));
      if (owner !== undefined) byFolder.get(owner).files.push(e);
    }
    const result = { imported: [], skipped: [], errors: [] };
    if (!byFolder.size) {
      result.errors.push('No music-box songs found in this file.');
      return result;
    }
    for (const [folder, group] of byFolder) {
      let wroteFor = null;
      try {
        const song = JSON.parse(await (await group.record.blob()).text());
        if (song?.schema !== SONG_SCHEMA || typeof song.id !== 'string' || !Array.isArray(song.files)) {
          throw new Error('not a music-box song record');
        }
        if (!/^[A-Za-z0-9-]{8,64}$/.test(song.id)) throw new Error('bad song id');
        if (await this.db.get('songs', song.id)) { result.skipped.push(song.title || song.id); continue; }
        const byName = new Map(group.files.map((f) => [folder ? f.name.slice(folder.length + 1) : f.name, f]));
        const files = [];
        for (const meta of song.files) {
          const entry = byName.get(meta.name);
          if (!entry) throw new Error(`${meta.name} is missing from the bundle`);
          const bytes = new Uint8Array(await (await entry.blob()).arrayBuffer());
          const sha256 = await sha256Hex(bytes);
          if (meta.sha256 && meta.sha256 !== sha256) throw new Error(`${meta.name} does not match its checksum`);
          wroteFor = song.id;
          await this.files.write(song.id, meta.name, bytes);
          files.push({ ...meta, size: bytes.length, sha256, crc32: crc32(bytes) });
        }
        const record = { ...song, files, source: song.source === 'generated' ? 'imported' : song.source || 'imported', importedAt: this.now() };
        await this.db.put('songs', record);
        result.imported.push(record.title || record.id);
      } catch (err) {
        if (wroteFor) await this.files.removeSong(wroteFor).catch(() => {});
        result.errors.push(`${folder || 'song'}: ${err.message}`);
      }
    }
    if (result.imported.length) this.onChange('songs');
    return result;
  }
}
