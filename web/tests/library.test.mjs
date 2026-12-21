// End-to-end in Node: real server (test backend) + Library + IndexedDB fake + OPFS fake.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { IDBFactory } from 'fake-indexeddb';
import { Database } from '../js/db.js';
import { SongFiles } from '../js/opfs.js';
import { ServerClient } from '../js/api.js';
import { Library } from '../js/library.js';
import { sha256Hex } from '../js/hash.js';
import { FakeDir } from './fake-opfs.mjs';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
let server, base;

test.before(async () => {
  const dataDir = mkdtempSync(join(tmpdir(), 'mb-data-'));
  server = spawn('python3', ['-m', 'server', '--backend', 'mock', '--port', '0', '--data-dir', dataDir, '--mock-delay', '0.05'],
    { cwd: ROOT, stdio: ['ignore', 'pipe', 'inherit'] });
  base = await new Promise((resolve, reject) => {
    let out = '';
    server.stdout.on('data', (d) => {
      out += d;
      const m = out.match(/running at (http:\/\/localhost:\d+)/);
      if (m) resolve(m[1]);
    });
    server.on('exit', (code) => reject(new Error(`server exited ${code}`)));
  });
});
test.after(() => server?.kill());

async function makeLibrary(settings = {}) {
  const db = await Database.open(new IDBFactory());
  const root = new FakeDir();
  const files = new SongFiles({ getRoot: async () => root });
  const lib = new Library({ db, files, client: new ServerClient(base), settings: () => settings });
  return { lib, root, db };
}

async function finishAll(lib) {
  for (let i = 0; i < 400; i++) {
    const jobs = await lib.jobs();
    const open = jobs.filter((j) => !['failed', 'cancelled'].includes(j.state));
    if (!open.length) return jobs;
    for (const j of open) await lib.pollJob(j.jobId);
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error('jobs did not finish');
}

const FORM = { title: 'Night drive', style: 'synthwave, warm vocal', lyrics: '[Verse]\nlights', cot: 'full', abc: '', cfgScale: '', steps: '', maxSeconds: '' };

test('generate, keep every file, same seed repeats, export and import', async () => {
  const { lib, root } = await makeLibrary();
  await lib.startSongs(FORM, [42, 42, 43]);
  const leftovers = await finishAll(lib);
  assert.equal(leftovers.length, 0, JSON.stringify(leftovers));
  const songs = await lib.songs();
  assert.equal(songs.length, 3);
  for (const song of songs) {
    const names = song.files.map((f) => f.name).sort();
    assert.deepEqual(names, ['audio.wav', 'latents.npy', 'log.txt', 'prompt_tokens.npy', 'request.json', 'run.json', 'score.abc', 'semantic_tokens.npy']);
    assert.ok(song.backend.name === 'mock' && song.run.timings_seconds.total >= 0);
    assert.deepEqual(await lib.check(song), []);
    for (const f of song.files) {
      const stored = await lib.file(song, f.name);
      assert.equal(await sha256Hex(new Uint8Array(await stored.arrayBuffer())), f.sha256);
    }
    assert.ok(song.title.startsWith('Night drive ('));
  }
  const audio = (seed) => songs.filter((s) => s.seed === seed).map((s) => lib.audioMeta(s).sha256);
  const [a, b] = audio(42);
  assert.equal(a, b, 'same seed should repeat on the same backend');
  assert.notEqual(a, audio(43)[0]);

  // one song → bundle → fresh library
  const { blob, filename } = await lib.exportSong(songs[0]);
  assert.match(filename, /^night-drive-\d+-42|43/);
  const fresh = await makeLibrary();
  let res = await fresh.lib.importArchive(blob);
  assert.deepEqual(res.errors, []);
  assert.equal(res.imported.length, 1);
  const copy = await fresh.lib.song(songs[0].id);
  assert.deepEqual(copy.files.map((f) => f.sha256), songs[0].files.map((f) => f.sha256));
  assert.equal(copy.seed, songs[0].seed);
  assert.deepEqual(copy.request, songs[0].request);
  res = await fresh.lib.importArchive(blob);
  assert.equal(res.skipped.length, 1);

  // whole library split into parts
  const parts = await lib.exportLibrary({ limit: 1 });
  assert.equal(parts.length, 3);
  const fresh2 = await makeLibrary();
  for (const p of parts) await fresh2.lib.importArchive(p.blob);
  assert.equal((await fresh2.lib.songs()).length, 3);

  // re-render from latents makes a linked child song
  await lib.startRerender(songs[0]);
  await finishAll(lib);
  const child = (await lib.songs()).find((s) => s.relation === 'rerender');
  assert.equal(child.parentId, songs[0].id);
  assert.equal(child.seed, songs[0].seed);

  // delete removes the OPFS folder
  await lib.deleteSong(songs[1].id);
  const songsDir = await root.getDirectoryHandle('songs');
  assert.ok(!songsDir.children.has(songs[1].id));
});

test('damaged and foreign archives are refused cleanly', async () => {
  const { lib } = await makeLibrary();
  await lib.startSongs(FORM, [7]);
  await finishAll(lib);
  const [song] = await lib.songs();
  const tampered = { ...song, files: song.files.map((f) => (f.name === 'audio.wav' ? { ...f, sha256: '0'.repeat(64) } : f)) };
  const { createZip } = await import('../js/zip.js');
  const entries = await lib.bundleEntries(song);
  entries[0].data = JSON.stringify(tampered);
  const fresh = await makeLibrary();
  const res = await fresh.lib.importArchive(await createZip(entries));
  assert.equal(res.imported.length, 0);
  assert.match(res.errors[0], /checksum/);
  assert.equal((await fresh.root.getDirectoryHandle('songs', { create: true })).children.size, 0);
  const none = await fresh.lib.importArchive(await createZip([{ name: 'x.txt', data: 'hi' }]));
  assert.match(none.errors[0], /No music-box songs/);
});

test('cancel a running job and the server copy can be removed after saving', async () => {
  const { lib } = await makeLibrary({ deleteServerCopy: true });
  const [job] = await lib.startSongs({ ...FORM, title: '' }, [99]);
  await lib.cancelJob(job.jobId);
  const after = await lib.jobs();
  assert.equal(after[0].state, 'cancelled');
  await lib.dismissJob(job.jobId);
  await lib.startSongs(FORM, [100]);
  await finishAll(lib);
  const [song] = await lib.songs();
  const res = await fetch(`${base}/api/jobs/${song.server.jobId}`);
  assert.equal(res.status, 404, 'server copy should be gone');
});
