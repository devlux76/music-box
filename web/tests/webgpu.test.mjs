// Browser-engine tests. No WebGPU here: the engine worker is replaced by a fake that
// speaks the same message protocol, and the real engine code is only fetched,
// checked against its pinned hashes, rewritten and syntax-checked.
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { IDBFactory } from 'fake-indexeddb';
import { Database } from '../js/db.js';
import { SongFiles } from '../js/opfs.js';
import { Library } from '../js/library.js';
import { WebGpuEngine, buildEngineSource, downloadModelCache, modelCacheInfo, ENGINE, MODEL_BASE } from '../js/engine-webgpu.js';
import { LocalRunner, engineOptions, scorePrefix } from '../js/runner.js';
import { wavBytes, npyBytes, songFilesFromEngine } from '../js/artifacts.js';
import { FakeDir } from './fake-opfs.mjs';

const py = (code, ...args) => execFileSync('python3', ['-I', '-c', code, ...args]).toString().trim();

test('wav and npy files read back in Python', () => {
  const dir = mkdtempSync(join(tmpdir(), 'mbart-'));
  const l = Float32Array.from({ length: 4800 }, (_, i) => Math.sin(i / 10) * 0.5);
  writeFileSync(join(dir, 'a.wav'), wavBytes(l, l.map((x) => -x)));
  assert.equal(py('import wave,sys;w=wave.open(sys.argv[1]);print(w.getnchannels(),w.getframerate(),w.getsampwidth(),w.getnframes())', join(dir, 'a.wav')), '2 48000 2 4800');
  writeFileSync(join(dir, 'l.npy'), npyBytes(Float32Array.from({ length: 128 }, (_, i) => i / 2), [2, 64]));
  writeFileSync(join(dir, 't.npy'), npyBytes(Int32Array.of(5, 6, 7), [3]));
  assert.equal(py('import numpy as n,sys;a=n.load(sys.argv[1]);b=n.load(sys.argv[2]);print(a.shape,a.dtype,a[1,63],b.tolist(),b.dtype)',
    join(dir, 'l.npy'), join(dir, 't.npy')), '(2, 64) float32 63.5 [5, 6, 7] int32');
});

function fakeDone(opts) {
  const T = 50;
  return {
    timing: { prefill: 120, abc: 900, sem: 4000, nar: 2000, vae: 500, total: 7600, narImpl: 'webgpu', decoder: 'webgpu', captured: true },
    abcTokens: 3, semTokens: T, seconds: T / 25, truncated: false, abc: opts.forcePrefix ? '' : 'X:1\nK:C\nCDE|]',
    prefixTokens: 10,
    debug: { prefix: opts.forcePrefix || [151643, 1, 2, 151847], abcIds: opts.forcePrefix ? [] : [10, 11, 12],
      sem: Array.from({ length: T }, (_, i) => (opts.seed + i) % 32768), latent: Array.from({ length: T * 64 }, (_, i) => ((opts.seed * 31 + i) % 97) / 97) },
  };
}

class FakeWorker {
  constructor({ fail = false } = {}) { this.fail = fail; this.sent = []; }
  postMessage(m) {
    this.sent.push(m);
    const out = (msg) => setTimeout(() => this.onmessage?.({ data: msg }), 1);
    if (m.type === 'init') {
      for (const name of ENGINE.modelFiles.slice(0, 3)) out({ type: 'file', name, loaded: 1000, total: 1000 });
      out({ type: 'status', msg: 'Compiling WebGPU sessions…' });
      out({ type: 'ready', decoder: 'webgpu', nar: 'webgpu', adapter: 'apple metal-3', features: ['shader-f16', 'subgroups'] });
    } else if (m.type === 'generate') {
      if (this.fail) { out({ type: 'error', msg: 'GPU device lost' }); return; }
      const o = m.opts;
      assert.equal(o.debug, true);
      out({ type: 'progress', phase: 'prefill', n: 10 });
      out({ type: 'progress', phase: 'sem', n: 25, max: o.seconds * 25, tps: 50 });
      out({ type: 'progress', phase: 'nar', n: o.steps, max: o.steps });
      const total = 50 * 1920;
      const half = total / 2;
      const ch = (off) => Float32Array.from({ length: half }, (_, i) => Math.sin((off + i + o.seed) / 50) * 0.3);
      out({ type: 'audio', l: ch(0), r: ch(0), offset: 0, total });
      out({ type: 'audio', l: ch(half), r: ch(half), offset: half, total });
      out({ type: 'done', ...fakeDone(o) });
    }
  }
  terminate() {}
}

async function setup(workerOpts) {
  const db = await Database.open(new IDBFactory());
  const root = new FakeDir();
  const files = new SongFiles({ getRoot: async () => root });
  const lib = new Library({ db, files, client: null, settings: () => ({}) });
  const worker = new FakeWorker(workerOpts);
  const engine = new WebGpuEngine({ createWorker: async () => worker });
  const tokenizer = { encode: (t) => Array.from(t.slice(0, 5), (c) => c.charCodeAt(0)) };
  const runner = new LocalRunner({ lib, engine, loadTokenizer: async () => tokenizer });
  return { lib, runner, worker, engine };
}

const FORM = { title: '', style: 'swamp blues, slide guitar', lyrics: '[Verse]\nmud on my boots', cot: 'full', abc: '', cfgScale: '', steps: '', maxSeconds: '' };

test('a browser song is saved with every intermediate the engine returns', async () => {
  const { lib, runner, worker } = await setup();
  await lib.startSongs(FORM, [7, 7, 8], { engine: 'webgpu' });
  await runner.kick();
  const songs = await lib.songs();
  assert.equal(songs.length, 3);
  assert.equal((await lib.jobs()).length, 0);
  const s = songs.find((x) => x.seed === 7);
  assert.deepEqual(s.files.map((f) => f.name).sort(), ['abc_tokens.npy', 'audio.wav', 'latents.npy', 'log.txt', 'prompt_tokens.npy',
    'request.json', 'run.json', 'score.abc', 'semantic_tokens.npy']);
  assert.equal(s.backend.name, 'webgpu');
  assert.equal(s.backend.revision, ENGINE.modelRev);
  assert.equal(s.run.duration_seconds, 2);
  assert.ok(s.run.timings_seconds.total > 7 && s.run.timings_seconds.model_load >= 0);
  const req = JSON.parse(await (await lib.file(s, 'request.json')).text());
  assert.equal(req.seconds_effective, 60);
  assert.equal(req.steps_effective, 12);
  assert.equal(req.sampling.semantic.top_k, 100);
  const sent = worker.sent.filter((m) => m.type === 'generate').map((m) => m.opts.seed);
  assert.deepEqual(sent, [7, 7, 8]);
  assert.equal(worker.sent.filter((m) => m.type === 'init').length, 1, 'model loads once');
  const [a, b] = songs.filter((x) => x.seed === 7).map((x) => lib.audioMeta(x).sha256);
  assert.equal(a, b);
  const log = await (await lib.file(s, 'log.txt')).text();
  assert.match(log, /seed 7, 60 s max, 12 flow steps/);
  // the bundle round-trips like a server song
  const { blob } = await lib.exportSong(s);
  const other = await setup();
  const res = await other.lib.importArchive(blob);
  assert.equal(res.imported.length, 1);
});

test('own score: the engine gets a token prefix and the score is kept', async () => {
  const { lib, runner, worker } = await setup();
  await lib.startSongs({ ...FORM, abc: 'X:1\nK:G\nGAB|]', maxSeconds: '30', steps: '16' }, [3], { engine: 'webgpu' });
  await runner.kick();
  const opts = worker.sent.find((m) => m.type === 'generate').opts;
  assert.equal(opts.seconds, 30);
  assert.equal(opts.steps, 16);
  assert.equal(opts.forcePrefix[0], 151643);
  assert.equal(opts.forcePrefix.at(-1), 151851);
  assert.ok(opts.forcePrefix.includes(151847) && opts.forcePrefix.includes(151848));
  const [song] = await lib.songs();
  assert.equal(await (await lib.file(song, 'score.abc')).text(), 'X:1\nK:G\nGAB|]');
});

test('engine errors fail the job and cancel works', async () => {
  const { lib, runner } = await setup({ fail: true });
  await lib.startSongs(FORM, [1], { engine: 'webgpu' });
  await runner.kick();
  const [job] = await lib.jobs();
  assert.equal(job.state, 'failed');
  assert.match(job.error, /GPU device lost/);
  const ok = await setup();
  const [rec] = await ok.lib.startSongs(FORM, [2], { engine: 'webgpu' });
  await ok.lib.cancelJob(rec.jobId);
  await ok.runner.kick();
  assert.equal((await ok.lib.jobs())[0].state, 'cancelled');
  assert.equal((await ok.lib.songs()).length, 0);
});

test('engine options clamp to what the browser build accepts', () => {
  assert.deepEqual(engineOptions({ style: 's', lyrics: 'l', cot: 'off', seed: 2 ** 32 - 1, max_seconds: 900, steps: 2 }),
    { style: 's', lyrics: 'l', cot: 'off', seed: 4294967295, seconds: 240, steps: 4 });
  const p = scorePrefix({ encode: () => [9] }, { cot: 'melody', style: 's', lyrics: 'l', abc: 'X' });
  assert.deepEqual(p, [151643, 9, 151847, 9, 151848, 151851]);
});

test('the pinned engine code downloads, matches its hashes and rewrites cleanly', async (t) => {
  let built;
  const dir = mkdtempSync(join(tmpdir(), 'mbeng-'));
  try {
    built = await buildEngineSource({ makeUrl: (text) => { const n = `dep${Object.keys(built?.urls || {}).length}${Math.random().toString(36).slice(2)}.mjs`; writeFileSync(join(dir, n), text); return `./${n}`; } });
  } catch (e) {
    if (/fetch failed|ENOTFOUND|429|403|50\d/.test(String(e.message) + String(e.cause))) { t.skip(`Hugging Face not reachable: ${e.message}`); return; }
    throw e;
  }
  assert.ok(built.source.includes(`const REPO = ${JSON.stringify(MODEL_BASE)};`));
  assert.ok(!/from '\.\/(ort\.webgpu\.min\.mjs|tokenizer\.js|dec\.js|nar\.js)'/.test(built.source), 'every relative import was rewritten');
  writeFileSync(join(dir, 'worker.mjs'), built.source);
  execFileSync('node', ['--check', join(dir, 'worker.mjs')]);
  for (const name of ['tokenizer.js', 'dec.js', 'nar.js']) assert.ok(built.texts[name].length > 1000);
});

test('disk-only model download resumes missing files without reading their buffers', async () => {
  const entries = new Map([[MODEL_BASE + ENGINE.modelFiles[0], new Response('cached')]]);
  const cache = { match: async url => entries.get(url), put: async (url, response) => {
    assert.equal(typeof response.arrayBuffer, 'function');
    entries.set(url, response);
  } };
  const cachesImpl = { open: async () => cache, has: async () => true };
  const calls = [];
  const fetchImpl = async url => {
    calls.push(url);
    const response = new Response('bytes', { headers: { 'content-length': '5' } });
    response.arrayBuffer = () => { throw new Error('must stream'); };
    return response;
  };
  const info = await downloadModelCache({ cachesImpl, fetchImpl });
  assert.equal(info.complete, true);
  assert.equal(calls.length, ENGINE.modelFiles.length - 1);
  calls.length = 0;
  await downloadModelCache({ cachesImpl, fetchImpl });
  assert.equal(calls.length, 0);
  assert.equal((await modelCacheInfo(cachesImpl)).complete, true);
});
