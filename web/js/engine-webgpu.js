// YuE2 fully in the browser, on WebGPU.
//
// The model is mrfakename's ONNX/WebGPU build of m-a-p/YuE2-3B (4-bit LM and
// flow-matching transformer, fp16 VAE, about 2.2 GB). Its inference code is the
// worker from the author's Hugging Face Space "mrfakename/yue2-webgpu". We do
// not copy that code into this repo: at run time we fetch it from Hugging Face
// at a pinned revision, check every file against the SHA-256 below, point its
// imports at the checked copies, pin the model files to one revision, and run
// it in a module worker. Model files are cached by that worker with the Cache
// API ("yue2-onnx-v2") under this site, so they download once.
//
// Weights and the Space are CC BY-NC 4.0 (non-commercial) per their authors.
import { sha256Hex } from './hash.js';

export const ENGINE = Object.freeze({
  space: 'mrfakename/yue2-webgpu',
  spaceRev: '9b65d3926fd7b683e7342d1bc1754942be3a6d8f',
  model: 'mrfakename/YuE2-3B-ONNX',
  modelRev: 'ae19b2e3306cd70c40d2f5a08e65561e642a509d',
  cache: 'yue2-onnx-v2',
  modelBytes: 2243356397,
  license: 'CC BY-NC 4.0',
  files: {
    'ort.webgpu.min.mjs': 'ae2d89b0bb1ad20471d7ee1a109fb94d8bcdf444c5e8522699eec7bbbe08526d',
    'tokenizer.js': '6e407a910b6ab4176687c3e30cf791afae0d498d1fe2cb4bbf1a2f1761a01224',
    'dec.js': 'a053c7fbb2640c11d32d79e0ffa2a2899ad0513fb478dcdb19b3760513e842fb',
    'nar.js': 'a692c47c8f59ecb76792c3aff967d94cbd74c1f1f8cc734f0cc6546f97251175',
    'worker.js': '2d609939496085baca790c9bddc0784fde711b7d6d72270f7d38e4df9ba4955e',
  },
  // the files the worker downloads (from the model repo), for the storage view
  modelFiles: ['ar.onnx', 'ar.onnx_data_0', 'ar.onnx_data_1', 'nar.onnx', 'nar.onnx_data_0', 'nar.onnx_data_1',
    'ar_dec.onnx', 'head_abc.onnx_data_0', 'head_sem.onnx_data_0', 'nar_wgsl.json', 'embed_q4.bin', 'embed_q4.json',
    'ar_dec_wgsl.json', 'vae_dec.onnx', 'qwen.tiktoken'],
});

export const MODEL_BASE = `https://huggingface.co/${ENGINE.model}/resolve/${ENGINE.modelRev}/`;
const spaceUrl = (name) => `https://huggingface.co/spaces/${ENGINE.space}/resolve/${ENGINE.spaceRev}/${name}`;

// Sampling the worker uses (from its source and the model card), recorded with every song.
export const SAMPLING = Object.freeze({
  abc: { temperature: 0.7, top_p: 0.9, top_k: 30, repetition_penalty: 1.005, penalty_window: 100, min_tokens: 32 },
  semantic: { temperature: 1.0, top_p: 0.95, top_k: 100, repetition_penalty: 1.2, penalty_window: 50, min_tokens: 200 },
  seeds: 'abc: seed^0x9e3779b9 (GPU sampler), semantic: seed^0x5bd1e995, noise: mulberry32(seed^0x2545f491)',
});

const IMPORTS = ['ort.webgpu.min.mjs', 'tokenizer.js', 'dec.js', 'nar.js'];
const REPO_LINE = "const REPO = new URLSearchParams(self.location.search).get('repo') || 'https://huggingface.co/mrfakename/YuE2-3B-ONNX/resolve/main/';";

function replaceOnce(text, find, replacement) {
  const at = text.indexOf(find);
  if (at < 0 || text.indexOf(find, at + find.length) >= 0) throw new Error(`engine code changed (${find.slice(0, 40)}…)`);
  return text.slice(0, at) + replacement + text.slice(at + find.length);
}

/** Fetch the pinned engine code, check it, and return the worker source with imports pointed at blob URLs. */
export async function buildEngineSource({ fetchImpl = globalThis.fetch.bind(globalThis), makeUrl = (text) =>
  URL.createObjectURL(new Blob([text], { type: 'text/javascript' })) } = {}) {
  const texts = {};
  await Promise.all(Object.entries(ENGINE.files).map(async ([name, expected]) => {
    const res = await fetchImpl(spaceUrl(name));
    if (!res.ok) throw new Error(`Could not download the browser engine (${name}: ${res.status})`);
    const bytes = new Uint8Array(await res.arrayBuffer());
    const got = await sha256Hex(bytes);
    if (got !== expected) throw new Error(`The browser engine file ${name} does not match its pinned checksum.`);
    texts[name] = new TextDecoder().decode(bytes);
  }));
  const urls = {};
  for (const name of IMPORTS) urls[name] = makeUrl(texts[name]);
  let worker = texts['worker.js'];
  for (const name of IMPORTS) worker = replaceOnce(worker, `from './${name}'`, `from '${urls[name]}'`);
  worker = replaceOnce(worker, REPO_LINE, `const REPO = ${JSON.stringify(MODEL_BASE)};`);
  worker = replaceOnce(worker, 'const res = await fetch(url);',
    'const res = await Promise.reject(new Error("Model file not readable from browser storage: " + name + ". Return to Download to retry."));');
  return { source: worker, urls, texts };
}

export function webgpuAvailable() {
  return typeof navigator !== 'undefined' && !!navigator.gpu;
}

/** How much of the model this browser already holds. */
export async function modelCacheInfo(cachesImpl = globalThis.caches) {
  const out = { files: 0, bytes: 0, complete: false, total: ENGINE.modelFiles.length, totalBytes: ENGINE.modelBytes };
  if (!cachesImpl) return out;
  try {
    if (!(await cachesImpl.has(ENGINE.cache))) return out;
    const cache = await cachesImpl.open(ENGINE.cache);
    for (const name of ENGINE.modelFiles) {
      const hit = await cache.match(MODEL_BASE + name);
      if (!hit) continue;
      out.files++;
      out.bytes += Number(hit.headers.get('content-length')) || 0;
    }
    out.complete = out.files === ENGINE.modelFiles.length;
  } catch { /* Cache API unavailable */ }
  return out;
}

/** Download to disk one file at a time without materializing model-sized JS buffers.
 *  Completed files are retained if WebKit closes the tab or the network fails. */
export async function downloadModelCache({ cachesImpl = globalThis.caches,
  fetchImpl = globalThis.fetch.bind(globalThis), onProgress = () => {} } = {}) {
  if (!cachesImpl) throw new Error('This browser does not provide model storage.');
  const cache = await cachesImpl.open(ENGINE.cache);
  let done = 0;
  for (const name of ENGINE.modelFiles) {
    const url = MODEL_BASE + name;
    if (!(await cache.match(url))) {
      onProgress({ done, total: ENGINE.modelFiles.length, name });
      const response = await fetchImpl(url);
      if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
      // Give CacheStorage the response directly. No arrayBuffer() or cloning.
      await cache.put(url, response);
      if (!(await cache.match(url))) throw new Error(`Browser storage did not retain ${name}.`);
    }
    onProgress({ done: ++done, total: ENGINE.modelFiles.length, name });
  }
  return modelCacheInfo(cachesImpl);
}

export async function clearModelCache(cachesImpl = globalThis.caches) {
  if (cachesImpl) await cachesImpl.delete(ENGINE.cache);
}

/** Talks to the engine worker. One operation at a time. */
export class WebGpuEngine {
  constructor({ createWorker = null } = {}) {
    this.custom = !!createWorker;
    this.createWorker = createWorker || (async () => {
      const { source } = await buildEngineSource();
      const url = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
      return new Worker(url, { type: 'module', name: 'yue2-webgpu' });
    });
    this.worker = null;
    this.ready = null;
    this.info = null;
    this.op = null;
    this.listeners = new Set();
  }

  on(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); }
  _emit(event) { for (const fn of this.listeners) { try { fn(event); } catch { /* listener bug */ } } }

  async _ensureWorker() {
    if (this.worker) return this.worker;
    this.worker = await this.createWorker();
    this.worker.onmessage = (e) => this._onMessage(e.data);
    this.worker.onerror = (e) => {
      const err = new Error(e?.message || 'The browser engine stopped.');
      this.op?.reject(err);
      this.op = null;
      this.ready = null;
      this.worker = null;
      this._emit({ type: 'error', msg: err.message });
    };
    return this.worker;
  }

  _onMessage(m) {
    this._emit(m);
    const op = this.op;
    if (!op) return;
    if (m.type === 'error') { this.op = null; op.reject(new Error(m.msg)); return; }
    if (op.kind === 'load' && m.type === 'ready') { this.op = null; this.info = m; op.resolve(m); return; }
    if (op.kind === 'generate') {
      if (m.type === 'audio') {
        if (!op.l) { op.l = new Float32Array(m.total); op.r = new Float32Array(m.total); }
        op.l.set(m.l, m.offset);
        op.r.set(m.r, m.offset);
        op.received = Math.max(op.received || 0, m.offset + m.l.length);
      } else if (m.type === 'done') {
        this.op = null;
        op.resolve({ ...m, l: op.l || new Float32Array(0), r: op.r || new Float32Array(0) });
      }
    }
  }

  /** Download (first time) and compile the model. Safe to call more than once. */
  load() {
    if (!this.ready) {
      this.ready = (async () => {
        if (!this.custom && !webgpuAvailable()) throw new Error('This browser has no WebGPU, so songs need the music-box server.');
        const worker = await this._ensureWorker();
        return new Promise((resolve, reject) => {
          this.op = { kind: 'load', resolve, reject };
          worker.postMessage({ type: 'init' });
        });
      })().catch((err) => { this.ready = null; throw err; });
    }
    return this.ready;
  }

  /** opts: { style, lyrics, cot, seed, seconds, steps, forcePrefix? } */
  async generate(opts) {
    await this.load();
    if (this.op) throw new Error('The browser engine is busy.');
    return new Promise((resolve, reject) => {
      this.op = { kind: 'generate', resolve, reject };
      this.worker.postMessage({ type: 'generate', opts: { ...opts, debug: true } });
    });
  }

  stop() { this.worker?.postMessage({ type: 'stop' }); }
}
