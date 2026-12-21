// Runs browser (WebGPU) jobs one at a time and saves each finished song.
// Jobs live in IndexedDB like server jobs, so a reload picks them up again;
// a job that was running when the page closed starts over with the same seed.
import { songFilesFromEngine } from './artifacts.js';
import { MODEL_BASE } from './engine-webgpu.js';

export const DEFAULT_SECONDS = 60;
export const DEFAULT_STEPS = 12;
const EOD = 151643, ABC_START = 151847, ABC_END = 151848, MUSIC_START = 151851;
const INSTR = {
  off: 'Generate music with codec tokens from the given conditions.',
  melody: 'Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.',
  full: 'Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.',
};

/** Engine options for one request. Exported for tests. */
export function engineOptions(request) {
  const seconds = Math.max(10, Math.min(240, Math.round(request.max_seconds || DEFAULT_SECONDS)));
  const steps = Math.max(4, Math.min(64, Math.round(request.steps || DEFAULT_STEPS)));
  return { style: request.style, lyrics: request.lyrics, cot: request.cot, seed: request.seed >>> 0, seconds, steps };
}

/** Token prefix for a song with the person's own ABC score (the engine then skips planning). */
export function scorePrefix(tokenizer, request) {
  const text = `${INSTR[request.cot]}\n[Tags]\n${request.style}\n[Lyrics]\n${request.lyrics}\n`;
  return [EOD, ...tokenizer.encode(text), ABC_START, ...tokenizer.encode(request.abc), ABC_END, MUSIC_START];
}

export class LocalRunner {
  constructor({ lib, engine, loadTokenizer = null, onChange = () => {}, now = () => Date.now() }) {
    Object.assign(this, { lib, engine, loadTokenizer, onChange, now });
    this.running = null;
    this.cancelled = new Set();
    this.loadSeconds = null;
    lib.onCancelLocal = (jobId) => this.cancel(jobId);
  }

  cancel(jobId) {
    this.cancelled.add(jobId);
    if (this.running === jobId) this.engine.stop();
  }

  async _update(jobId, patch) {
    await this.lib.db.update('jobs', jobId, (j) => ({ ...j, ...patch }));
    this.onChange('jobs');
  }

  /** Start any queued browser jobs; resolves when the queue is empty. */
  async kick() {
    if (this._loop) return this._loop;
    this._loop = (async () => {
      try {
        for (;;) {
          const jobs = (await this.lib.jobs()).filter((j) => j.kind === 'webgpu' && ['queued', 'running', 'importing'].includes(j.state))
            .sort((a, b) => a.createdAt - b.createdAt);
          if (!jobs.length) return;
          await this._run(jobs[0]);
        }
      } finally {
        this._loop = null;
      }
    })();
    return this._loop;
  }

  async _run(job) {
    const id = job.jobId;
    this.running = id;
    const log = [];
    const stamp = () => new Date(this.now()).toISOString().slice(11, 19);
    let lastSave = 0;
    const progress = (patch) => {
      const t = this.now();
      if (t - lastSave < 400 && !patch.force) return;
      lastSave = t;
      delete patch.force;
      this._update(id, patch).catch(() => {});
    };
    const off = this.engine.on((m) => {
      if (m.type === 'status' || m.type === 'log') log.push(`${stamp()} ${m.msg}`);
      if (m.type === 'file' && !this.engine.info) {
        this._files = { ...(this._files || {}), [m.name]: m };
        const files = Object.values(this._files);
        const loaded = files.reduce((n, f) => n + (f.loaded || 0), 0);
        progress({ state: 'running', stage: 'loading model', progress: 0, message: `${Math.round(loaded / 1e6)} MB of the model ready` });
      } else if (m.type === 'status' && !this.engine.info) {
        progress({ state: 'running', stage: 'loading model', message: m.msg });
      } else if (m.type === 'progress') {
        const map = {
          prefill: ['reading the prompt', 0.01],
          abc: ['planning score', Math.min(0.15, 0.15 * (m.n || 0) / 1024)],
          sem: ['semantic tokens', 0.15 + 0.55 * Math.min(1, (m.n || 0) / (m.max || 1))],
          nar: ['acoustic latents', 0.7 + 0.25 * Math.min(1, (m.n || 0) / (m.max || 1))],
        }[m.phase];
        if (map) {
          const msg = m.phase === 'sem' ? `${m.n} tokens (${Math.round((m.n || 0) / 25)} s of music)` : m.tps ? `${m.tps.toFixed(1)} tokens/s` : '';
          progress({ state: 'running', stage: map[0], progress: map[1], message: msg, force: !!m.done });
          if (m.done) log.push(`${stamp()} [${m.phase}] ${m.n} tokens${m.tps ? `, ${m.tps.toFixed(1)}/s` : ''}`);
        }
      } else if (m.type === 'audio') {
        progress({ state: 'running', stage: 'decoding audio', progress: 0.95 + 0.05 * ((m.offset + m.l.length) / m.total) });
      }
    });
    try {
      await this._update(id, { state: 'running', stage: 'starting', progress: 0, error: null });
      if (!this.engine.info) {
        const t0 = this.now();
        log.push(`${stamp()} loading the YuE2 browser model`);
        const info = await this.engine.load();
        this.loadSeconds = Math.round(this.now() - t0) / 1000;
        log.push(`${stamp()} model ready on ${info.adapter} (decoder ${info.decoder}, flow matching ${info.nar})`);
      }
      if (this.cancelled.has(id)) throw Object.assign(new Error('cancelled'), { cancelled: true });
      const opts = engineOptions(job.request);
      if (job.request.abc && job.request.cot !== 'off') {
        if (!this.loadTokenizer) throw new Error('Using your own score needs the tokenizer, which did not load.');
        opts.forcePrefix = scorePrefix(await this.loadTokenizer(), job.request);
      }
      log.push(`${stamp()} generating: seed ${opts.seed}, ${opts.seconds} s max, ${opts.steps} flow steps, plan ${opts.cot}`);
      const result = await this.engine.generate(opts);
      if (this.cancelled.has(id)) throw Object.assign(new Error('cancelled'), { cancelled: true });
      log.push(`${stamp()} done in ${((result.timing?.total || 0) / 1000).toFixed(1)} s${result.truncated ? ' (hit the length limit)' : ''}`);
      const request = { ...job.request, seconds: opts.seconds, steps: opts.steps };
      const made = songFilesFromEngine({ request, result, engineInfo: this.engine.info || {}, log, loadSeconds: this.loadSeconds,
        userAbc: job.request.abc || null });
      await this.lib.saveLocalSong(id, made);
      return true;
    } catch (err) {
      const cancelled = err.cancelled || this.cancelled.has(id) || /stopped/.test(err.message);
      await this._update(id, cancelled
        ? { state: 'cancelled', stage: 'cancelled' }
        : { state: 'failed', stage: 'failed', error: err.message });
      return false;
    } finally {
      off();
      this.running = null;
      this.cancelled.delete(id);
    }
  }
}

/** Load the engine's tokenizer in the page (for songs from your own score). */
export function tokenizerLoader(engineSourcePromise, cachesImpl = globalThis.caches) {
  let tok = null;
  return async () => {
    if (tok) return tok;
    const { urls } = await engineSourcePromise();
    const { Tokenizer } = await import(urls['tokenizer.js']);
    let text = null;
    try {
      const hit = await (await cachesImpl.open('yue2-onnx-v2')).match(MODEL_BASE + 'qwen.tiktoken');
      if (hit) text = await hit.text();
    } catch { /* fall through */ }
    if (!text) text = await (await fetch(MODEL_BASE + 'qwen.tiktoken')).text();
    tok = new Tokenizer(text);
    return tok;
  };
}
