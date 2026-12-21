// Turn the browser engine's output into the same kind of song files the server writes.
import { ENGINE, SAMPLING } from './engine-webgpu.js';

export const SAMPLE_RATE = 48000;
export const FRAME_RATE = 25;
const LAT = 64;
const enc = new TextEncoder();

/** 16-bit PCM stereo WAV from two float channels in [-1, 1]. */
export function wavBytes(left, right, sampleRate = SAMPLE_RATE) {
  const n = left.length;
  const buf = new ArrayBuffer(44 + n * 4);
  const v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); v.setUint32(4, 36 + n * 4, true); str(8, 'WAVE');
  str(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 2, true);
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 4, true); v.setUint16(32, 4, true); v.setUint16(34, 16, true);
  str(36, 'data'); v.setUint32(40, n * 4, true);
  const pcm = new Int16Array(buf, 44, n * 2);
  for (let i = 0; i < n; i++) {
    pcm[2 * i] = Math.round(Math.max(-1, Math.min(1, left[i])) * 32767);
    pcm[2 * i + 1] = Math.round(Math.max(-1, Math.min(1, right[i])) * 32767);
  }
  return new Uint8Array(buf);
}

/** .npy (v1.0) for Int32Array ('<i4') or Float32Array ('<f4'), little-endian hosts. */
export function npyBytes(data, shape) {
  const descr = data instanceof Float32Array ? '<f4' : data instanceof Int32Array ? '<i4' : null;
  if (!descr) throw new TypeError('npyBytes takes Int32Array or Float32Array');
  const count = shape.reduce((a, b) => a * b, 1);
  if (count !== data.length) throw new RangeError('shape does not match data');
  const shapeTxt = `(${shape.join(', ')}${shape.length === 1 ? ',' : ''})`;
  let header = `{'descr': '${descr}', 'fortran_order': False, 'shape': ${shapeTxt}, }`;
  const pad = (64 - ((10 + header.length + 1) % 64)) % 64;
  header += ' '.repeat(pad) + '\n';
  const out = new Uint8Array(10 + header.length + data.byteLength);
  out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0], 0);
  new DataView(out.buffer).setUint16(8, header.length, true);
  out.set(enc.encode(header), 10);
  out.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), 10 + header.length);
  return out;
}

const json = (value) => enc.encode(`${JSON.stringify(value, null, 2)}\n`);

/**
 * result: the engine's "done" message plus l/r audio (debug fields: prefix, abcIds, sem, latent).
 * Returns { files: [{ name, bytes, mime, role }], run }.
 */
export function songFilesFromEngine({ request, result, engineInfo = {}, log = [], loadSeconds = null, userAbc = null }) {
  const dbg = result.debug || {};
  const sem = Int32Array.from(dbg.sem || []);
  const frames = sem.length || Math.round((result.seconds || 0) * FRAME_RATE);
  const files = [];
  const add = (name, bytes, mime, role) => files.push({ name, bytes, mime, role });
  add('audio.wav', wavBytes(result.l, result.r), 'audio/wav', 'audio');
  const abcText = result.abc || userAbc || '';
  if (abcText) add('score.abc', enc.encode(abcText), 'text/vnd.abc', 'score');
  if (dbg.abcIds?.length) add('abc_tokens.npy', npyBytes(Int32Array.from(dbg.abcIds), [dbg.abcIds.length]), 'application/x-npy', 'abc-tokens');
  if (sem.length) add('semantic_tokens.npy', npyBytes(sem, [sem.length]), 'application/x-npy', 'semantic-tokens');
  if (dbg.prefix?.length) add('prompt_tokens.npy', npyBytes(Int32Array.from(dbg.prefix), [dbg.prefix.length]), 'application/x-npy', 'prompt-tokens');
  if (dbg.latent?.length) {
    const latent = Float32Array.from(dbg.latent);
    add('latents.npy', npyBytes(latent, [latent.length / LAT, LAT]), 'application/x-npy', 'latents');
  }
  const timing = Object.fromEntries(Object.entries(result.timing || {})
    .filter(([, v]) => typeof v === 'number')
    .map(([k, v]) => [k === 'total' ? 'total' : k, Math.round(v) / 1000]));
  if (loadSeconds !== null) timing.model_load = loadSeconds;
  const run = {
    backend: 'webgpu',
    model: ENGINE.model,
    base_model: 'm-a-p/YuE2-3B',
    revision: ENGINE.modelRev,
    engine: `${ENGINE.space}@${ENGINE.spaceRev}`,
    variant: 'q4 LM + q4 flow matching, fp16 VAE',
    vae: 'm-a-p/YuE2-Vae (fp16 ONNX)',
    license: ENGINE.license,
    versions: {
      'onnxruntime-web': '1.30.0 (patched, from the engine Space)',
      adapter: engineInfo.adapter || 'unknown',
      decoder: engineInfo.decoder || result.timing?.decoder || 'unknown',
      nar: engineInfo.nar || result.timing?.narImpl || 'unknown',
      features: (engineInfo.features || []).join(' ') || 'unknown',
      userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : 'unknown',
    },
    deterministic: 'same seed, request and browser/GPU should repeat (not verified); seeds do not match PyTorch or MLX',
    seed: request.seed,
    sample_rate: SAMPLE_RATE,
    duration_seconds: frames / FRAME_RATE,
    timings_seconds: timing,
    truncated: { semantic: !!result.truncated },
  };
  const effective = { ...request, backend: 'webgpu', steps_effective: request.steps, seconds_effective: request.seconds,
    sampling: SAMPLING, cfg: 'approximated by the browser build (no guidance setting)' };
  add('request.json', json(effective), 'application/json', 'request');
  add('run.json', json(run), 'application/json', 'run');
  add('log.txt', enc.encode(log.join('\n') + '\n'), 'text/plain', 'log');
  return { files, run, effective };
}
