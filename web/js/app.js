// music-box UI. Storage roles:
//   OPFS          every big file of every song (audio, tokens, latents, score, logs…)
//   IndexedDB     song records, pending jobs, style presets
//   localStorage  small settings and the Create form draft
import { Database } from './db.js';
import { SongFiles } from './opfs.js';
import { ServerClient } from './api.js';
import { Library, defaultTitle } from './library.js';
import { loadSettings, saveSettings } from './settings.js';
import { parseSeed, randomSeed, seedsFor } from './seed.js';
import { ENGINE, WebGpuEngine, buildEngineSource, clearModelCache, downloadModelCache, modelCacheInfo, webgpuAvailable } from './engine-webgpu.js';
import { LocalRunner, tokenizerLoader, DEFAULT_SECONDS } from './runner.js';

const $ = (sel, root = document) => root.querySelector(sel);
let settings = loadSettings();
let lib;
let db;
let client;
let songsCache = [];
let playingId = null;
let currentUrl = null;
let serverInfo = null;
let engine = null;   // WebGpuEngine, created on first use
let runner = null;
let engineSource = null;
const GPU_STAGE = 'music-box:gpu-stage';
function loadStage() { try { return localStorage.getItem(GPU_STAGE); } catch { return null; } }
function markStage(s) { try { if (s) localStorage.setItem(GPU_STAGE, s); else localStorage.removeItem(GPU_STAGE); } catch {} }
let interruptedGpu = loadStage();
let loadingModel = false;
async function kickBrowserJobs() {
  interruptedGpu = null;
  markStage('generating a song');
  try { await runner.kick(); } finally { markStage(null); renderModelPanel(); }
}
const getEngineSource = () => (engineSource ??= buildEngineSource().catch((e) => { engineSource = null; throw e; }));
const currentEngine = () => settings.engine === 'server' ? 'server' : 'webgpu';

const BUILTIN_PRESETS = [
  'warm indie folk, fingerpicked acoustic guitar, soft harmonies',
  'late-night lo-fi hip hop, dusty drums, mellow keys',
  'big-room synth pop, bright arpeggios, confident female vocal',
  'gritty blues rock, overdriven guitar, raspy male vocal',
  'cinematic orchestral, swelling strings, choir',
];

// ── small DOM helper (text only, never innerHTML with data) ─────────────
function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'value' || k === 'checked' || (k in el && typeof v !== 'string')) el[k] = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) el.append(c instanceof Node ? c : String(c));
  return el;
}

function toast(text, ms = 3500) {
  const t = $('#toast');
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, ms);
}

function banner(text) {
  const b = $('#banner');
  b.textContent = text || '';
  b.hidden = !text;
}

const fmtBytes = (n) => {
  if (!Number.isFinite(n)) return '?';
  const u = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
  return `${n.toFixed(n < 10 && i ? 1 : 0)} ${u[i]}`;
};
const fmtTime = (s) => (Number.isFinite(s) ? `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}` : '');
const fmtDate = (ms) => new Date(ms).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
const PLAN_LABEL = { full: 'melody + chords', melody: 'melody plan', off: 'no plan' };

// ── downloads ────────────────────────────────────────────────────────────
async function saveBlob(blob, filename) {
  if (window.showSaveFilePicker && blob.size > 50 * 1024 * 1024) {
    try {
      const handle = await window.showSaveFilePicker({ suggestedName: filename });
      const w = await handle.createWritable();
      await blob.stream().pipeTo(w);
      return;
    } catch (err) {
      if (err?.name === 'AbortError') return;
    }
  }
  const url = URL.createObjectURL(blob);
  const a = h('a', { href: url, download: filename });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

// ── storage ──────────────────────────────────────────────────────────────
async function askPersist(quiet = false) {
  if (!navigator.storage?.persist) return false;
  const already = await navigator.storage.persisted?.();
  if (already) return true;
  const ok = await navigator.storage.persist();
  if (!quiet) toast(ok ? 'This browser will keep your songs unless you clear them yourself.' : 'The browser said no for now. Export your library to keep a copy safe.');
  await renderStorage();
  return ok;
}

async function renderStorage() {
  const text = $('#storage-text');
  if (!navigator.storage?.estimate) { text.textContent = 'This browser does not report storage use.'; return; }
  const { usage = 0, quota = 0 } = await navigator.storage.estimate();
  const persisted = await navigator.storage.persisted?.();
  $('#storage-fill').style.width = quota ? `${Math.min(100, (usage / quota) * 100).toFixed(1)}%` : '0';
  const model = await modelCacheInfo();
  text.textContent = `${fmtBytes(usage)} used of about ${fmtBytes(quota)} available` +
    (model.bytes ? ` (the YuE2 model is ${fmtBytes(model.bytes)} of that). ` : '. ') +
    (persisted ? 'Protected from automatic clearing.' : 'Not yet protected from automatic clearing.');
  $('#persist-btn').hidden = !!persisted;
}

// ── server status ────────────────────────────────────────────────────────
// Served by the music-box server itself ('' = same origin), or a copy hosted
// elsewhere (GitHub Pages) that talks to the server on this Mac.
const LOCAL_SERVER = 'http://localhost:8787';
const servedByServer = () => ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname);
const serverBase = () => settings.serverUrl || (servedByServer() ? '' : LOCAL_SERVER);

function renderServerNotice(online) {
  const box = $('#server-notice');
  const hosted = !servedByServer();
  const useServer = currentEngine() === 'server';
  const parts = [];
  if (useServer && !online) {
    parts.push(h('p', {}, h('strong', {}, 'Making songs needs the music-box server running on your Mac. '),
      'In the music-box folder, run ', h('code', {}, './start.sh'), '. Your library, playback, downloads, import and export all work without it.'));
  }
  if (hosted && useServer) {
    parts.push(h('p', { class: 'hint' }, 'This copy of the app is served from GitHub Pages and keeps its own library in this browser, separate from the copy at ',
      h('code', {}, LOCAL_SERVER), '. Export and import move songs between them. Safari may block this page from reaching the server on your Mac; if songs won\'t start, use Chrome or open ',
      h('code', {}, LOCAL_SERVER), ' instead.'));
  }
  box.replaceChildren(...parts);
  box.hidden = parts.length === 0;
}

async function refreshServer() {
  const el = $('#server-status');
  if (currentEngine() !== 'server') {
    serverInfo = null;
    el.className = 'server';
    $('.label', el).textContent = webgpuAvailable() ? 'Browser mode' : 'WebGPU unavailable';
    el.removeAttribute('title');
    renderServerNotice(false);
    return;
  }
  const checkedClient = client;
  try {
    const info = await checkedClient.info();
    if (currentEngine() !== 'server' || client !== checkedClient) return;
    serverInfo = info;
    el.className = 'server ok';
    const model = serverInfo.backend === 'mock' ? 'test tones (not YuE2)' : `${serverInfo.model} ${serverInfo.variant || ''}`;
    $('.label', el).textContent = `${serverInfo.backend} · ${model}`;
    el.title = JSON.stringify(serverInfo.versions || {}, null, 1);
    renderServerNotice(true);
  } catch {
    if (currentEngine() !== 'server' || client !== checkedClient) return;
    serverInfo = null;
    el.className = 'server down';
    $('.label', el).textContent = 'Server offline';
    renderServerNotice(false);
  }
}

// ── browser model (WebGPU) ───────────────────────────────────────────────
function getEngine() {
  if (!engine) {
    engine = new WebGpuEngine({
      createWorker: async () => {
        markStage('initializing the GPU');
        const { source } = await getEngineSource();
        return new Worker(URL.createObjectURL(new Blob([source], { type: 'text/javascript' })), { type: 'module', name: 'yue2-webgpu' });
      },
    });
    const files = {};
    engine.on((m) => {
      if (m.type === 'file') {
        files[m.name] = m;
        const loaded = Object.values(files).reduce((n, f) => n + (f.loaded || 0), 0);
        const allCached = Object.values(files).every((f) => f.cached);
        showModelProgress(loaded / ENGINE.modelBytes, allCached ? 'Reading the model from this browser…'
          : `Downloading the model: ${fmtBytes(loaded)} of ${fmtBytes(ENGINE.modelBytes)}`);
      } else if (m.type === 'status' && !engine.info) {
        markStage(m.msg);
        showModelProgress(null, m.msg);
      } else if (m.type === 'ready') {
        markStage(runner?.running ? 'generating a song' : null);
        renderModelPanel();
      } else if (m.type === 'error' && !engine.info) {
        $('#model-text').textContent = `The browser model could not start: ${m.msg}`;
        $('#model-bar').hidden = true;
      }
    });
    runner = new LocalRunner({ lib, engine, loadTokenizer: tokenizerLoader(getEngineSource), onChange: () => renderQueue() });
  }
  return engine;
}

function showModelProgress(fraction, text) {
  $('#model-text').textContent = text;
  const bar = $('#model-bar');
  bar.hidden = false;
  if (fraction !== null) bar.firstElementChild.style.width = `${Math.min(100, fraction * 100).toFixed(1)}%`;
  $('#model-load').disabled = true;
}

async function renderModelPanel() {
  const panel = $('#model-panel');
  const useBrowser = currentEngine() === 'webgpu';
  panel.hidden = !useBrowser;
  const guidance = fields().cfgScale;
  guidance.disabled = useBrowser;
  guidance.placeholder = useBrowser ? 'Not used here' : 'Default';
  fields().maxSeconds.placeholder = useBrowser ? String(DEFAULT_SECONDS) : 'Full';
  fields().maxSeconds.max = useBrowser ? '240' : '600';
  if (!useBrowser || loadingModel) return;
  const load = $('#model-load');
  const clear = $('#model-clear');
  if (!webgpuAvailable()) {
    $('#model-text').textContent = 'This browser has no WebGPU. Use Chrome, Edge or Safari 26, or switch to the server in Settings.';
    load.hidden = true; clear.hidden = true;
    return;
  }
  if (engine?.info) {
    $('#model-text').textContent = `YuE2 is ready on ${engine.info.adapter || 'your GPU'}.`;
    $('#model-bar').hidden = true;
    load.hidden = true;
    clear.hidden = true;
    return;
  }
  const info = await modelCacheInfo();
  $('#model-bar').hidden = true;
  load.disabled = false;
  load.hidden = false;
  clear.hidden = info.files === 0;
  if (interruptedGpu) {
    $('#model-text').textContent = `The browser closed while ${interruptedGpu}. This may be a memory limit. ${info.complete ? 'The downloaded model is still here; retry loading if you want.' : 'Some model files are missing; resume downloading without loading the GPU.'}`;
    load.textContent = info.complete ? 'Retry load' : 'Resume download';
  } else if (info.complete) {
    $('#model-text').textContent = `YuE2 is downloaded (${fmtBytes(info.bytes)} in this browser).`;
    load.textContent = 'Load now';
  } else if (info.files) {
    $('#model-text').textContent = `YuE2 is partly downloaded (${fmtBytes(info.bytes)} of ${fmtBytes(info.totalBytes)}).`;
    load.textContent = 'Finish download';
  } else {
    $('#model-text').textContent = `YuE2 runs in this browser after a one-time ${fmtBytes(ENGINE.modelBytes)} download.`;
    load.textContent = 'Download';
  }
}

async function loadModel() {
  if (loadingModel) return;
  loadingModel = true;
  let error = null;
  try {
    // Request persistent storage during the button gesture, before download.
    await askPersist(true);
    const cached = await modelCacheInfo();
    if (!cached.complete) {
      await downloadModelCache({ onProgress: ({ done, total, name }) =>
        showModelProgress(done / total, `Saving model to disk: ${done}/${total} files — ${name}`) });
      // Download and GPU compilation are separate actions.
      interruptedGpu = null;
    } else {
      interruptedGpu = null;
      markStage('loading the GPU model from disk');
      showModelProgress(null, 'Loading the saved model into the GPU…');
      await getEngine().load();
      markStage(null);
      if ((await lib.jobs()).some(j => j.kind === 'webgpu' && ['queued','running','importing'].includes(j.state))) {
        kickBrowserJobs();
      }
    }
  } catch (e) {
    error = e.message;
    markStage(null);
  } finally {
    loadingModel = false;
  }
  await renderModelPanel();
  if (error) {
    $('#model-text').textContent = `The model could not start: ${error}`;
    $('#model-bar').hidden = true;
    $('#model-load').disabled = false;
  }
  renderStorage();
}

async function clearModel() {
  if (!confirm(`Remove the downloaded YuE2 model (${fmtBytes(ENGINE.modelBytes)}) from this browser? Your songs stay. You can download it again later.`)) return;
  await clearModelCache();
  interruptedGpu = null; markStage(null);
  renderModelPanel();
  renderStorage();
}

// ── create form ──────────────────────────────────────────────────────────
const form = () => $('#create-form');
// Use .elements: on a <form>, .style and .title are the element's own properties.
const fields = () => $('#create-form').elements;

function readForm() {
  const f = fields();
  return {
    title: f.title.value, style: f.style.value, lyrics: f.lyrics.value, abc: f.abc.value,
    cot: f.cot.value, cfgScale: f.cfgScale.value, steps: f.steps.value, maxSeconds: f.maxSeconds.value,
    versions: Number(f.versions.value) || 1, seed: f.seed.value, seedLocked: f.seedLocked.checked,
  };
}

function fillForm(values) {
  const f = fields();
  for (const [k, v] of Object.entries(values)) {
    if (!f[k]) continue;
    if (f[k].type === 'checkbox') f[k].checked = !!v;
    else f[k].value = v ?? '';
  }
}

let draftTimer;
function saveDraft() {
  clearTimeout(draftTimer);
  draftTimer = setTimeout(() => {
    const v = readForm();
    settings = saveSettings({
      draftTitle: v.title, draftStyle: v.style, draftLyrics: v.lyrics, draftAbc: v.abc, cot: v.cot,
      cfgScale: v.cfgScale, steps: v.steps, maxSeconds: v.maxSeconds, versions: v.versions,
      seedLocked: v.seedLocked, lockedSeed: v.seedLocked ? v.seed : '',
    });
  }, 300);
}

function insertTag(tag) {
  const ta = fields().lyrics;
  const start = ta.selectionStart ?? ta.value.length;
  const before = ta.value.slice(0, start);
  const needsNl = before && !before.endsWith('\n') ? '\n' : '';
  const text = `${needsNl}${before.endsWith('\n\n') || !before ? '' : '\n'}${tag}\n`;
  ta.setRangeText(text, start, ta.selectionEnd ?? start, 'end');
  ta.focus();
  saveDraft();
}

async function renderPresets() {
  const box = $('#presets');
  box.replaceChildren();
  const mine = (await db.getAll('presets')).sort((a, b) => a.createdAt - b.createdAt);
  for (const p of mine) {
    box.append(h('span', { class: 'preset' },
      h('button', { type: 'button', title: p.style, onclick: () => { fields().style.value = p.style; saveDraft(); } }, p.name),
      h('button', { type: 'button', class: 'x', 'aria-label': `Remove preset ${p.name}`,
        onclick: async () => { await db.delete('presets', p.id); renderPresets(); } }, '×')));
  }
  for (const style of BUILTIN_PRESETS) {
    box.append(h('button', { type: 'button', title: style, onclick: () => { fields().style.value = style; saveDraft(); } },
      style.split(',')[0]));
  }
}

async function savePreset() {
  const style = fields().style.value.trim();
  if (!style) { toast('Write a style first.'); return; }
  const name = prompt('Name this style preset', style.split(',')[0].slice(0, 30));
  if (!name) return;
  await db.put('presets', { id: crypto.randomUUID(), name: name.slice(0, 40), style, createdAt: Date.now() });
  renderPresets();
}

async function onCreate(event) {
  event.preventDefault();
  const err = $('#create-error');
  err.hidden = true;
  const v = readForm();
  let typed;
  try {
    typed = parseSeed(v.seed);
  } catch (e) {
    err.textContent = e.message;
    err.hidden = false;
    return;
  }
  if (!v.style.trim()) { err.textContent = 'Describe a style first.'; err.hidden = false; return; }
  if (v.abc.trim() && v.cot === 'off') { err.textContent = 'A score needs the plan set to melody and chords or melody only.'; err.hidden = false; return; }
  const seeds = seedsFor({ typed, count: v.versions });
  const btn = $('#create-btn');
  const which = currentEngine();
  if (which === 'webgpu' && !webgpuAvailable()) {
    err.textContent = 'This browser has no WebGPU. Switch to the music-box server in Settings.';
    err.hidden = false;
    return;
  }
  if (which === 'webgpu' && !engine?.info) {
    err.textContent = 'Download and load the model using the panel first. This keeps model storage separate from GPU loading.';
    err.hidden = false;
    return;
  }
  btn.disabled = true;
  try {
    await lib.startSongs({ ...v, seedSource: typed === null ? 'random' : 'manual' }, seeds, { engine: which });
    if (which === 'webgpu') { getEngine(); kickBrowserJobs(); }
    if (!v.seedLocked) fields().seed.value = '';
    toast(seeds.length > 1 ? `Started ${seeds.length} versions (seeds ${seeds.join(', ')}).` : `Started with seed ${seeds[0]}.`);
    pollSoon(200);
  } catch (e) {
    err.textContent = e.offline ? 'The music-box server on your Mac isn\'t reachable. Start it with ./start.sh and try again.' : e.message;
    err.hidden = false;
  } finally {
    btn.disabled = false;
  }
}

// ── queue ────────────────────────────────────────────────────────────────
let pollTimer;
let pollSoon = function pollSoon(ms = 1500) {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(pollJobs, ms);
};

async function pollJobs() {
  let open = [];
  try {
    open = (await lib.jobs()).filter((j) => !['failed', 'cancelled'].includes(j.state));
  } catch (e) {
    console.warn('jobs', e);
  }
  for (const j of open) {
    if (currentEngine() !== 'server' && j.kind !== 'webgpu') continue;
    try {
      const out = await lib.pollJob(j.jobId);
      if (out?.schema) {
        toast(`Saved “${out.title}” with all of its files.`);
        if (!(await navigator.storage?.persisted?.())) askPersist(true);
      }
    } catch (e) {
      if (!e.offline && e.status !== 404) console.warn('poll', e);
    }
  }
  await renderQueue().catch((e) => console.warn('queue', e));
  pollSoon(open.length ? 1500 : 5000);
}

async function renderQueue() {
  const jobs = (await lib.jobs()).sort((a, b) => a.createdAt - b.createdAt);
  const box = $('#queue');
  box.replaceChildren(...jobs.map((j) => {
    const final = ['failed', 'cancelled'].includes(j.state);
    const pct = Math.round((j.progress || 0) * 100);
    const label = {
      queued: j.kind === 'webgpu' ? 'Waiting its turn in this browser' : 'Waiting for the model', running: `${j.stage || 'working'} · ${pct}%`, importing: 'Saving every file…',
      failed: 'Failed', cancelled: 'Cancelled',
    }[j.state] || j.state;
    return h('div', { class: `job ${j.state}` },
      h('div', { class: 'top' },
        h('strong', {}, j.title),
        h('span', { class: 'hint' }, `seed ${j.request.seed}`),
        final
          ? h('button', { type: 'button', class: 'ghost', onclick: () => lib.dismissJob(j.jobId) }, 'Dismiss')
          : h('button', { type: 'button', class: 'ghost', onclick: () => lib.cancelJob(j.jobId).catch((e) => toast(e.message)) }, 'Cancel')),
      final ? null : h('div', { class: 'bar' }, h('div', { style: `width:${j.state === 'importing' ? 100 : pct}%` })),
      h('div', { class: 'hint' }, label, j.message && !final ? ` · ${j.message}` : ''),
      j.error ? h('div', { class: 'error' }, j.error) : null);
  }));
}

// ── library ──────────────────────────────────────────────────────────────
function matches(song, q) {
  if (!q) return true;
  const hay = [song.title, song.request?.style, song.request?.lyrics, String(song.seed), song.notes].join('\n').toLowerCase();
  return q.toLowerCase().split(/\s+/).every((w) => hay.includes(w));
}

async function renderLibrary() {
  songsCache = await lib.songs();
  const q = $('#search').value.trim();
  const filter = $('#filter').value;
  const sort = $('#sort').value;
  let list = songsCache.filter((s) => matches(s, q) && (filter !== 'favorites' || s.favorite));
  if (sort === 'oldest') list = list.reverse();
  if (sort === 'title') list = [...list].sort((a, b) => a.title.localeCompare(b.title));
  $('#song-count').textContent = songsCache.length ? `(${songsCache.length})` : '';
  $('#empty').hidden = songsCache.length > 0;
  $('#songs').replaceChildren(...list.map(songRow));
  renderStorage();
}

function songRow(song) {
  const dur = song.run?.duration_seconds;
  const total = song.files.reduce((n, f) => n + f.size, 0);
  return h('li', { class: `song${song.id === playingId ? ' playing' : ''}`, dataset: { id: song.id } },
    h('button', { type: 'button', class: 'play', 'aria-label': `Play ${song.title}`, onclick: () => play(song) },
      song.id === playingId && !$('#audio').paused ? '❚❚' : '▶'),
    h('div', { class: 'info' },
      h('div', { class: 'title' }, song.title),
      h('div', { class: 'style' }, song.request?.style || ''),
      h('div', { class: 'meta' },
        h('span', {}, `seed ${song.seed}`),
        dur ? h('span', {}, fmtTime(dur)) : null,
        h('span', {}, PLAN_LABEL[song.request?.cot] || ''),
        h('span', {}, `${song.files.length} files · ${fmtBytes(total)}`),
        song.relation ? h('span', { class: 'tag' }, song.relation) : null,
        song.source === 'imported' ? h('span', { class: 'tag' }, 'imported') : null,
        song.run?.truncated && Object.values(song.run.truncated).some(Boolean) ? h('span', { class: 'tag warn' }, 'hit length limit') : null,
        h('span', {}, fmtDate(song.createdAt)))),
    h('div', { class: 'actions' },
      h('button', { type: 'button', class: `star${song.favorite ? ' on' : ''}`, 'aria-pressed': String(!!song.favorite),
        'aria-label': 'Favorite', onclick: () => lib.updateSong(song.id, { favorite: !song.favorite }) }, song.favorite ? '★' : '☆'),
      h('button', { type: 'button', onclick: () => downloadAudio(song) }, 'Audio'),
      h('button', { type: 'button', onclick: () => downloadBundle(song) }, 'Everything'),
      h('button', { type: 'button', onclick: () => openDetails(song.id) }, 'Details')));
}

async function play(song) {
  const audio = $('#audio');
  if (playingId === song.id) {
    if (audio.paused) audio.play(); else audio.pause();
    return;
  }
  const meta = lib.audioMeta(song);
  if (!meta) { toast('This song has no audio file.'); return; }
  try {
    const file = await lib.file(song, meta.name);
    if (currentUrl) URL.revokeObjectURL(currentUrl);
    currentUrl = URL.createObjectURL(file);
    audio.src = currentUrl;
    audio.volume = settings.volume;
    playingId = song.id;
    $('#now-title').textContent = song.title;
    $('#now-meta').textContent = `seed ${song.seed}`;
    $('#player').hidden = false;
    await audio.play();
  } catch (e) {
    toast(`Could not play: ${e.message}`);
  }
}

async function downloadAudio(song) {
  const meta = lib.audioMeta(song);
  if (!meta) return toast('This song has no audio file.');
  const file = await lib.file(song, meta.name);
  const ext = meta.name.split('.').pop();
  await saveBlob(file, `${lib.folderName(song)}.${ext}`);
}

async function downloadBundle(song) {
  try {
    const { blob, filename } = await lib.exportSong(song);
    await saveBlob(blob, filename);
  } catch (e) {
    toast(`Export failed: ${e.message}`);
  }
}

// ── details sheet ────────────────────────────────────────────────────────
async function openDetails(id) {
  const song = await lib.song(id);
  if (!song) return;
  const dlg = $('#details');
  const title = $('#d-title');
  title.value = song.title;
  title.onchange = () => lib.updateSong(id, { title: title.value.trim() || song.title });
  const body = $('#d-body');
  const r = song.request || {};
  const problems = await lib.check(song);
  const filesTable = h('table', { class: 'files' },
    h('thead', {}, h('tr', {}, h('th', {}, 'File'), h('th', {}, 'What it is'), h('th', {}, 'Size'), h('th', {}, ''))),
    h('tbody', {}, song.files.map((f) => h('tr', {},
      h('td', {}, f.name), h('td', {}, f.role), h('td', { class: 'num' }, fmtBytes(f.size)),
      h('td', {}, h('button', { type: 'button', onclick: async () => saveBlob(await lib.file(song, f.name), `${lib.folderName(song)}-${f.name.replace(/\//g, '_')}`) }, 'Download'))))));
  const scoreMeta = song.files.find((f) => f.role === 'score');
  const logMeta = song.files.find((f) => f.role === 'log');
  const score = scoreMeta ? await (await lib.file(song, scoreMeta.name)).text() : null;
  const log = logMeta ? await (await lib.file(song, logMeta.name)).text() : null;
  const parent = song.parentId ? songsCache.find((s) => s.id === song.parentId) : null;
  const truncated = song.run?.truncated && Object.entries(song.run.truncated).filter(([, v]) => v).map(([k]) => k);

  body.replaceChildren(
    problems.length ? h('p', { class: 'warn' }, `Some files need attention: ${problems.join('; ')}.`) : null,
    truncated?.length ? h('p', { class: 'warn' }, `The model reached its length limit in: ${truncated.join(', ')}. The audio may end early.`) : null,
    h('dl', { class: 'kv' },
      h('dt', {}, 'Seed'), h('dd', {}, String(song.seed), ' ',
        h('button', { type: 'button', class: 'link', onclick: () => navigator.clipboard?.writeText(String(song.seed)).then(() => toast('Seed copied.')) }, 'copy'),
        ` (${song.seedSource === 'manual' ? 'typed' : song.seedSource === 'random' ? 'picked at random' : 'unknown'})`),
      h('dt', {}, 'Plan'), h('dd', {}, PLAN_LABEL[r.cot] || '—'),
      h('dt', {}, 'Guidance'), h('dd', {}, String(r.cfg_scale ?? song.effectiveRequest?.cfg_scale_effective ?? 'default')),
      h('dt', {}, 'Flow steps'), h('dd', {}, String(r.steps ?? song.effectiveRequest?.steps_effective ?? 'default')),
      h('dt', {}, 'Length'), h('dd', {}, song.run?.duration_seconds ? fmtTime(song.run.duration_seconds) : '—'),
      h('dt', {}, 'Made with'), h('dd', {}, song.backend ? `${song.backend.name} · ${song.backend.model || ''} ${song.backend.variant || ''}${song.backend.revision ? ` @ ${song.backend.revision.slice(0, 10)}` : ''}${song.backend.name === 'webgpu' ? ' (in this browser)' : ''}` : '—'),
      h('dt', {}, 'Versions'), h('dd', {}, song.backend?.versions ? Object.entries(song.backend.versions).map(([k, v]) => `${k} ${v}`).join(' · ') : '—'),
      h('dt', {}, 'Timings'), h('dd', {}, song.run?.timings_seconds ? Object.entries(song.run.timings_seconds).map(([k, v]) => `${k} ${v}s`).join(' · ') : '—'),
      h('dt', {}, 'Created'), h('dd', {}, fmtDate(song.createdAt)),
      parent ? h('dt', {}, 'Made from') : null,
      parent ? h('dd', {}, h('button', { type: 'button', class: 'link', onclick: () => openDetails(parent.id) }, parent.title), ` (${song.relation})`) : null),
    h('h3', {}, 'Style'), h('pre', { class: 'block' }, r.style || ''),
    h('h3', {}, 'Lyrics'), h('pre', { class: 'block' }, r.lyrics || '(instrumental)'),
    score ? h('h3', {}, 'Score (ABC)') : null, score ? h('pre', { class: 'block' }, score) : null,
    h('h3', {}, 'Notes'),
    h('textarea', { rows: 2, value: song.notes || '', placeholder: 'Anything you want to remember about this one',
      onchange: (e) => lib.updateSong(id, { notes: e.target.value }) }),
    h('h3', {}, `Files (${song.files.length})`), filesTable,
    log ? h('details', {}, h('summary', {}, 'Generation log'), h('pre', { class: 'block' }, log)) : null,
    h('div', { class: 'sheet-actions' },
      h('button', { type: 'button', onclick: () => { reuse(song, false); dlg.close(); } }, 'Reuse settings'),
      h('button', { type: 'button', onclick: () => { reuse(song, true); dlg.close(); } }, 'Same seed again'),
      score ? h('button', { type: 'button', onclick: () => { editScore(song, score); dlg.close(); } }, 'Edit score') : null,
      song.files.some((f) => f.role === 'latents') && song.backend?.name !== 'webgpu' && currentEngine() === 'server' ? h('button', { type: 'button', onclick: async () => {
        try { await lib.startRerender(song); toast('Rendering the audio again from the saved latents.'); pollSoon(200); dlg.close(); } catch (e) { toast(e.message); }
      } }, 'Re-render audio') : null,
      h('button', { type: 'button', onclick: () => downloadBundle(song) }, 'Download everything'),
      h('button', { type: 'button', class: 'danger', onclick: async () => {
        if (!confirm(`Delete “${song.title}” and all of its files from this browser? Export it first if you want a copy.`)) return;
        if (playingId === song.id) { $('#audio').pause(); playingId = null; $('#player').hidden = true; }
        await lib.deleteSong(song.id);
        dlg.close();
      } }, 'Delete')));
  if (!dlg.open) dlg.showModal();
}

function reuse(song, sameSeed) {
  const r = song.request || {};
  fillForm({
    title: song.title.replace(/ \(\d+\)$/, ''), style: r.style, lyrics: r.lyrics, abc: r.abc || '', cot: r.cot || 'full',
    cfgScale: r.cfg_scale ?? '', steps: r.steps ?? '', maxSeconds: r.max_seconds ?? '',
    seed: sameSeed ? String(song.seed) : '', versions: 1,
  });
  if (r.abc || r.cfg_scale || r.steps || r.max_seconds) $('.advanced').open = true;
  saveDraft();
  fields().style.focus();
  toast(sameSeed ? `Settings and seed ${song.seed} are in the form.` : 'Settings are in the form with a new random seed.');
}

function editScore(song, score) {
  reuse(song, true);
  fillForm({ abc: score, cot: song.request?.cot === 'off' ? 'full' : song.request?.cot, title: `${song.title} (score edit)` });
  $('.advanced').open = true;
  fields().abc.focus();
  toast('The score is in the form. Edit it, then press Create.');
}

// ── import / export ──────────────────────────────────────────────────────
async function exportAll() {
  if (!songsCache.length) return toast('There are no songs to export yet.');
  toast('Preparing your library…');
  try {
    const parts = await lib.exportLibrary();
    for (const p of parts) await saveBlob(p.blob, p.filename);
    await db.put('meta', { key: 'lastExport', at: Date.now() });
    if (parts.length > 1) toast(`Your library was split into ${parts.length} ZIP files to stay under 4 GB each.`);
  } catch (e) {
    toast(`Export failed: ${e.message}`);
  }
}

async function importFiles(files) {
  for (const file of files) {
    toast(`Importing ${file.name}…`);
    try {
      const res = await lib.importArchive(file);
      const bits = [];
      if (res.imported.length) bits.push(`added ${res.imported.length}`);
      if (res.skipped.length) bits.push(`${res.skipped.length} already here`);
      if (res.errors.length) bits.push(`${res.errors.length} could not be read`);
      toast(`${file.name}: ${bits.join(', ') || 'nothing to add'}.`, 6000);
      if (res.errors.length) console.warn(res.errors);
    } catch (e) {
      toast(`${file.name}: ${e.message}`, 6000);
    }
  }
  $('#import-file').value = '';
}

// ── settings ─────────────────────────────────────────────────────────────
function openSettings() {
  const f = $('#settings-form').elements;
  f.engine.value = settings.engine;
  f.serverUrl.value = settings.serverUrl;
  f.deleteServerCopy.checked = settings.deleteServerCopy;
  $('#settings').showModal();
}

function onSettingsClose() {
  if ($('#settings').returnValue !== 'save') return;
  const f = $('#settings-form').elements;
  settings = saveSettings({ engine: f.engine.value, serverUrl: f.serverUrl.value.trim(), deleteServerCopy: f.deleteServerCopy.checked });
  renderModelPanel();
  client = new ServerClient(serverBase());
  lib.client = client;
  refreshServer().then(async () => {
    if (currentEngine() === 'server' && serverInfo) {
      try { await lib.adoptServerJobs(); } catch { /* optional server */ }
    }
    pollSoon(200);
  });
}

// ── start ────────────────────────────────────────────────────────────────
async function main() {
  if (!navigator.storage?.getDirectory) {
    banner('This browser cannot store files privately (OPFS). Use a current Chrome, Edge, Safari or Firefox, and not a private window.');
  }
  try {
    db = await Database.open();
  } catch (e) {
    banner(`This browser blocked its database (${e.message}). Songs can't be kept until that's fixed.`);
    return;
  }
  client = new ServerClient(serverBase());
  const files = new SongFiles({ workerUrl: new URL('./opfs-worker.js', import.meta.url) });
  lib = new Library({
    db, files, client, settings: () => settings,
    onChange: (what) => { if (what === 'songs') renderLibrary(); else renderQueue(); },
  });

  fillForm({
    title: settings.draftTitle, style: settings.draftStyle, lyrics: settings.draftLyrics, abc: settings.draftAbc,
    cot: settings.cot, cfgScale: settings.cfgScale, steps: settings.steps, maxSeconds: settings.maxSeconds,
    versions: String(settings.versions), seedLocked: settings.seedLocked, seed: settings.seedLocked ? settings.lockedSeed : '',
  });
  $('#filter').value = settings.libraryFilter;
  $('#sort').value = settings.librarySort;

  form().addEventListener('input', saveDraft);
  form().addEventListener('change', saveDraft);
  form().addEventListener('submit', onCreate);
  $('#roll-seed').addEventListener('click', () => { fields().seed.value = String(randomSeed()); saveDraft(); });
  $('#section-tags').addEventListener('click', (e) => { const t = e.target.closest('[data-tag]'); if (t) insertTag(t.dataset.tag); });
  $('#save-preset').addEventListener('click', savePreset);
  $('#search').addEventListener('input', renderLibrary);
  $('#filter').addEventListener('change', () => { settings = saveSettings({ libraryFilter: $('#filter').value }); renderLibrary(); });
  $('#sort').addEventListener('change', () => { settings = saveSettings({ librarySort: $('#sort').value }); renderLibrary(); });
  $('#persist-btn').addEventListener('click', () => askPersist());
  $('#export-all').addEventListener('click', exportAll);
  $('#import-file').addEventListener('change', (e) => importFiles([...e.target.files]));
  $('#open-settings').addEventListener('click', openSettings);
  $('#model-load').addEventListener('click', loadModel);
  $('#model-clear').addEventListener('click', clearModel);
  $('#settings').addEventListener('close', onSettingsClose);
  const audio = $('#audio');
  audio.addEventListener('volumechange', () => { settings = saveSettings({ volume: audio.volume }); });
  for (const ev of ['play', 'pause', 'ended']) audio.addEventListener(ev, () => renderLibrary());
  document.addEventListener('dragover', (e) => e.preventDefault());
  document.addEventListener('drop', (e) => {
    const zips = [...(e.dataTransfer?.files || [])].filter((f) => /\.zip$/i.test(f.name));
    if (zips.length) { e.preventDefault(); importFiles(zips); }
  });

  await Promise.all([renderPresets(), renderLibrary(), renderQueue(), refreshServer(), renderModelPanel()]);
  // Never automatically restart a GPU job on page load. Let the user load
  // the model explicitly; a previous tab may have been killed for memory.
  const serverTimer = setInterval(refreshServer, 15000);
  if (serverInfo) {
    try { await lib.adoptServerJobs(); } catch { /* fine */ }
  }
  pollJobs();
  window.musicBox = { // handy in the console, and lets tests stop the timers
    lib, db, settings: () => settings,
    stop() { clearInterval(serverTimer); clearTimeout(pollTimer); pollSoon = () => {}; },
  };
}

main();
