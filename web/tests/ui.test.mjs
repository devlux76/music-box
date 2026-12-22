// UI smoke test: loads index.html + app.js in jsdom against the real server
// (test backend), with IndexedDB and OPFS fakes standing in for the browser.
// It is not a real browser: no Worker, no audio decoding, no real OPFS.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { readFileSync, mkdtempSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, join } from 'node:path';
import { tmpdir } from 'node:os';
import { JSDOM } from 'jsdom';
import { IDBFactory, IDBKeyRange } from 'fake-indexeddb';
import { FakeDir } from './fake-opfs.mjs';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
let server;

test.after(() => server?.kill());

async function startServer() {
  const dataDir = mkdtempSync(join(tmpdir(), 'mb-ui-'));
  server = spawn('python3', ['-m', 'server', '--backend', 'mock', '--port', '0', '--data-dir', dataDir, '--mock-delay', '0.05'],
    { cwd: ROOT, stdio: ['ignore', 'pipe', 'inherit'] });
  return new Promise((resolve) => {
    let out = '';
    server.stdout.on('data', (d) => { out += d; const m = out.match(/running at (http:\/\/localhost:\d+)/); if (m) resolve(m[1]); });
  });
}

const until = async (fn, ms = 20000) => {
  const end = Date.now() + ms;
  for (;;) {
    const v = await fn();
    if (v) return v;
    if (Date.now() > end) throw new Error('timed out');
    await new Promise((r) => setTimeout(r, 50));
  }
};

test('create a song from the form, see it in the library, open details, export', async () => {
  const base = await startServer();
  const html = readFileSync(join(ROOT, 'web', 'index.html'), 'utf8');
  const dom = new JSDOM(html, { url: `${base}/`, pretendToBeVisual: true });
  const { window } = dom;
  const root = new FakeDir();
  const downloads = [];
  // Expose the jsdom window as the global browser environment for app.js.
  for (const key of ['window', 'document', 'Node', 'HTMLElement', 'Event', 'localStorage', 'location']) {
    Object.defineProperty(globalThis, key, { value: window[key], configurable: true, writable: true });
  }
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: {
    storage: {
      getDirectory: async () => root,
      estimate: async () => ({ usage: 1234, quota: 10 ** 9 }),
      persisted: async () => false,
      persist: async () => true,
    },
    clipboard: { writeText: async () => {} },
  } });
  globalThis.indexedDB = new IDBFactory();
  globalThis.IDBKeyRange = IDBKeyRange;
  window.HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  window.HTMLDialogElement.prototype.close = function (v) { this.open = false; this.returnValue = v ?? ''; this.dispatchEvent(new window.Event('close')); };
  window.HTMLMediaElement.prototype.play = async function () {};
  window.HTMLMediaElement.prototype.pause = function () {};
  URL.createObjectURL = (blob) => { downloads.push(blob); return 'blob:test'; };
  URL.revokeObjectURL = () => {};
  window.HTMLAnchorElement.prototype.click = function () { downloads.push(this.download); };
  globalThis.confirm = () => true;

  // Node's fetch needs absolute URLs; a browser resolves '' against the page.
  window.localStorage.setItem('music-box:settings:v1', JSON.stringify({ engine: "server", serverUrl: base }));
  process.on('unhandledRejection', (e) => console.error('unhandled', e));
  await import(pathToFileURL(join(ROOT, 'web', 'js', 'app.js')).href + '?ui');
  const $ = (s) => window.document.querySelector(s);
  await until(() => $('#server-status').classList.contains('ok'));
  assert.match($('#server-status').textContent, /mock/);

  const form = $('#create-form').elements;
  form.style.value = 'test style, bright';
  form.lyrics.value = '[Verse]\nhello there';
  $('#roll-seed').click();
  const seed = Number(form.seed.value);
  assert.ok(Number.isInteger(seed));
  form.versions.value = '2';
  $('#create-form').dispatchEvent(new window.Event('submit', { cancelable: true }));

  await until(() => window.document.querySelectorAll('#songs li').length === 2);
  const metas = [...window.document.querySelectorAll('#songs .meta')].map((m) => m.textContent);
  assert.ok(metas.some((t) => t.includes(`seed ${seed}`)), metas.join('|'));
  assert.ok(metas.some((t) => t.includes(`seed ${(seed + 1) % 2 ** 32}`)), metas.join('|'));
  assert.equal(form.seed.value, '', 'an unkept seed clears after use');

  // settings and drafts land in localStorage
  await until(() => (window.localStorage.getItem('music-box:settings:v1') || '').includes('test style'));

  // details sheet lists every file and the seed
  const firstRow = $('#songs li');
  [...firstRow.querySelectorAll('button')].find((b) => b.textContent === 'Details').click();
  await until(() => $('#details').open && $('#d-body table'));
  const rows = [...$('#d-body table').querySelectorAll('tbody tr')].map((r) => r.firstChild.textContent);
  assert.ok(rows.includes('audio.wav') && rows.includes('latents.npy') && rows.includes('semantic_tokens.npy'), rows.join(','));

  // "Same seed again" puts the seed back in the form
  [...$('#d-body').querySelectorAll('button')].find((b) => b.textContent === 'Same seed again').click();
  assert.match(form.seed.value, /^\d+$/);

  // download everything as a ZIP
  [...firstRow.querySelectorAll('button')].find((b) => b.textContent === 'Everything').click();
  await until(() => downloads.some((d) => typeof d === 'string' && d.endsWith('.music-box.zip')));

  // OPFS holds two song folders
  const songsDir = await root.getDirectoryHandle('songs');
  assert.equal(songsDir.children.size, 2);
  // Browser mode is explicit and must not probe the optional local server,
  // even in a browser without WebGPU (like this jsdom fixture).
  let serverRequests = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (...args) => { serverRequests++; return originalFetch(...args); };
  $('#open-settings').click();
  $('#settings-form').elements.engine.value = '';
  $('#settings').close('save');
  await until(() => $('#server-status').textContent.includes('WebGPU unavailable'));
  assert.equal($('#server-notice').hidden, true);
  assert.equal($('#model-panel').hidden, false);
  assert.equal(serverRequests, 0, 'browser mode does not contact the server');
  globalThis.fetch = originalFetch;

  window.musicBox.stop();
  window.close();
});
