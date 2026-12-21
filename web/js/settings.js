// Small settings and drafts live in localStorage under one versioned key.
// Nothing large and nothing precious goes here: songs are in IndexedDB + OPFS.
export const SETTINGS_KEY = 'music-box:settings:v1';

export const DEFAULTS = Object.freeze({
  engine: '',             // '' = this browser when it has WebGPU, else the server
  serverUrl: '',          // empty = the server that served this page
  cot: 'full',
  cfgScale: '',
  steps: '',
  maxSeconds: '',
  versions: 1,
  seedLocked: false,
  lockedSeed: '',
  deleteServerCopy: false,
  draftTitle: '',
  draftStyle: '',
  draftLyrics: '',
  draftAbc: '',
  libraryFilter: 'all',
  librarySort: 'newest',
  volume: 0.9,
});

function store(storage) {
  try {
    return storage ?? globalThis.localStorage ?? null;
  } catch {
    return null; // access can throw when storage is blocked
  }
}

export function loadSettings(storage) {
  const s = store(storage);
  let saved = {};
  try {
    saved = JSON.parse(s?.getItem(SETTINGS_KEY) || '{}') || {};
  } catch {
    saved = {};
  }
  const out = { ...DEFAULTS };
  for (const key of Object.keys(DEFAULTS)) {
    if (key in saved && typeof saved[key] === typeof DEFAULTS[key]) out[key] = saved[key];
  }
  return out;
}

export function saveSettings(patch, storage) {
  const s = store(storage);
  const next = { ...loadSettings(s), ...patch };
  try {
    s?.setItem(SETTINGS_KEY, JSON.stringify(next));
  } catch {
    // quota or private mode: settings simply don't persist
  }
  return next;
}
