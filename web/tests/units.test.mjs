import test from 'node:test';
import assert from 'node:assert/strict';
import { parseSeed, randomSeed, seedsFor, SEED_MAX } from '../js/seed.js';
import { loadSettings, saveSettings, SETTINGS_KEY, DEFAULTS } from '../js/settings.js';
import { crc32 } from '../js/crc32.js';
import { createZip, readZip } from '../js/zip.js';
import { toServerRequest, slug, defaultTitle } from '../js/library.js';

test('seeds: parse, random range, versions', () => {
  assert.equal(parseSeed(''), null);
  assert.equal(parseSeed(' 831,001 '), 831001);
  assert.equal(parseSeed(String(SEED_MAX)), SEED_MAX);
  for (const bad of ['-1', '1.5', 'abc', String(SEED_MAX + 1), '1e5']) assert.throws(() => parseSeed(bad), RangeError);
  for (let i = 0; i < 200; i++) {
    const s = randomSeed();
    assert.ok(Number.isInteger(s) && s >= 0 && s <= SEED_MAX);
  }
  assert.deepEqual(seedsFor({ typed: 10, count: 3 }), [10, 11, 12]);
  assert.deepEqual(seedsFor({ typed: SEED_MAX, count: 2 }), [SEED_MAX, 0]);
  let n = 0;
  assert.deepEqual(seedsFor({ typed: null, count: 2, random: () => ++n }), [1, 2]);
});

test('settings: defaults, merge, bad data, wrong types ignored', () => {
  const mem = new Map();
  const storage = { getItem: (k) => mem.get(k) ?? null, setItem: (k, v) => mem.set(k, v) };
  assert.deepEqual(loadSettings(storage), { ...DEFAULTS });
  saveSettings({ cot: 'melody', seedLocked: true }, storage);
  assert.equal(loadSettings(storage).cot, 'melody');
  assert.equal(loadSettings(storage).seedLocked, true);
  mem.set(SETTINGS_KEY, '{not json');
  assert.equal(loadSettings(storage).cot, 'full');
  mem.set(SETTINGS_KEY, JSON.stringify({ versions: 'two' }));
  assert.equal(loadSettings(storage).versions, 1);
  const throwing = { getItem() { throw new Error('blocked'); }, setItem() { throw new Error('blocked'); } };
  assert.equal(loadSettings(throwing).cot, 'full');
  assert.equal(saveSettings({ cot: 'off' }, throwing).cot, 'off');
});

test('crc32 matches the standard check value', () => {
  assert.equal(crc32(new TextEncoder().encode('123456789')), 0xcbf43926);
});

test('zip: write then read back, unicode names, big-ish file', async () => {
  const big = new Uint8Array(5 * 1024 * 1024).map((_, i) => i * 7);
  const zip = await createZip([
    { name: 'a/song.json', data: '{"x":1}' },
    { name: 'a/naïve ♪.txt', data: 'hé' },
    { name: 'a/big.bin', data: new Blob([big]) },
  ]);
  const entries = await readZip(zip);
  assert.deepEqual(entries.map((e) => e.name), ['a/song.json', 'a/naïve ♪.txt', 'a/big.bin']);
  assert.equal(await (await entries[1].blob()).text(), 'hé');
  const back = new Uint8Array(await (await entries[2].blob()).arrayBuffer());
  assert.equal(back.length, big.length);
  assert.equal(crc32(back), entries[2].crc32);
});

test('zip: python zipfile can read our archives and we read deflated ones', async () => {
  const { execFileSync } = await import('node:child_process');
  const { writeFileSync, readFileSync, mkdtempSync } = await import('node:fs');
  const { join } = await import('node:path');
  const { tmpdir } = await import('node:os');
  const dir = mkdtempSync(join(tmpdir(), 'mbzip-'));
  const ours = join(dir, 'ours.zip');
  writeFileSync(ours, Buffer.from(await (await createZip([{ name: 'x/y.txt', data: 'hello' }])).arrayBuffer()));
  const out = execFileSync('python3', ['-I', '-c',
    'import sys,zipfile;z=zipfile.ZipFile(sys.argv[1]);assert z.testzip() is None;print(z.read("x/y.txt").decode())', ours]);
  assert.equal(out.toString().trim(), 'hello');
  const theirs = join(dir, 'theirs.zip');
  execFileSync('python3', ['-I', '-c',
    'import sys,zipfile;z=zipfile.ZipFile(sys.argv[1],"w",zipfile.ZIP_DEFLATED);z.writestr("s/song.json","{}"*500);z.close()', theirs]);
  const entries = await readZip(new Blob([readFileSync(theirs)]));
  assert.equal(entries[0].method, 8);
  assert.equal(await (await entries[0].blob()).text(), '{}'.repeat(500));
});

test('request mapping and names', () => {
  const req = toServerRequest({ style: 's', lyrics: 'l', cot: 'off', abc: 'X:1', cfgScale: '1.2', steps: '', maxSeconds: '30' }, 5);
  assert.deepEqual(req, { style: 's', lyrics: 'l', cot: 'off', abc: null, cfg_scale: 1.2, steps: null, max_seconds: 30, seed: 5 });
  assert.throws(() => toServerRequest({}, -1));
  assert.equal(slug('Café Night — Part 2!'), 'cafe-night-part-2');
  assert.equal(defaultTitle({ lyrics: '[Verse]\nSoft morning light\n', style: 'pop' }), 'Soft morning light');
  assert.equal(defaultTitle({ lyrics: '', style: 'indie pop, warm' }), 'indie pop');
});
