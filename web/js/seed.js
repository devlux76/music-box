// Seeds are whole numbers from 0 to 4294967295 (unsigned 32-bit), which every
// backend accepts. The browser always picks the seed and sends it, so even a
// "random" song can be made again exactly.
export const SEED_MAX = 0xffffffff;

export function randomSeed(cryptoImpl = globalThis.crypto) {
  const out = new Uint32Array(1);
  cryptoImpl.getRandomValues(out);
  return out[0];
}

/** Parse what the person typed. Returns a number, or null for an empty box. */
export function parseSeed(input) {
  const text = String(input ?? '').trim().replace(/[,_\s]/g, '');
  if (text === '') return null;
  if (!/^\d+$/.test(text)) throw new RangeError('A seed is a whole number from 0 to 4294967295.');
  const value = Number(text);
  if (!Number.isSafeInteger(value) || value > SEED_MAX) {
    throw new RangeError('A seed is a whole number from 0 to 4294967295.');
  }
  return value;
}

/**
 * Seeds for one press of Create. With a typed seed and count > 1, the extra
 * versions take the next seeds (seed+1, seed+2…) so the set is repeatable.
 */
export function seedsFor({ typed, count = 1, random = randomSeed }) {
  const n = Math.max(1, Math.min(8, count | 0));
  if (typed === null || typed === undefined) {
    return Array.from({ length: n }, () => random());
  }
  return Array.from({ length: n }, (_, i) => (typed + i) % (SEED_MAX + 1));
}
