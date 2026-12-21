const TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

/** Incremental CRC-32 (the one ZIP uses). */
export class Crc32 {
  constructor() { this.crc = 0xffffffff; }
  update(bytes) {
    let c = this.crc;
    for (let i = 0; i < bytes.length; i++) c = TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
    this.crc = c;
    return this;
  }
  digest() { return (this.crc ^ 0xffffffff) >>> 0; }
}

export function crc32(bytes) {
  return new Crc32().update(bytes).digest();
}

export async function crc32Blob(blob) {
  const c = new Crc32();
  const reader = blob.stream().getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    c.update(value);
  }
  return c.digest();
}
