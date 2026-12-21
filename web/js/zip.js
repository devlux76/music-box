// A small ZIP writer and reader for song bundles.
//
// Writer: "stored" (no compression; audio and arrays don't shrink much), UTF-8
// names, and Blob parts so big files from OPFS are never copied into memory.
// Pass a crc32 you already know (we keep one per file in IndexedDB) to skip
// reading the file again. Archives stay under the classic 4 GB ZIP limit;
// exportLibrary() splits a big library into several parts.
//
// Reader: stored and deflated entries (deflate via DecompressionStream), so
// bundles re-zipped by Finder or other tools still import.
import { crc32, crc32Blob } from './crc32.js';

export const ZIP_LIMIT = 0xffffffff - 1024 * 1024; // keep a margin under 4 GB
const enc = new TextEncoder();

function dosDateTime(date) {
  const d = date instanceof Date ? date : new Date(date ?? Date.now());
  const year = Math.max(1980, d.getFullYear());
  const time = (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1);
  const day = ((year - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate();
  return { time, day };
}

function toBlob(data) {
  if (data instanceof Blob) return data;
  if (typeof data === 'string') return new Blob([enc.encode(data)]);
  return new Blob([data]);
}

/**
 * entries: [{ name, data: Blob|Uint8Array|ArrayBuffer|string, crc32?, mtime? }]
 * Returns a Blob holding the ZIP archive.
 */
export async function createZip(entries, { type = 'application/zip' } = {}) {
  const parts = [];
  const central = [];
  let offset = 0;
  if (entries.length > 0xfffe) throw new RangeError('too many files for one ZIP');
  for (const entry of entries) {
    const name = enc.encode(entry.name.replace(/^\/+/, ''));
    const blob = toBlob(entry.data);
    const size = blob.size;
    const crc = entry.crc32 ?? (blob.size <= 4 * 1024 * 1024
      ? crc32(new Uint8Array(await blob.arrayBuffer()))
      : await crc32Blob(blob));
    const { time, day } = dosDateTime(entry.mtime);
    if (offset + 30 + name.length + size > ZIP_LIMIT) throw new RangeError('ZIP would pass 4 GB');

    const local = new DataView(new ArrayBuffer(30));
    local.setUint32(0, 0x04034b50, true);
    local.setUint16(4, 20, true);         // version needed
    local.setUint16(6, 0x0800, true);     // UTF-8 names
    local.setUint16(8, 0, true);          // stored
    local.setUint16(10, time, true);
    local.setUint16(12, day, true);
    local.setUint32(14, crc, true);
    local.setUint32(18, size, true);
    local.setUint32(22, size, true);
    local.setUint16(26, name.length, true);
    local.setUint16(28, 0, true);
    parts.push(local.buffer, name, blob);

    const cd = new DataView(new ArrayBuffer(46));
    cd.setUint32(0, 0x02014b50, true);
    cd.setUint16(4, 0x0314, true);        // made by: unix, 2.0
    cd.setUint16(6, 20, true);
    cd.setUint16(8, 0x0800, true);
    cd.setUint16(10, 0, true);
    cd.setUint16(12, time, true);
    cd.setUint16(14, day, true);
    cd.setUint32(16, crc, true);
    cd.setUint32(20, size, true);
    cd.setUint32(24, size, true);
    cd.setUint16(28, name.length, true);
    cd.setUint16(30, 0, true);
    cd.setUint16(32, 0, true);
    cd.setUint16(34, 0, true);
    cd.setUint16(36, 0, true);
    cd.setUint32(38, (0o100644 << 16) >>> 0, true); // -rw-r--r--
    cd.setUint32(42, offset, true);
    central.push(cd.buffer, name);
    offset += 30 + name.length + size;
  }
  const cdSize = central.reduce((n, p) => n + p.byteLength, 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, entries.length, true);
  end.setUint16(10, entries.length, true);
  end.setUint32(12, cdSize, true);
  end.setUint32(16, offset, true);
  return new Blob([...parts, ...central, end.buffer], { type });
}

/** Read a ZIP Blob. Returns [{ name, size, crc32, blob() }]. */
export async function readZip(zip) {
  const tailLen = Math.min(zip.size, 22 + 0xffff);
  const tail = new DataView(await zip.slice(zip.size - tailLen).arrayBuffer());
  let eocd = -1;
  for (let i = tail.byteLength - 22; i >= 0; i--) {
    if (tail.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
  }
  if (eocd < 0) throw new Error('This file is not a ZIP archive.');
  const count = tail.getUint16(eocd + 10, true);
  const cdSize = tail.getUint32(eocd + 12, true);
  const cdOffset = tail.getUint32(eocd + 16, true);
  if (cdOffset === 0xffffffff || count === 0xffff) throw new Error('ZIP64 archives are not supported.');
  const cd = new DataView(await zip.slice(cdOffset, cdOffset + cdSize).arrayBuffer());
  const dec = new TextDecoder();
  const entries = [];
  let p = 0;
  for (let i = 0; i < count; i++) {
    if (cd.getUint32(p, true) !== 0x02014b50) throw new Error('Damaged ZIP central directory.');
    const method = cd.getUint16(p + 10, true);
    const crc = cd.getUint32(p + 16, true);
    const compSize = cd.getUint32(p + 20, true);
    const size = cd.getUint32(p + 24, true);
    const nameLen = cd.getUint16(p + 28, true);
    const extraLen = cd.getUint16(p + 30, true);
    const commentLen = cd.getUint16(p + 32, true);
    const localOffset = cd.getUint32(p + 42, true);
    const name = dec.decode(new Uint8Array(cd.buffer, cd.byteOffset + p + 46, nameLen));
    p += 46 + nameLen + extraLen + commentLen;
    if (name.endsWith('/')) continue; // folder entry
    entries.push({
      name, size, crc32: crc, method,
      async blob() {
        const head = new DataView(await zip.slice(localOffset, localOffset + 30).arrayBuffer());
        if (head.getUint32(0, true) !== 0x04034b50) throw new Error(`Damaged ZIP entry ${name}`);
        const start = localOffset + 30 + head.getUint16(26, true) + head.getUint16(28, true);
        const raw = zip.slice(start, start + compSize);
        if (method === 0) return raw;
        if (method === 8) {
          const stream = raw.stream().pipeThrough(new DecompressionStream('deflate-raw'));
          return new Response(stream).blob();
        }
        throw new Error(`Unsupported compression in ${name}`);
      },
    });
  }
  return entries;
}
