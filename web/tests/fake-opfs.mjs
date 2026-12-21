// In-memory stand-in for the OPFS directory API (enough for SongFiles).
class FakeFile {
  constructor(name) { this.kind = 'file'; this.name = name; this.data = new Uint8Array(0); }
  async getFile() { return new File([this.data], this.name); }
  async createWritable() {
    const self = this;
    const chunks = [];
    return {
      async write(d) { chunks.push(d instanceof Blob ? new Uint8Array(await d.arrayBuffer()) : new Uint8Array(d.buffer ? d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength) : d)); },
      async close() { self.data = new Uint8Array(await new Blob(chunks).arrayBuffer()); },
      async abort() {},
    };
  }
}
export class FakeDir {
  constructor(name = '') { this.kind = 'directory'; this.name = name; this.children = new Map(); }
  async getDirectoryHandle(name, { create = false } = {}) {
    let c = this.children.get(name);
    if (!c) {
      if (!create) throw Object.assign(new Error('not found'), { name: 'NotFoundError' });
      c = new FakeDir(name); this.children.set(name, c);
    }
    if (c.kind !== 'directory') throw Object.assign(new Error('type'), { name: 'TypeMismatchError' });
    return c;
  }
  async getFileHandle(name, { create = false } = {}) {
    let c = this.children.get(name);
    if (!c) {
      if (!create) throw Object.assign(new Error('not found'), { name: 'NotFoundError' });
      c = new FakeFile(name); this.children.set(name, c);
    }
    return c;
  }
  async removeEntry(name) {
    if (!this.children.delete(name)) throw Object.assign(new Error('not found'), { name: 'NotFoundError' });
  }
  async *entries() { for (const e of this.children) yield e; }
}
