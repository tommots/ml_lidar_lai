/**
 * Loading of one prepared item (FORMAT.md section 1-2, lai_viewer/fmt.py):
 * manifest.json, grids.bin (float32 arrays) and the point chunks.
 *
 * Point chunks hold planar sections at 4-byte aligned offsets listed in the
 * manifest: position uint16 [n, 3], then one uint8 [n, c] section per attribute.
 * The points are stored shuffled, so every prefix is a uniform subsample: the
 * stream loads whole chunks until the point budget is covered and resumes when
 * the budget is raised.
 */

/** Cache format version this viewer reads (FORMAT.md). */
export const FORMAT_VERSION = 1;

/** Where the data sets lie: '' (next to the page) or the catalog's data_base (setDataBase). */
let DATA_BASE = '';

/**
 * Load the data sets from another host: the catalog's data_base, an https URL ending with '/'
 * (catalog.js checks it; it is never taken from the link). '' or null: next to the page.
 * @param {string|null} base
 */
export function setDataBase(base) {
  DATA_BASE = base || '';
}

/**
 * Base URL of an item's files: relative to the page, or under the data base.
 * @param {string} id item id
 * @returns {string}
 */
export function itemBase(id) {
  return `${DATA_BASE}cache/items/${encodeURIComponent(id)}/`;
}

/**
 * Fetch JSON.
 * @param {string} url
 * @param {{signal?: AbortSignal}} [opts]
 * @returns {Promise<any>}
 */
export async function fetchJSON(url, opts = {}) {
  const res = await fetch(url, { signal: opts.signal, cache: 'no-cache' });
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return res.json();
}

/**
 * Fetch a binary file with progress reports.
 * @param {string} url
 * @param {{signal?: AbortSignal, expected?: number, onProgress?: (loaded: number, total: number) => void}} [opts]
 * @returns {Promise<ArrayBuffer>}
 */
export async function fetchArrayBuffer(url, opts = {}) {
  const res = await fetch(url, { signal: opts.signal });
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const header = Number(res.headers.get('content-length'));
  const encoded = !!res.headers.get('content-encoding');
  const total = !encoded && header > 0 ? header : (opts.expected || 0);
  if (!res.body || !res.body.getReader) {
    const buf = await res.arrayBuffer();
    if (opts.onProgress) opts.onProgress(buf.byteLength, buf.byteLength);
    return buf;
  }
  const reader = res.body.getReader();
  let loaded = 0;
  // Preallocate when the size is known (no copy); fall back to a part list otherwise.
  let target = !encoded && header > 0 ? new Uint8Array(header) : null;
  const parts = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (target && loaded + value.length <= target.length) target.set(value, loaded);
    else {
      if (target) { parts.push(target.subarray(0, loaded)); target = null; }
      parts.push(value);
    }
    loaded += value.length;
    if (opts.onProgress) opts.onProgress(loaded, Math.max(total, loaded));
  }
  if (target) return loaded === target.length ? target.buffer : target.slice(0, loaded).buffer;
  const out = new Uint8Array(loaded);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out.buffer;
}

/**
 * Parse grids.bin into named Float32Array views.
 * @param {ArrayBuffer} buffer contents of grids.bin
 * @param {{arrays: Object<string, {offset: number, shape: number[], dtype: string}>}} meta manifest.grids
 * @returns {Map<string, {data: Float32Array, shape: number[]}>}
 */
export function parseGrids(buffer, meta) {
  const out = new Map();
  for (const [name, a] of Object.entries(meta.arrays || {})) {
    if (a.dtype && a.dtype !== 'float32') throw new Error(`grid ${name}: unsupported dtype ${a.dtype}`);
    const count = (a.shape || []).reduce((p, n) => p * n, 1);
    if (a.offset % 4 !== 0 || a.offset + count * 4 > buffer.byteLength) throw new Error(`grid ${name}: bad offset/shape`);
    out.set(name, { data: new Float32Array(buffer, a.offset, count), shape: a.shape || [] });
  }
  return out;
}

/**
 * @typedef {Object} PointChunk
 * @property {number} index chunk index
 * @property {number} count number of points
 * @property {Uint16Array} position quantised xyz, interleaved
 * @property {Object<string, Uint8Array>} attrs attribute arrays (rgb: 3 bytes per point)
 * @property {number} bytes size of the chunk file
 */

/**
 * Parse one point chunk into typed-array views (no copies).
 * @param {ArrayBuffer} buffer chunk file contents
 * @param {{count: number, offsets: Object<string, number>}} chunk manifest chunk entry
 * @param {Array<{name: string, components: number}>} attributes manifest point attributes
 * @param {number} index chunk index
 * @returns {PointChunk}
 */
export function parseChunk(buffer, chunk, attributes, index) {
  const n = chunk.count;
  const posOff = chunk.offsets.position || 0;
  if (posOff % 2 !== 0 || posOff + n * 6 > buffer.byteLength) throw new Error(`chunk ${index}: bad position section`);
  const position = new Uint16Array(buffer, posOff, n * 3);
  const attrs = {};
  for (const a of attributes) {
    const off = chunk.offsets[a.name];
    const c = a.components || 1;
    if (off === undefined || off + n * c > buffer.byteLength) throw new Error(`chunk ${index}: bad section ${a.name}`);
    attrs[a.name] = new Uint8Array(buffer, off, n * c);
  }
  return { index, count: n, position, attrs, bytes: buffer.byteLength };
}

/**
 * Streams point chunks of one item up to a point budget.
 */
export class PointStream {
  /**
   * @param {string} base item base URL (itemBase(id))
   * @param {Object} points manifest.points
   * @param {{onChunk: (c: PointChunk) => void, onProgress: (p: {chunk: number, chunks: number, fraction: number, loadedPoints: number, target: number}) => void,
   *   onIdle: () => void, onError: (e: Error) => void}} handlers
   */
  constructor(base, points, handlers) {
    this.base = base;
    this.points = points;
    this.handlers = handlers;
    this.chunks = points.chunks || [];
    this.loaded = 0;            // chunks loaded
    this.loadedPoints = 0;
    this.budget = 0;
    this.running = false;
    this.ctrl = new AbortController();
    this.closed = false;
  }

  /** Points needed to cover the budget (whole chunks). */
  target() {
    return Math.min(this.budget, this.points.count || 0);
  }

  /**
   * Set the point budget; loads more chunks when needed.
   * @param {number} n points
   */
  setBudget(n) {
    this.budget = n;
    this.pump();
  }

  /** True when every chunk needed for the budget is loaded. */
  satisfied() {
    return this.loadedPoints >= this.target() || this.loaded >= this.chunks.length;
  }

  async pump() {
    if (this.running || this.closed) return;
    if (this.satisfied()) { this.handlers.onIdle(); return; }
    this.running = true;
    try {
      while (!this.closed && !this.satisfied()) {
        const i = this.loaded;
        const ch = this.chunks[i];
        const target = this.target();
        const buf = await fetchArrayBuffer(this.base + ch.file, {
          signal: this.ctrl.signal,
          expected: ch.bytes,
          onProgress: (l, t) => this.handlers.onProgress({
            chunk: i, chunks: this.chunksFor(target), fraction: t ? l / t : 0,
            loadedPoints: this.loadedPoints, target,
          }),
        });
        if (this.closed) return;
        const parsed = parseChunk(buf, ch, this.points.attributes || [], i);
        this.loaded += 1;
        this.loadedPoints += parsed.count;
        this.handlers.onChunk(parsed);
      }
      if (!this.closed) this.handlers.onIdle();
    } catch (e) {
      if (!this.closed && e.name !== 'AbortError') this.handlers.onError(e);
    } finally {
      this.running = false;
    }
  }

  /**
   * Number of chunks needed for a point count.
   * @param {number} n points
   * @returns {number}
   */
  chunksFor(n) {
    let acc = 0;
    for (let i = 0; i < this.chunks.length; i++) {
      acc += this.chunks[i].count;
      if (acc >= n) return i + 1;
    }
    return this.chunks.length;
  }

  /** Stop loading and abort the request in flight. */
  close() {
    this.closed = true;
    this.ctrl.abort();
  }
}
