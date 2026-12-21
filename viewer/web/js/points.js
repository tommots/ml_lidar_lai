/**
 * Point cloud layer: one THREE.Points per chunk, all sharing the material of the
 * current colour mode.
 *
 * - `position` is the raw uint16 xyz section (not normalised: 0..65535 in the shader),
 *   dequantised in the vertex shader: p = uMin + position * uScale.
 * - Every manifest attribute is its own uint8 vertex attribute (`rgb`: normalised vec3);
 *   all are uploaded once with the chunk.
 * - Colour mode = one small program per mode (it reads only its attribute) plus one row
 *   of a 256 x N palette texture (category colours, or a colour ramp stretched over the
 *   attribute's range); all programs share one uniforms object, so switching the colour
 *   mode swaps the material and never re-uploads point buffers.
 * - Transect clip (clip.js: footprint columns, rows and height bins above the ground of each
 *   point's footprint, read from a small per-cell ground texture), horizontal clip (cylinder /
 *   rectangle / footprint cells via a small mask texture) and the ground flag are applied in
 *   the vertex shader (culled points get size 0 outside the clip volume); round points are cut
 *   in the fragment shader.
 * - Size attenuation is capped (uMaxSize) so that zooming into millions of points does not
 *   turn every point into a large sprite (fill rate on integrated GPUs).
 */
import * as THREE from 'three';
import { categoryColors, hexToRgb, sample, pointRampRange } from './colormaps.js';
import { keepPoint } from './clip.js';

/** Uniform stand-in for an unbounded side of the transect clip. */
const FAR = 1e9;

/** Default colour attribute: leaf/wood for synthetic stands, true colour for ECOSENSE. */
export function defaultColorBy(attributes) {
  const names = attributes.map((a) => a.name);
  if (names.includes('material')) return 'material';
  if (names.includes('rgb')) return 'rgb';
  if (names.includes('height')) return 'height';
  return names[0] || 'single';
}

function glslName(name) {
  return `a_${String(name).replace(/[^A-Za-z0-9_]/g, '_')}`;
}

/** The point cloud of one item: chunk geometries, colour modes, clipping, budget and picking. */
export class PointCloud {
  /**
   * @param {Object} pointsMeta manifest.points
   * @param {{theme: 'dark'|'light', floatTextures?: boolean}} opts floatTextures: false on
   *   WebGL1 devices without float textures (the footprint grounds are then stored as 16-bit
   *   fixed point)
   */
  constructor(pointsMeta, opts) {
    this.meta = pointsMeta;
    this.attributes = pointsMeta.attributes || [];
    this.group = new THREE.Group();
    this.group.name = 'points';
    this.objects = [];          // THREE.Points per chunk
    this.chunks = [];           // parsed chunks (kept for picking and histograms)
    this.budget = Infinity;
    this.theme = opts.theme || 'dark';
    this.floatTextures = opts.floatTextures !== false;
    this.paletteAttrs = this.attributes.filter((a) => a.kind !== 'rgb');
    this.rows = Math.max(1, this.paletteAttrs.length);
    this.paletteData = new Uint8Array(256 * this.rows * 4);
    this.palette = new THREE.DataTexture(this.paletteData, 256, this.rows, THREE.RGBAFormat);
    this.palette.magFilter = THREE.NearestFilter;
    this.palette.minFilter = THREE.NearestFilter;
    this.palette.needsUpdate = true;
    /** histograms per palette attribute (256 bins), filled from the first chunk(s) */
    this.hist = new Map(this.paletteAttrs.map((a) => [a.name, new Float64Array(256)]));
    this.ranges = new Map();    // scalar attribute -> [loCode, hiCode]
    const pos = pointsMeta.position;
    this.min = new THREE.Vector3(...pos.min);
    this.scale = new THREE.Vector3(...pos.scale);
    const lo = new THREE.Vector3(...pos.min);
    const hi = new THREE.Vector3(...(pos.max || pos.min.map((m, i) => m + pos.scale[i] * 65535)));
    this.sphere = new THREE.Sphere(lo.clone().add(hi).multiplyScalar(0.5), lo.distanceTo(hi) / 2 + 0.01);
    this.hasGround = this.attributes.some((a) => a.name === 'ground');
    // footprint-cell mask for the horizontal clip 'cells' (set with setCellMask)
    this.cellMask = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1, THREE.RGBAFormat);
    this.cellMask.needsUpdate = true;
    this.cellMaskData = null;
    // ground of each footprint cell for the z clip of the transect (set with setCellGround)
    this.cellGround = groundTexture([0], 1, 1, this.floatTextures).texture;
    /** @type {import('./clip.js').Clip|null} the transect clip (setClip), also for picking */
    this.clip = null;
    this.uniforms = this.makeUniforms();
    /** @type {Map<string, THREE.ShaderMaterial>} one small program per colour mode */
    this.materials = new Map();
    this.colorBy = null;
    this.material = this.materialFor(defaultColorBy(this.attributes));
    this.buildPalette();
  }

  makeUniforms() {
    return {
      uMin: { value: this.min.clone() },
      uScale: { value: this.scale.clone() },
      uSize: { value: 2 },
      uMaxSize: { value: 32 },
      uAtten: { value: 1 },
      uRefDist: { value: 50 },
      uRow: { value: 0.5 },
      uPalette: { value: this.palette },
      uSingle: { value: new THREE.Vector3(0.62, 0.7, 0.76) },
      uNoColor: { value: new THREE.Vector3(0.55, 0.57, 0.6) },
      uClipXY: { value: new THREE.Vector4(-FAR, FAR, -FAR, FAR) },   // transect: x from, to, y from, to
      uClipZ: { value: new THREE.Vector3(-FAR, FAR, 0) },     // height above the ground from, to; on
      uCellGround: { value: this.cellGround },
      uGround0: { value: 0 },                                // ground outside the footprint grid
      uGroundEnc: { value: new THREE.Vector3(0, 0, 1) },     // fixed-point grounds: on, min, span
      uHClip: { value: 0 },
      uHParams: { value: new THREE.Vector4(0, 0, 0, 0) },
      uCellMask: { value: this.cellMask },
      uCellGrid: { value: new THREE.Vector4(0, 0, 1, 1) },   // x0, y0, cell, unused
      uCellN: { value: new THREE.Vector2(1, 1) },            // nx, ny
      uHideGround: { value: 0 },
      uGroundColor: { value: new THREE.Vector3(0.35, 0.38, 0.42) },
      uOpacity: { value: 1 },
      uRound: { value: 1 },
    };
  }

  /**
   * Material of a colour mode (created once; all modes share the uniforms, and every
   * geometry keeps all its attribute buffers, so switching never re-uploads points).
   * @param {string} name attribute name or 'single'
   * @returns {THREE.ShaderMaterial}
   */
  materialFor(name) {
    const attr = this.attributes.find((a) => a.name === name) || null;
    const key = attr ? attr.name : 'single';
    if (!this.materials.has(key)) {
      const m = this.makeMaterial(attr);
      if (this.material) {
        m.transparent = this.material.transparent;
        m.depthWrite = this.material.depthWrite;
      }
      this.materials.set(key, m);
    }
    return this.materials.get(key);
  }

  /**
   * Shader of one colour mode: it declares only the vertex attributes it reads
   * (position, the colour attribute, the ground flag), so the GPU fetches 7-9 bytes
   * per point instead of every attribute.
   * @param {Object|null} attr manifest attribute, or null for a single colour
   * @returns {THREE.ShaderMaterial}
   */
  makeMaterial(attr) {
    const ground = this.attributes.find((a) => a.name === 'ground' && a.kind !== 'rgb');
    const decl = [];
    let colour = 'vec3 col = uSingle;';
    if (attr && attr.kind === 'rgb') {
      decl.push(`attribute vec3 ${glslName(attr.name)};`);
      colour = `vec3 col = ${glslName(attr.name)};\n  if (col.r + col.g + col.b < 0.002) col = uNoColor;`;
    } else if (attr) {
      decl.push(`attribute float ${glslName(attr.name)};`);
      colour = `vec3 col = texture2D(uPalette, vec2((${glslName(attr.name)} + 0.5) / 256.0, uRow)).rgb;`;
    }
    if (ground && ground !== attr) decl.push(`attribute float ${glslName(ground.name)};`);
    const vertex = /* glsl */`
uniform vec3 uMin;
uniform vec3 uScale;
uniform float uSize;
uniform float uMaxSize;
uniform float uAtten;
uniform float uRefDist;
uniform float uRow;
uniform sampler2D uPalette;
uniform vec3 uSingle;
uniform vec3 uNoColor;
uniform vec4 uClipXY;
uniform vec3 uClipZ;
uniform highp sampler2D uCellGround;
uniform float uGround0;
uniform vec3 uGroundEnc;
uniform int uHClip;
uniform vec4 uHParams;
uniform sampler2D uCellMask;
uniform vec4 uCellGrid;
uniform vec2 uCellN;
uniform float uHideGround;
uniform vec3 uGroundColor;
${decl.join('\n')}
varying vec3 vColor;
void main() {
  vec3 p = uMin + position * uScale;
  // transect clip (clip.js keepPoint): footprint cell edges in x and y, height bins above the
  // ground of the point's footprint in z (the item's constant ground outside the grid)
  bool keep = p.x >= uClipXY.x && p.x < uClipXY.y && p.y >= uClipXY.z && p.y < uClipXY.w;
  if (keep && uClipZ.z > 0.5) {
    vec2 gc = floor((p.xy - uCellGrid.xy) / uCellGrid.z);
    bool onGrid = gc.x >= 0.0 && gc.y >= 0.0 && gc.x < uCellN.x && gc.y < uCellN.y;
    vec4 gt = texture2D(uCellGround, (gc + 0.5) / uCellN);
    // 16-bit fixed point in two bytes on devices without float textures (groundTexture)
    float g = uGroundEnc.x > 0.5
      ? uGroundEnc.y + (floor(gt.r * 255.0 + 0.5) * 256.0 + floor(gt.g * 255.0 + 0.5)) / 65535.0 * uGroundEnc.z
      : gt.r;
    float h = p.z - (onGrid ? g : uGround0);
    keep = h >= uClipZ.x && h < uClipZ.y;
  }
  if (uHClip == 1) {
    vec2 d = p.xy - uHParams.xy;
    keep = keep && dot(d, d) <= uHParams.z * uHParams.z;
  } else if (uHClip == 2) {
    keep = keep && p.x >= uHParams.x && p.x <= uHParams.z && p.y >= uHParams.y && p.y <= uHParams.w;
  } else if (uHClip == 3) {
    vec2 c = floor((p.xy - uCellGrid.xy) / uCellGrid.z);
    bool inside = c.x >= 0.0 && c.y >= 0.0 && c.x < uCellN.x && c.y < uCellN.y;
    keep = keep && inside && texture2D(uCellMask, (c + 0.5) / uCellN).r > 0.5;
  }
  ${colour}
  float sizeScale = 1.0;
  ${ground ? `if (${glslName(ground.name)} > 0.5) { if (uHideGround > 0.5) keep = false; col = mix(col, uGroundColor, 0.78); sizeScale = 0.5; }` : ''}
  vColor = col;
  if (!keep) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    return;
  }
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * mv;
  float s = uSize * sizeScale;
  if (uAtten > 0.5) s *= uRefDist / max(-mv.z, 0.001);
  gl_PointSize = clamp(s, 1.0, uMaxSize);
}`;
    const fragment = /* glsl */`
uniform float uOpacity;
uniform float uRound;
varying vec3 vColor;
void main() {
  if (uRound > 0.5) {
    vec2 c = gl_PointCoord - vec2(0.5);
    if (dot(c, c) > 0.25) discard;
  }
  gl_FragColor = vec4(vColor, uOpacity);
}`;
    return new THREE.ShaderMaterial({
      vertexShader: vertex,
      fragmentShader: fragment,
      uniforms: this.uniforms,
      transparent: false,
      depthWrite: true,
    });
  }

  /**
   * Add one loaded chunk.
   * @param {import('./loader.js').PointChunk} chunk
   */
  addChunk(chunk) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(chunk.position, 3, false));
    for (const a of this.attributes) {
      const arr = chunk.attrs[a.name];
      if (!arr) continue;
      g.setAttribute(glslName(a.name), new THREE.BufferAttribute(arr, a.kind === 'rgb' ? 3 : 1, a.kind === 'rgb'));
    }
    g.boundingSphere = this.sphere.clone();   // never computed from the uint16 data
    g.boundingBox = new THREE.Box3().setFromCenterAndSize(this.sphere.center, new THREE.Vector3(1, 1, 1).multiplyScalar(this.sphere.radius * 2));
    const obj = new THREE.Points(g, this.material);
    obj.matrixAutoUpdate = false;
    obj.name = `points-${chunk.index}`;
    this.objects.push(obj);
    this.chunks.push(chunk);
    this.group.add(obj);
    if (this.chunks.length === 1) this.fillHistograms(chunk);
    this.applyBudget();
  }

  fillHistograms(chunk) {
    for (const a of this.paletteAttrs) {
      const h = this.hist.get(a.name);
      const arr = chunk.attrs[a.name];
      if (!arr) continue;
      for (let i = 0; i < arr.length; i++) h[arr[i]] += 1;
    }
    // automatic ranges of scalar attributes (heights start at 0 = ground)
    for (const a of this.paletteAttrs) {
      if (a.kind !== 'scalar') continue;
      const h = this.hist.get(a.name);
      const lo = a.name === 'height' ? valueToCode(a, 0) : quantile(h, 0.005);
      const hi = Math.max(lo + 1, quantile(h, 0.995));
      this.ranges.set(a.name, [lo, hi]);
    }
    this.buildPalette();
  }

  /** Rebuild the palette rows (category colours, ramps for scalars). */
  buildPalette() {
    const d = this.paletteData;
    const [from, to] = pointRampRange(this.theme);
    const tmp = [0, 0, 0];
    this.paletteAttrs.forEach((a, row) => {
      const base = row * 256 * 4;
      if (a.kind === 'scalar') {
        const [lo, hi] = this.ranges.get(a.name) || [0, 255];
        for (let c = 0; c < 256; c++) {
          const t = Math.min(1, Math.max(0, (c - lo) / Math.max(1, hi - lo)));
          sample('batlow', from + (to - from) * t, tmp);
          d.set([tmp[0] * 255, tmp[1] * 255, tmp[2] * 255, 255], base + c * 4);
        }
      } else {
        const colors = categoryColors(a);
        for (let c = 0; c < 256; c++) {
          const rgb = colors.has(c) ? cssToRgb(colors.get(c)) : [0.5, 0.5, 0.5];
          d.set([rgb[0] * 255, rgb[1] * 255, rgb[2] * 255, 255], base + c * 4);
        }
      }
    });
    this.palette.needsUpdate = true;
  }

  /**
   * Colour the points by an attribute or a single colour.
   * @param {string} name attribute name or 'single'
   * @param {string} [single] CSS colour for 'single'
   */
  setColorBy(name, single) {
    const u = this.uniforms;
    const idx = this.paletteAttrs.findIndex((a) => a.name === name);
    if (idx >= 0) u.uRow.value = (idx + 0.5) / this.rows;
    if (single) u.uSingle.value.fromArray(hexToRgb(single));
    const attr = this.attributes.find((a) => a.name === name);
    this.colorBy = attr ? name : 'single';
    this.material = this.materialFor(this.colorBy);
    for (const o of this.objects) o.material = this.material;
  }

  /**
   * Point size in CSS pixels at the reference distance.
   * @param {number} px
   * @param {boolean} attenuate scale with distance
   * @param {number} pixelRatio renderer pixel ratio
   * @param {number} refDistance distance at which `px` applies
   */
  setSize(px, attenuate, pixelRatio, refDistance) {
    const u = this.uniforms;
    u.uSize.value = px * pixelRatio;
    // grown points stop at 16 CSS px (or twice the chosen size): heavy overdraw beyond that
    u.uMaxSize.value = Math.max(16, 2 * px) * pixelRatio;
    u.uAtten.value = attenuate ? 1 : 0;
    u.uRefDist.value = refDistance;
    // round points cost a discard per fragment; tiny points are drawn as squares
    u.uRound.value = px * pixelRatio >= 2.5 || attenuate ? 1 : 0;
  }

  /**
   * Opacity (below 1 the points are blended and stop writing depth).
   * @param {number} a 0..1
   */
  setOpacity(a) {
    this.uniforms.uOpacity.value = a;
    const transparent = a < 0.999;
    for (const m of this.materials.values()) {
      if (m.transparent !== transparent) {
        m.transparent = transparent;
        m.depthWrite = !transparent;
        m.needsUpdate = true;
      }
    }
  }

  /**
   * Transect clip: uniforms only, no point buffer changes (heights above the cell grounds of
   * setCellGround).
   * @param {import('./clip.js').Clip} clip
   */
  setClip(clip) {
    this.clip = clip;
    const lim = (v) => Math.max(-FAR, Math.min(FAR, v));
    this.uniforms.uClipXY.value.set(lim(clip.xa), lim(clip.xb), lim(clip.ya), lim(clip.yb));
    this.uniforms.uClipZ.value.set(lim(clip.za), lim(clip.zb), clip.z ? 1 : 0);
  }

  /**
   * Ground of every footprint cell, for the z clip of the transect (once per item; the grid is
   * that of setCellMask).
   * @param {{x0: number, y0: number, nx: number, ny: number, cell: number}} grid
   * @param {(ix: number, iy: number) => number} groundAt
   * @param {number} ground0 ground outside the grid
   */
  setCellGround(grid, groundAt, ground0) {
    const { nx, ny } = grid;
    const values = [];
    for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) values.push(groundAt(ix, iy));
    this.cellGround.dispose();
    const { texture, enc } = groundTexture(values, nx, ny, this.floatTextures);
    this.cellGround = texture;
    const u = this.uniforms;
    u.uCellGround.value = this.cellGround;
    u.uGroundEnc.value.set(...enc);
    u.uGround0.value = ground0;
    u.uCellGrid.value.set(grid.x0, grid.y0, grid.cell, 0);
    u.uCellN.value.set(nx, ny);
  }

  /**
   * Horizontal clip.
   * @param {'none'|'circle'|'rect'|'cells'} mode cells: the footprint cells of setCellMask
   * @param {number[]} params circle: [cx, cy, r]; rect: [x0, y0, x1, y1]
   */
  setHClip(mode, params = []) {
    const u = this.uniforms;
    u.uHClip.value = { circle: 1, rect: 2, cells: 3 }[mode] || 0;
    if (mode === 'cells' && !this.cellMaskData) u.uHClip.value = 0;
    u.uHParams.value.set(params[0] || 0, params[1] || 0, params[2] || 0, params[3] || 0);
  }

  /**
   * Footprint cells kept by the horizontal clip 'cells' (e.g. the 109 footprints of an
   * ECOSENSE cylinder value).
   * @param {{x0: number, y0: number, nx: number, ny: number, cell: number}} grid
   * @param {Uint8Array} mask nx * ny, 1 = keep
   */
  setCellMask(grid, mask) {
    const { nx, ny } = grid;
    const data = new Uint8Array(nx * ny * 4);
    for (let i = 0; i < nx * ny; i++) data.fill(mask[i] ? 255 : 0, i * 4, i * 4 + 4);
    this.cellMask.dispose();
    this.cellMask = new THREE.DataTexture(data, nx, ny, THREE.RGBAFormat);
    this.cellMask.magFilter = THREE.NearestFilter;
    this.cellMask.minFilter = THREE.NearestFilter;
    this.cellMask.needsUpdate = true;
    this.cellMaskData = { grid: { ...grid }, mask };
    const u = this.uniforms;
    u.uCellMask.value = this.cellMask;
    u.uCellGrid.value.set(grid.x0, grid.y0, grid.cell, 0);
    u.uCellN.value.set(nx, ny);
  }

  /** @param {boolean} hide hide ground-flagged points instead of dimming them */
  setHideGround(hide) {
    this.uniforms.uHideGround.value = hide ? 1 : 0;
  }

  /**
   * Theme-dependent colours (ramp part, dimmed ground, "no colour" grey).
   * @param {'dark'|'light'} theme
   */
  setTheme(theme) {
    this.theme = theme;
    const u = this.uniforms;
    u.uGroundColor.value.fromArray(theme === 'light' ? [0.66, 0.69, 0.72] : [0.3, 0.33, 0.37]);
    u.uNoColor.value.fromArray(theme === 'light' ? [0.55, 0.57, 0.6] : [0.6, 0.62, 0.65]);
    this.buildPalette();
  }

  /**
   * Point budget: draw the first `n` points (chunks are in random order).
   * @param {number} n
   */
  setBudget(n) {
    this.budget = n;
    this.applyBudget();
  }

  applyBudget() {
    let left = this.budget;
    for (let i = 0; i < this.objects.length; i++) {
      const obj = this.objects[i];
      const count = this.chunks[i].count;
      const use = Math.max(0, Math.min(count, left));
      obj.visible = use > 0;
      obj.geometry.setDrawRange(0, use);
      left -= use;
    }
  }

  /** Number of points currently drawn. */
  drawnCount() {
    let n = 0;
    for (let i = 0; i < this.objects.length; i++) if (this.objects[i].visible) n += this.objects[i].geometry.drawRange.count;
    return n;
  }

  /**
   * Legend description of the current colour mode.
   * @returns {Object|null} {type: 'cat'|'seq'|'rgb'|'single', ...}
   */
  legend() {
    const name = this.colorBy;
    const a = this.attributes.find((x) => x.name === name);
    if (!a) return { type: 'single', title: 'Points', label: 'single color' };
    if (a.kind === 'rgb') return { type: 'rgb', title: a.label || a.name };
    const h = this.hist.get(a.name);
    const total = h ? h.reduce((s, v) => s + v, 0) : 0;
    if (a.kind === 'scalar') {
      const [lo, hi] = this.ranges.get(a.name) || [0, 255];
      const [from, to] = pointRampRange(this.theme);
      return {
        type: 'seq', map: 'batlow', from, to, title: a.label || a.name, unit: a.unit || '',
        min: codeToValue(a, lo), max: codeToValue(a, hi),
      };
    }
    const colors = categoryColors(a);
    const cats = Object.entries(a.categories || {}).map(([code, label]) => ({
      code: Number(code), label, color: colors.get(Number(code)),
      share: total ? (h[Number(code)] || 0) / total : null,
    })).filter((c) => c.share === null || c.share > 0);
    return { type: 'cat', title: a.label || a.name, categories: cats, dimGround: this.hasGround && a.name !== 'ground' };
  }

  /**
   * Nearest drawn point to a screen position (CPU projection of up to 1.5 M points).
   * @param {THREE.Camera} camera camera with the viewport's aspect
   * @param {{x: number, y: number, w: number, h: number}} vp viewport (CSS px)
   * @param {number} sx screen x in the canvas (CSS px)
   * @param {number} sy screen y in the canvas (CSS px)
   * @param {number} [radius=8] pick radius in CSS px
   * @returns {THREE.Vector3|null}
   */
  pick(camera, vp, sx, sy, radius = 8) {
    const m = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements;
    const u = this.uniforms;
    const clip = this.clip && this.clip.any ? this.clip : null;
    const hc = u.uHClip.value;
    const hp = u.uHParams.value;
    const groundAttr = this.hasGround && u.uHideGround.value > 0.5 ? 'ground' : null;
    const cm = hc === 3 && this.cellMaskData ? this.cellMaskData : null;
    const inCells = (x, y) => {
      const ix = Math.floor((x - cm.grid.x0) / cm.grid.cell);
      const iy = Math.floor((y - cm.grid.y0) / cm.grid.cell);
      return ix >= 0 && iy >= 0 && ix < cm.grid.nx && iy < cm.grid.ny && cm.mask[iy * cm.grid.nx + ix] === 1;
    };
    const [mnx, mny, mnz] = [this.min.x, this.min.y, this.min.z];
    const [scx, scy, scz] = [this.scale.x, this.scale.y, this.scale.z];
    let best = null;
    let bestW = Infinity;
    let budget = 1_500_000;
    for (let ci = 0; ci < this.objects.length && budget > 0; ci++) {
      const obj = this.objects[ci];
      if (!obj.visible) continue;
      const n = Math.min(obj.geometry.drawRange.count, budget);
      budget -= n;
      const pos = this.chunks[ci].position;
      const gr = groundAttr ? this.chunks[ci].attrs.ground : null;
      for (let i = 0; i < n; i++) {
        const x = mnx + pos[i * 3] * scx;
        const y = mny + pos[i * 3 + 1] * scy;
        const z = mnz + pos[i * 3 + 2] * scz;
        const w = m[3] * x + m[7] * y + m[11] * z + m[15];
        if (w <= 0) continue;
        const px = vp.x + ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w + 1) * 0.5 * vp.w;
        if (Math.abs(px - sx) > radius) continue;
        const py = vp.y + (1 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w) * 0.5 * vp.h;
        if (Math.abs(py - sy) > radius) continue;
        if (w >= bestW) continue;
        if (clip && !keepPoint(clip, x, y, z)) continue;
        if (hc === 1 && (x - hp.x) ** 2 + (y - hp.y) ** 2 > hp.z * hp.z) continue;
        if (hc === 2 && (x < hp.x || x > hp.z || y < hp.y || y > hp.w)) continue;
        if (cm && !inCells(x, y)) continue;
        if (gr && gr[i] > 0) continue;
        bestW = w;
        best = [x, y, z];
      }
    }
    return best ? new THREE.Vector3(...best) : null;
  }

  /** Free GPU memory (geometries, material, palette and cell textures). */
  dispose() {
    for (const o of this.objects) o.geometry.dispose();
    for (const m of this.materials.values()) m.dispose();
    this.materials.clear();
    this.palette.dispose();
    this.cellMask.dispose();
    this.cellGround.dispose();
    this.group.clear();
    this.objects = [];
    this.chunks = [];
  }
}

/**
 * Texture of per-cell values (nearest texel, no filtering): floats in the red channel, or, without
 * float textures (WebGL1 lacking OES_texture_float), 16-bit fixed point between the values' min
 * and max in the red (high byte) and green (low byte) channels, decoded with `enc` (uGroundEnc:
 * on, min, span); 0.12 mm steps over a relief of 8 m.
 * @param {number[]} values w × h values, row by row
 * @param {number} w
 * @param {number} h
 * @param {boolean} asFloat
 * @returns {{texture: THREE.DataTexture, enc: [number, number, number]}}
 */
function groundTexture(values, w, h, asFloat) {
  let t;
  let enc = [0, 0, 1];
  if (asFloat) {
    const data = new Float32Array(w * h * 4);
    values.forEach((v, i) => { data[i * 4] = v; });
    t = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.FloatType);
  } else {
    const lo = Math.min(...values);
    const span = Math.max(...values) - lo || 1;
    const data = new Uint8Array(w * h * 4);
    values.forEach((v, i) => {
      const q = Math.round(((v - lo) / span) * 65535);
      data[i * 4] = q >> 8;
      data[i * 4 + 1] = q & 255;
    });
    t = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.UnsignedByteType);
    enc = [1, lo, span];
  }
  t.magFilter = THREE.NearestFilter;
  t.minFilter = THREE.NearestFilter;
  t.needsUpdate = true;
  return { texture: t, enc };
}

function quantile(hist, q) {
  let total = 0;
  for (let i = 0; i < 256; i++) total += hist[i];
  if (!total) return q < 0.5 ? 0 : 255;
  let acc = 0;
  for (let i = 0; i < 256; i++) {
    acc += hist[i];
    if (acc >= q * total) return i;
  }
  return 255;
}

function valueToCode(a, v) {
  const [lo, hi] = a.value_range || [0, 255];
  return Math.max(0, Math.min(255, Math.round(((v - lo) / (hi - lo || 1)) * 255)));
}

function codeToValue(a, c) {
  const [lo, hi] = a.value_range || [0, 255];
  return lo + (c / 255) * (hi - lo);
}

function cssToRgb(css) {
  if (css.startsWith('#')) return hexToRgb(css);
  const ctx = cssToRgb.ctx || (cssToRgb.ctx = document.createElement('canvas').getContext('2d'));
  ctx.fillStyle = '#000';
  ctx.fillStyle = css;
  return hexToRgb(ctx.fillStyle);
}
