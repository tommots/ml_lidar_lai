/**
 * Transect clip: the footprint columns (x), rows (y) and height bins (z) a view keeps, in
 * steps of one voxel. State (state.js): xRange, yRange, zRange = null (the axis is not
 * clipped) or [lo, hi], inclusive integer indices: x / y the column / row of the item's
 * footprint grid, z the height bin (0 .. binTop). A range over the whole axis is stored as null.
 *
 * One predicate serves every part of the view (the vertex shader of points.js mirrors it):
 * - x: x0 + lo·cell <= x < x0 + (hi + 1)·cell (footprint cell edges); y likewise;
 * - z in bin space, above the ground g of the footprint that holds the point or voxel:
 *   lo·dz <= z − g < (hi + 1)·dz. With a ground per footprint (ECOSENSE) a one-bin slice
 *   therefore follows the terrain; outside the footprint grid (the edge pads of synthetic
 *   stands) g is the item's constant ground.
 * - A knob at its outer limit leaves its side open: what lies beyond the grid there (the edge
 *   pads of synthetic stands, returns below the footprint ground) stays visible, as it does
 *   with both knobs at the limits.
 * Voxels, raster cells and terrain cells are tested at their centre, which is exact for the
 * footprint grid and clips a finer grid aligned with it (the synthetic 1 m truth, the ECOSENSE
 * terrain) at the same cell and bin edges.
 *
 * Pure functions of the loaded item and the state (no three.js, no DOM): used by the voxel,
 * raster and terrain builds, the point and voxel picking, the readouts of the transect panel and the
 * camera fit of the views panel.
 */

/** State key of each axis. */
export const RANGE_KEYS = Object.freeze({ x: 'xRange', y: 'yRange', z: 'zRange' });

/** The axes in slider order. */
export const AXES = Object.freeze(['x', 'y', 'z']);

const UNITS = { x: ['column', 'columns'], y: ['row', 'rows'], z: ['height bin', 'height bins'] };

/**
 * @typedef {Object} Clip
 * @property {[number, number]|null} x kept footprint columns, null = all
 * @property {[number, number]|null} y kept footprint rows
 * @property {[number, number]|null} z kept height bins
 * @property {boolean} any some axis is clipped
 * @property {number} xa first kept x [m] (-Infinity when x is not clipped)
 * @property {number} xb end of the kept x (exclusive; Infinity)
 * @property {number} ya
 * @property {number} yb
 * @property {number} za first kept height above the ground [m] (-Infinity)
 * @property {number} zb end of the kept heights (exclusive; Infinity)
 * @property {{x0: number, y0: number, nx: number, ny: number, cell: number, nz: number, dz: number}} grid
 *   the item's footprint grid
 * @property {(ix: number, iy: number) => number} groundAt ground of a footprint
 * @property {number} ground0 ground outside the footprint grid
 */

/**
 * Highest height bin of the z slider: always the top of the profile grid (bin nz − 1, 0–50 m on
 * every item), so that every voxel can be sliced. The models put small LAI into the empty bins
 * above the canopy, up to 50 m; the slider keeps those reachable rather than ending at the canopy
 * top.
 * @param {import('./itemdata.js').ItemData} data
 * @returns {number}
 */
export function binTop(data) {
  return Math.max(0, data.grid.nz - 1);
}

/**
 * Number of steps of an axis: footprint columns, rows, or height bins up to binTop.
 * @param {import('./itemdata.js').ItemData} data
 * @param {'x'|'y'|'z'} axis
 * @returns {number}
 */
export function axisSize(data, axis) {
  if (axis === 'x') return data.grid.nx;
  if (axis === 'y') return data.grid.ny;
  return binTop(data) + 1;
}

/**
 * A range checked against an axis of n steps.
 * @param {*} v [lo, hi], null or anything else
 * @param {number} n steps of the axis
 * @returns {[number, number]|null|undefined} the range; null for no range or the whole axis;
 *   undefined when invalid (not two integers with 0 <= lo <= hi <= n − 1)
 */
export function normRange(v, n) {
  if (v === null || v === undefined) return null;
  if (!Array.isArray(v) || v.length !== 2 || !v.every(Number.isInteger)) return undefined;
  const [lo, hi] = v;
  if (lo < 0 || lo > hi || hi > n - 1) return undefined;
  return lo === 0 && hi === n - 1 ? null : [lo, hi];
}

/**
 * The smallest bin range covering a height clip in metres (old links: clip=zmin,zmax, heights
 * taken above a ground at 0), kept inside the axis.
 * @param {[number, number]} metres [zmin, zmax]
 * @param {number} dz bin height
 * @param {number} n bins of the axis
 * @returns {[number, number]|null|undefined} as normRange
 */
export function binsCovering(metres, dz, n) {
  const [zmin, zmax] = Array.isArray(metres) ? metres : [];
  if (!(Number.isFinite(zmin) && Number.isFinite(zmax) && zmin <= zmax && dz > 0 && n > 0)) return undefined;
  const first = Math.floor(zmin / dz);
  const lo = Math.max(0, Math.min(n - 1, first));
  const hi = Math.max(lo, Math.min(n - 1, Math.max(first, Math.ceil(zmax / dz) - 1)));
  return normRange([lo, hi], n);
}

/**
 * A range of a link or of the state validated for an item; z also takes an old link's height
 * clip ({metres: [zmin, zmax]}, see parseHash), converted to the bins covering it.
 * @param {import('./itemdata.js').ItemData} data
 * @param {'x'|'y'|'z'} axis
 * @param {*} v
 * @returns {[number, number]|null|undefined} as normRange
 */
export function validRange(data, axis, v) {
  const n = axisSize(data, axis);
  if (axis === 'z' && v && typeof v === 'object' && !Array.isArray(v)) return binsCovering(v.metres, data.grid.dz, n);
  return normRange(v, n);
}

/**
 * A range carried to an axis of another length (the height bins of the next date): both ends
 * kept inside the axis.
 * @param {[number, number]|null} r
 * @param {number} n steps of the new axis
 * @returns {[number, number]|null}
 */
export function clampRange(r, n) {
  if (!Array.isArray(r) || !r.every(Number.isInteger)) return null;
  const lo = Math.max(0, Math.min(n - 1, r[0]));
  const hi = Math.max(lo, Math.min(n - 1, r[1]));
  return normRange([lo, hi], n) || null;
}

/**
 * The clip of a view on an item (ranges that do not fit the item clip nothing).
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state (xRange, yRange, zRange)
 * @returns {Clip}
 */
export function makeClip(data, st) {
  const r = {};
  const ends = {};
  for (const axis of AXES) {
    const v = st[RANGE_KEYS[axis]];
    const n = axisSize(data, axis);
    r[axis] = v ? normRange(v, n) || null : null;
    // a knob at its outer limit leaves its side open (the module comment)
    ends[axis] = r[axis]
      ? [r[axis][0] > 0 ? edgeOf(data, axis, r[axis][0]) : -Infinity,
        r[axis][1] < n - 1 ? edgeOf(data, axis, r[axis][1] + 1) : Infinity]
      : [-Infinity, Infinity];
  }
  return {
    x: r.x, y: r.y, z: r.z, any: !!(r.x || r.y || r.z),
    xa: ends.x[0], xb: ends.x[1], ya: ends.y[0], yb: ends.y[1], za: ends.z[0], zb: ends.z[1],
    grid: data.grid, groundAt: data.groundAt, ground0: data.ground0,
  };
}

/**
 * Is a position kept by the x / y clip (cell edges)?
 * @param {Clip} clip
 * @param {number} x
 * @param {number} y
 * @returns {boolean}
 */
export function keepXY(clip, x, y) {
  return x >= clip.xa && x < clip.xb && y >= clip.ya && y < clip.yb;
}

/**
 * Ground of the footprint that holds a position (outside the grid: the item's constant ground).
 * @param {Clip} clip
 * @param {number} x
 * @param {number} y
 * @returns {number}
 */
export function groundUnder(clip, x, y) {
  const g = clip.grid;
  const ix = Math.floor((x - g.x0) / g.cell);
  const iy = Math.floor((y - g.y0) / g.cell);
  return ix >= 0 && iy >= 0 && ix < g.nx && iy < g.ny ? clip.groundAt(ix, iy) : clip.ground0;
}

/**
 * Is a height kept by the z clip?
 * @param {Clip} clip
 * @param {number} z height in the item frame
 * @param {number} g ground of the footprint below it
 * @returns {boolean}
 */
export function keepZ(clip, z, g) {
  const r = z - g;
  return r >= clip.za && r < clip.zb;
}

/**
 * Is a point kept? (The vertex shader of points.js computes the same.)
 * @param {Clip} clip
 * @param {number} x
 * @param {number} y
 * @param {number} z
 * @returns {boolean}
 */
export function keepPoint(clip, x, y, z) {
  return keepXY(clip, x, y) && (!clip.z || keepZ(clip, z, groundUnder(clip, x, y)));
}

/**
 * Cell test of a grid under the x / y clip (raster cells, voxel columns): the cell's centre
 * is kept.
 * @param {Clip} clip
 * @param {{x0: number, y0: number, cell: number}} grid
 * @returns {(ix: number, iy: number) => boolean}
 */
export function cellTest(clip, grid) {
  return (ix, iy) => keepXY(clip, grid.x0 + (ix + 0.5) * grid.cell, grid.y0 + (iy + 0.5) * grid.cell);
}

/**
 * Bin test of a source under the z clip: voxel (ix, iy, k) is kept when its centre height above
 * the ground of the footprint below it lies in the kept bins (footprint grid: lo <= k <= hi).
 * @param {Clip} clip
 * @param {import('./itemdata.js').Source} src
 * @returns {(ix: number, iy: number, k: number) => boolean}
 */
export function binTest(clip, src) {
  if (!clip.z) return () => true;
  const { x0, y0, cell, dz } = src.grid;
  return (ix, iy, k) => keepZ(clip, src.groundAt(ix, iy) + (k + 0.5) * dz,
    groundUnder(clip, x0 + (ix + 0.5) * cell, y0 + (iy + 0.5) * cell));
}

/**
 * Voxel tests of a source (the voxel build, the ray picking): `cell` keeps a column, `bin` a
 * height bin of it.
 * @param {Clip|null} clip
 * @param {import('./itemdata.js').Source} src
 * @returns {{cell: (ix: number, iy: number) => boolean, bin: (ix: number, iy: number, k: number) => boolean}|null}
 *   null when the clip keeps every voxel
 */
export function voxelTests(clip, src) {
  if (!clip || !clip.any || !src) return null;
  return { cell: cellTest(clip, src.grid), bin: binTest(clip, src) };
}

// ---------------------------------------------------------------------------
// Names, readouts and the clipped region
// ---------------------------------------------------------------------------

/**
 * Axis names: East / North / Height in a geographic frame (ECOSENSE, as the gizmo's E / N),
 * else x / y / z.
 * @param {import('./itemdata.js').ItemData} data
 * @returns {{x: string, y: string, z: string}}
 */
export function axisNames(data) {
  return data.m.frame && data.m.frame.crs ? { x: 'East', y: 'North', z: 'Height' } : { x: 'x', y: 'y', z: 'z' };
}

/**
 * Short axis letters of the transect panel: E / N / H in a geographic frame, else x / y / z.
 * @param {import('./itemdata.js').ItemData} data
 * @returns {{x: string, y: string, z: string}}
 */
export function axisLetters(data) {
  return data.m.frame && data.m.frame.crs ? { x: 'E', y: 'N', z: 'H' } : { x: 'x', y: 'y', z: 'z' };
}

/**
 * Are heights measured above a ground per footprint (ECOSENSE) rather than one flat ground?
 * @param {import('./itemdata.js').ItemData} data
 * @returns {boolean}
 */
export function groundPerFootprint(data) {
  return !!(data.m.grid && data.m.grid.ground && data.m.grid.ground.mode === 'per_cell');
}

/**
 * What an axis keeps, for tooltips and assistive technology: 'East: steps of one 2 m prediction
 * column', 'Height above each column’s ground: 2 m height bins, one bin follows the terrain'.
 * @param {import('./itemdata.js').ItemData} data
 * @param {'x'|'y'|'z'} axis
 * @returns {string}
 */
export function axisTitle(data, axis) {
  const names = axisNames(data);
  const { cell, dz } = data.grid;
  if (axis !== 'z') return `${names[axis]}: steps of one ${cell} m prediction column`;
  const per = groundPerFootprint(data);
  const name = names.z === 'Height' ? 'Height' : `${names.z}, height`;
  return `${name} above ${per ? 'each column’s' : 'the'} ground: ${dz} m height bins${per ? ', one bin follows the terrain' : ''}`;
}

/**
 * Edge of a slider position: x / y in the item frame, z above the ground [m].
 * @param {import('./itemdata.js').ItemData} data
 * @param {'x'|'y'|'z'} axis
 * @param {number} e edge index (0 .. steps)
 * @returns {number}
 */
export function edgeOf(data, axis, e) {
  const { x0, y0, cell, dz } = data.grid;
  if (axis === 'z') return e * dz;
  return (axis === 'x' ? x0 : y0) + e * cell;
}

/** A length in metres with a true minus sign: fixed decimals, or compact (−3, 2.5). */
function metres(v, compact = false) {
  const r = Math.round(v * 10) / 10;
  const s = compact && Number.isInteger(r) ? String(Math.abs(r)) : Math.abs(r).toFixed(1);
  return r < 0 ? `−${s}` : s;
}

/** A height [m] as an integer when it is one (2 m bins), else one decimal. */
function height(v) {
  return Number.isInteger(v) ? String(v) : metres(v);
}

/**
 * Text of a knob position for assistive technology (aria-valuetext).
 * @param {import('./itemdata.js').ItemData} data
 * @param {'x'|'y'|'z'} axis
 * @param {number} e edge index
 * @returns {string}
 */
export function edgeText(data, axis, e) {
  const v = edgeOf(data, axis, e);
  if (axis === 'z') return `${height(v)} m above the ${groundPerFootprint(data) ? 'column’s ' : ''}ground`;
  return `${metres(v)} m`;
}

/**
 * Slider readout: '−3.0 … −1.0 m · 1 of 11 columns', '10–14 m · 2 of 16 bins'.
 * @param {import('./itemdata.js').ItemData} data
 * @param {'x'|'y'|'z'} axis
 * @param {[number, number]|null} r range (null = the whole axis)
 * @returns {string}
 */
export function rangeText(data, axis, r) {
  const n = axisSize(data, axis);
  const [lo, hi] = r || [0, n - 1];
  const a = edgeOf(data, axis, lo);
  const b = edgeOf(data, axis, hi + 1);
  const [one, many] = UNITS[axis];
  const k = hi - lo + 1;
  // no line break inside the range or the count (narrow panels wrap at the words between them)
  const nb = (s) => s.replace(/ /g, ' ');
  const count = nb(r ? `${k} of ${n} ${n === 1 ? one : many}` : `all ${n} ${n === 1 ? one : many}`);
  if (axis === 'z') return `${nb(`${height(a)}–${height(b)} m`)}${groundPerFootprint(data) ? ' above each column’s ground' : ''} · ${count}`;
  return `${nb(`${metres(a)} … ${metres(b)} m`)} · ${count}`;
}

/**
 * Compact readout of the clipped axes (the transect panel): 'E −3…−1 m · H 10–14 m' ('' without
 * a clip). Heights are above the ground of each footprint, as rangeText says in full.
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @returns {string}
 */
export function clipSummary(data, st) {
  const clip = makeClip(data, st);
  const letters = axisLetters(data);
  const parts = [];
  for (const axis of AXES) {
    const r = clip[axis];
    if (!r) continue;
    const a = edgeOf(data, axis, r[0]);
    const b = edgeOf(data, axis, r[1] + 1);
    const span = axis === 'z' ? `${height(a)}–${height(b)}` : `${metres(a, true)}…${metres(b, true)}`;
    // no line break inside an axis (a narrow panel wraps between them)
    parts.push(`${letters[axis]}\u00a0${span}\u00a0m`);
  }
  return parts.join(' · ');
}

/**
 * Box of the clipped region (the camera fit of the views panel): the item's fit box
 * narrowed to the kept columns and rows, and in z to the kept bins above the lowest and the
 * highest ground of the kept footprints. The kept bins are cut to the fit box, which ends at the
 * canopy top, so a z range left open towards 50 m frames the canopy, not the empty bins above;
 * only bins entirely above the canopy are framed on their own.
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @returns {{min: number[], max: number[]}}
 */
export function clipBounds(data, st) {
  const fit = data.fitBounds();
  const min = [...fit.min];
  const max = [...fit.max];
  const clip = makeClip(data, st);
  if (clip.x) { min[0] = edgeOf(data, 'x', clip.x[0]); max[0] = edgeOf(data, 'x', clip.x[1] + 1); }
  if (clip.y) { min[1] = edgeOf(data, 'y', clip.y[0]); max[1] = edgeOf(data, 'y', clip.y[1] + 1); }
  if (clip.z) {
    const { nx, ny } = data.grid;
    const [xlo, xhi] = clip.x || [0, nx - 1];
    const [ylo, yhi] = clip.y || [0, ny - 1];
    let gmin = Infinity;
    let gmax = -Infinity;
    for (let iy = ylo; iy <= yhi; iy++) {
      for (let ix = xlo; ix <= xhi; ix++) {
        const g = data.groundAt(ix, iy);
        gmin = Math.min(gmin, g);
        gmax = Math.max(gmax, g);
      }
    }
    if (!Number.isFinite(gmin)) gmin = gmax = data.ground0;
    const lo = gmin + edgeOf(data, 'z', clip.z[0]);
    const hi = gmax + edgeOf(data, 'z', clip.z[1] + 1);
    const cutLo = Math.max(fit.min[2], lo);
    const cutHi = Math.min(fit.max[2], hi);
    [min[2], max[2]] = cutHi > cutLo ? [cutLo, cutHi] : [lo, hi];
  }
  return { min, max };
}
