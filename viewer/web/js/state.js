/**
 * Application state: a tiny observable store plus the URL-hash encoding.
 *
 * Item-independent settings (point size, thresholds, visibility, ...) persist across
 * item switches; item-dependent ones (active layer, transect clip, ...) are re-validated
 * against each new item by app.js. The hash holds everything needed to reproduce a
 * view: item, model series, layers, visibility, colour mode, threshold, clip, budget and camera.
 */
import { CAL_PREFIX as CAL } from './itemdata.js';
import { LAI_MAPS } from './colormaps.js';

/** Default state. `null` for item-dependent values means "use the item's default". */
export const DEFAULTS = Object.freeze({
  itemId: null,
  series: null,            // model series key (null = the catalog's default series; viewstate.js)
  active: null,            // active layer id (drives voxels + raster)
  compareLayer: null,      // left half of the compare view
  compare: false,
  voxMode: 'value',        // 'value' | 'error' | 'raw' (unscaled RF profile) | 'extra:<id>'
  rasterSrc: null,         // null = follow voxels, else 'layer:<id>' | 'error:<id>' | 'extra:<id>'
  showPoints: true,
  showVoxels: true,        // on at first
  showRaster: true,
  showGrid: true,
  showMarkers: true,
  showAxes: true,
  showWall: true,          // faint cylinder wall (ECOSENSE)
  showTerrain: false,      // terrain mesh when the item has one
  colorBy: null,           // point attribute name or 'single'
  singleColor: '#9fb3c2',
  pointSize: 2,
  attenuate: true,
  pointOpacity: 1,
  budget: 3_000_000,       // points; Infinity = all points of every item ("all")
  threshold: 0,            // hide voxels below this partial LAI (0: only voxels without LAI)
  errThreshold: 0.15,      // error voxels: hide |error| below this fraction of the colour-scale max
  voxOpacity: 0.85,
  voxStyle: 'solid',       // 'solid' | 'glass'
  voxMap: 'fade_greens',   // colour map of the LAI voxels: 'fade_greens' | 'viridis' (colormaps.js LAI_MAPS)
  scaleMode: 'shared',     // 'shared' | 'layer'
  rasterOpacity: 0.9,
  rasterMap: 'fade_greens', // colour map of the LAI raster: 'fade_greens' | 'viridis'
  // transect clip (clip.js): [lo, hi] inclusive, null = the whole axis
  xRange: null,            // footprint columns
  yRange: null,            // footprint rows
  zRange: null,            // height bins above the footprint's ground
  // no horizontal clip choice: ECOSENSE points always show the footprints with predictions
  // (app.js applyPoints)
  hideGround: false,
  showAllTiers: false,
  hiddenLayers: [],        // layer ids hidden in the profile chart
  shownCalibrated: [],     // calibrated layer ids ('cal:<id>') drawn in the profile chart (hidden by default)
  footprint: null,         // [ix, iy] or null
});

/** Keys whose value depends on the loaded item (re-validated on item switch). */
export const ITEM_KEYS = ['active', 'compareLayer', 'voxMode', 'rasterSrc', 'colorBy', 'xRange', 'yRange', 'zRange', 'footprint'];

/** Hash keys of the transect clip ranges. */
const RANGE_HASH = [['xr', 'xRange'], ['yr', 'yRange'], ['zr', 'zRange']];

/**
 * Minimal observable store.
 */
export class Store {
  /** @param {Object} initial initial state */
  constructor(initial) {
    this.state = { ...initial };
    this.listeners = new Set();
  }

  /**
   * Merge a patch into the state and notify listeners with the changed keys.
   * @param {Object} patch partial state
   * @param {Object} [meta] passed to listeners (e.g. {source: 'hash'})
   * @returns {Set<string>} changed keys
   */
  set(patch, meta = {}) {
    const changed = new Set();
    for (const [k, v] of Object.entries(patch)) {
      if (!same(this.state[k], v)) {
        this.state[k] = v;
        changed.add(k);
      }
    }
    if (changed.size) for (const fn of this.listeners) fn(changed, this.state, meta);
    return changed;
  }

  /**
   * Subscribe to changes.
   * @param {(changed: Set<string>, state: Object, meta: Object) => void} fn
   * @returns {() => void} unsubscribe
   */
  subscribe(fn) {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }
}

function same(a, b) {
  if (a === b) return true;
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((v, i) => v === b[i]);
  return false;
}

const VIS = {
  p: 'showPoints', v: 'showVoxels', r: 'showRaster', g: 'showGrid', m: 'showMarkers', a: 'showAxes', w: 'showWall', t: 'showTerrain',
};

function num(s) {
  const v = Number(s);
  return Number.isFinite(v) ? v : undefined;
}

function nums(s, n) {
  if (!s) return undefined;
  const parts = s.split(',').map(Number);
  return parts.length === n && parts.every(Number.isFinite) ? parts : undefined;
}

/**
 * Parse the URL hash into a partial state (unknown or malformed keys are ignored).
 * @param {string} hash location.hash (with or without '#')
 * @returns {{state: Object, camera: {position: number[], target: number[]}|null}}
 */
export function parseHash(hash) {
  const p = new URLSearchParams(String(hash || '').replace(/^#/, ''));
  const s = {};
  const str = (k) => (p.has(k) ? p.get(k) : undefined);
  if (str('item')) s.itemId = str('item');
  if (str('series')) s.series = str('series');
  if (str('layer')) s.active = str('layer');
  if (str('cmp')) s.compareLayer = str('cmp');
  if (p.has('compare')) s.compare = p.get('compare') === '1';
  if (str('mode')) s.voxMode = str('mode');
  if (str('rsrc')) s.rasterSrc = str('rsrc');
  // 'rtop' (raster over the points) and 'rlab' (values on cells) of older links are ignored:
  // neither is an option (the raster's placement is fixed per item kind, app.js)
  if (p.has('vis')) {
    const v = p.get('vis');
    for (const [c, key] of Object.entries(VIS)) s[key] = v.includes(c);
  }
  if (str('color')) s.colorBy = str('color');
  if (str('pcol') && /^[0-9a-fA-F]{6}$/.test(str('pcol'))) s.singleColor = `#${str('pcol')}`;
  const setNum = (k, key, lo, hi) => {
    const v = num(str(k));
    if (v !== undefined && v >= lo && v <= hi) s[key] = v;
  };
  setNum('psize', 'pointSize', 0.5, 16);
  if (p.has('patt')) s.attenuate = p.get('patt') !== '0';
  setNum('pop', 'pointOpacity', 0.05, 1);
  if (str('budget') === 'all') s.budget = Infinity;
  else setNum('budget', 'budget', 10_000, 1e9);
  setNum('thr', 'threshold', 0, 100);
  setNum('ethr', 'errThreshold', 0, 1);
  setNum('vop', 'voxOpacity', 0.05, 1);
  if (['solid', 'glass'].includes(str('vst'))) s.voxStyle = str('vst');
  if (LAI_MAPS.includes(str('vmap'))) s.voxMap = str('vmap');
  if (LAI_MAPS.includes(str('rmap'))) s.rasterMap = str('rmap');
  if (['shared', 'layer'].includes(str('scale'))) s.scaleMode = str('scale');
  // 'vmax' / 'rmax' (fixed colour max) of older links are ignored: the scales are always
  // automatic
  setNum('rop', 'rasterOpacity', 0.05, 1);
  // transect clip: inclusive column, row and bin ranges (validated per item, viewstate.js)
  for (const [k, key] of RANGE_HASH) {
    const r = nums(str(k), 2);
    if (r && r.every(Number.isInteger)) s[key] = r;
  }
  // links from before the transect clip: a height clip in metres, converted per item to the
  // bins covering it (clip.js validRange)
  const clip = nums(str('clip'), 2);
  if (clip && s.zRange === undefined) s.zRange = { metres: clip };
  // 'hclip' (the horizontal clip of older links) is ignored: ECOSENSE points always show the
  // footprints with predictions
  if (p.has('ground')) s.hideGround = p.get('ground') === 'hide';
  // 'side=1' (Show side experiments); older links wrote 'tiers=all'
  if (p.has('side')) s.showAllTiers = p.get('side') === '1';
  else if (p.has('tiers')) s.showAllTiers = p.get('tiers') === 'all';
  if (str('hide')) s.hiddenLayers = str('hide').split(',').filter(Boolean);
  // calibrated lines in the chart, written as model ids ('cal=exp21,exp21d')
  if (str('cal')) s.shownCalibrated = str('cal').split(',').filter(Boolean).map((id) => (id.startsWith(CAL) ? id : `${CAL}${id}`));
  const fp = nums(str('fp'), 2);
  if (fp) s.footprint = fp.map((v) => Math.round(v));
  const cam = nums(str('cam'), 6);
  return { state: s, camera: cam ? { position: cam.slice(0, 3), target: cam.slice(3) } : null };
}

/**
 * Encode the state (and camera) into a hash string. Values equal to the defaults are
 * left out to keep links short; the item and the active layer are always written, the
 * model series only when it is not the default one.
 * @param {Object} st full state
 * @param {{position: number[], target: number[]}|null} camera camera state
 * @param {Object} [itemDefaults] item-dependent defaults (to skip unchanged values; `series`
 *   = the default series, `compareLayer` that of the shown series)
 * @returns {string} hash without '#'
 */
export function buildHash(st, camera, itemDefaults = {}) {
  const p = new URLSearchParams();
  if (st.itemId) p.set('item', st.itemId);
  if (st.series && st.series !== itemDefaults.series) p.set('series', st.series);
  if (st.active) p.set('layer', st.active);
  if (st.compareLayer && st.compareLayer !== itemDefaults.compareLayer) p.set('cmp', st.compareLayer);
  if (st.compare) p.set('compare', '1');
  if (st.voxMode && st.voxMode !== 'value') p.set('mode', st.voxMode);
  if (st.rasterSrc) p.set('rsrc', st.rasterSrc);
  const vis = Object.entries(VIS).filter(([, key]) => st[key]).map(([c]) => c).join('');
  const visDefault = Object.entries(VIS).filter(([, key]) => DEFAULTS[key]).map(([c]) => c).join('');
  if (vis !== visDefault) p.set('vis', vis || '-');
  if (st.colorBy && st.colorBy !== itemDefaults.colorBy) p.set('color', st.colorBy);
  if (st.colorBy === 'single' && st.singleColor !== DEFAULTS.singleColor) p.set('pcol', st.singleColor.replace('#', ''));
  const putNum = (k, key, d) => { if (st[key] !== null && st[key] !== DEFAULTS[key]) p.set(k, Number(st[key]).toFixed(d).replace(/\.?0+$/, '') || '0'); };
  putNum('psize', 'pointSize', 1);
  if (st.attenuate !== DEFAULTS.attenuate) p.set('patt', st.attenuate ? '1' : '0');
  putNum('pop', 'pointOpacity', 2);
  if (st.budget !== itemDefaults.budget) p.set('budget', st.budget === Infinity ? 'all' : String(Math.round(st.budget)));
  putNum('thr', 'threshold', 3);
  putNum('ethr', 'errThreshold', 3);
  putNum('vop', 'voxOpacity', 2);
  if (st.voxStyle !== DEFAULTS.voxStyle) p.set('vst', st.voxStyle);
  if (st.voxMap !== DEFAULTS.voxMap) p.set('vmap', st.voxMap);
  if (st.rasterMap !== DEFAULTS.rasterMap) p.set('rmap', st.rasterMap);
  if (st.scaleMode !== DEFAULTS.scaleMode) p.set('scale', st.scaleMode);
  putNum('rop', 'rasterOpacity', 2);
  for (const [k, key] of RANGE_HASH) if (Array.isArray(st[key])) p.set(k, st[key].join(','));
  if (st.hideGround) p.set('ground', 'hide');
  if (st.showAllTiers) p.set('side', '1');
  if (st.hiddenLayers && st.hiddenLayers.length) p.set('hide', st.hiddenLayers.join(','));
  if (st.shownCalibrated && st.shownCalibrated.length) p.set('cal', st.shownCalibrated.map((id) => (id.startsWith(CAL) ? id.slice(CAL.length) : id)).join(','));
  if (st.footprint) p.set('fp', st.footprint.join(','));
  if (camera) p.set('cam', [...camera.position, ...camera.target].map((v) => v.toFixed(2)).join(','));
  return p.toString().replace(/%2C/g, ',').replace(/%3A/g, ':');
}
