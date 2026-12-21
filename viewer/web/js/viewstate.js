/**
 * Pure view-state logic (no DOM, no WebGL): which source each view shows, the model
 * series, the item-dependent defaults, how state carries over to a newly loaded item,
 * colour scales and the legend entries. Everything takes the loaded item and the state
 * explicitly, so it can be reasoned about (and tested) on its own.
 */
import { ITEM_KEYS } from './state.js';
import { CAL_PREFIX } from './itemdata.js';
import { defaultColorBy } from './points.js';
import { sample, seen, errorMapFor, laiMapRange, laiTableFor, fades, fadeAlpha, LAI_MAPS } from './colormaps.js';
import { AXES, RANGE_KEYS, validRange, clampRange, axisSize } from './clip.js';

// ---------------------------------------------------------------------------
// Model series (series.js): the viewer shows the models of one series at a time; the
// truth, extra grids and the cylinder values without a profile belong to every series.
// ---------------------------------------------------------------------------

/** A series key the item knows, else its default series. */
function seriesKey(data, key) {
  return key && data.seriesList.some((s) => s.key === key) ? key : data.defaultSeries;
}

/** State value of a series: null for the default series (links leave it out). */
function seriesValue(data, key) {
  const k = seriesKey(data, key);
  return k === data.defaultSeries ? null : k;
}

/**
 * The series shown: the chosen one when the item knows it, else the default series.
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @returns {string} series key ('' when the item knows no series)
 */
export function effectiveSeries(data, st) {
  return seriesKey(data, st.series);
}

/**
 * The shown series' entry (label, short, description, models).
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @returns {import('./series.js').SeriesInfo|null}
 */
export function currentSeries(data, st) {
  const key = effectiveSeries(data, st);
  return data.seriesList.find((s) => s.key === key) || null;
}

/**
 * Is there a series to choose (two or more series with models)? Without a choice every
 * layer counts as in the series, so the viewer behaves as before the series existed.
 * @param {import('./itemdata.js').ItemData} data
 * @returns {boolean}
 */
export function hasSeriesChoice(data) {
  return data.seriesList.length >= 2;
}

/**
 * Does a layer belong to a series? The truth and layers of every series ('') do; a
 * calibrated layer follows its model.
 * @param {import('./itemdata.js').ItemData} data
 * @param {import('./itemdata.js').Layer|null} l
 * @param {string} series series key
 * @returns {boolean}
 */
export function layerInSeries(data, l, series) {
  if (!l) return false;
  const s = (l.calibrated ? l.base : l).series;
  return !s || !hasSeriesChoice(data) || s === series;
}

/**
 * Is a layer shown in the current series? The one test of every model list: the Models
 * panel, the chart, the totals table, the compare select, the voxel / raster sources, the
 * colour-scale pool and the data sources.
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @param {import('./itemdata.js').Layer|null} l
 * @returns {boolean}
 */
export function inSeries(data, st, l) {
  return layerInSeries(data, l, effectiveSeries(data, st));
}

/**
 * Does a series hold the item, i.e. were its models evaluated on it (the stand is in the test
 * split of their training set)? Every series holds the items the catalog does not restrict:
 * ECOSENSE cylinders, and stands of catalogs that cannot tell.
 * @param {import('./itemdata.js').ItemData} data
 * @param {string} key series key
 * @returns {boolean}
 */
export function seriesHolds(data, key) {
  return !data.heldBy || data.heldBy.includes(key);
}

/**
 * A layer carried into a series through its anchor (the model's `counterpart`, the model of the
 * same role in another series, else the model itself): the layer itself when it belongs there;
 * else the anchor when the item has it and it belongs there; else the item's first layer of the
 * series (manifest order) with that anchor. A calibrated layer maps through its model
 * ('cal:<id>' to the calibrated layer of the mapped model).
 * @param {import('./itemdata.js').ItemData} data
 * @param {string|null} id layer id (a model the item lacks maps through the catalog's counterpart)
 * @param {string} series target series key
 * @returns {string|null} layer id, or null (unknown layer, or no layer of that anchor in the item)
 */
export function toSeries(data, id, series) {
  if (!id) return null;
  const key = String(id);
  const l = data.layer(key);
  // without a series choice every layer counts; a model the item lacks (e.g. one named in a link)
  // still maps through its anchor to the model of the same role
  const inS = (x) => !hasSeriesChoice(data) || layerInSeries(data, x, series);
  if (l && inS(l)) return l.id;
  if (key.startsWith(CAL_PREFIX)) {
    const b = data.layer(toSeries(data, key.slice(CAL_PREFIX.length), series));
    return b && b.cal ? b.cal.id : null;
  }
  const anchor = data.counterpartOf(key) || key;
  const a = data.layer(anchor);
  if (a && inS(a)) return a.id;
  const m = data.models.find((x) => x.counterpart === anchor && inS(x));
  return m ? m.id : null;
}

/**
 * Default active and compare layers of an item in one series: the manifest's default_layer
 * and compare_default carried into the series, else the series' first model (manifest
 * order), the truth or nothing; the compare layer else the truth, another model of the
 * series or the active layer.
 * @param {import('./itemdata.js').ItemData} data
 * @param {string} series series key
 * @param {string|null} [active] the active layer the compare default must differ from
 *   (default: the series' default active layer)
 * @returns {{active: string|null, compareLayer: string|null}}
 */
export function defaultLayers(data, series, active) {
  const m = data.m;
  const models = data.models.filter((l) => layerInSeries(data, l, series));
  const act = toSeries(data, m.default_layer, series) || (models[0] || data.truth || {}).id || null;
  const a = active === undefined ? act : active;
  let cmp = toSeries(data, m.compare_default, series);
  if (!cmp) cmp = data.truth ? data.truth.id : (models.find((l) => l.id !== a)?.id || a);
  return { active: act, compareLayer: cmp };
}

/**
 * The compare layer of a view carried into a series: when it lands on the active layer although
 * the view named two different layers (two models that map to the same model of the series), the
 * series' default compare layer, else the truth or another model of the series, so that the
 * compare view keeps comparing two layers.
 * @param {import('./itemdata.js').ItemData} data
 * @param {string} series series key
 * @param {string|null} active the active layer in the series
 * @param {string|null} cmp the compare layer carried into the series
 * @param {boolean} two the view named two different layers
 * @returns {string|null}
 */
function distinctCompare(data, series, active, cmp, two) {
  if (!two || !cmp || cmp !== active) return cmp;
  const ids = [defaultLayers(data, series, active).compareLayer, data.truth && data.truth.id,
    ...data.models.filter((l) => layerInSeries(data, l, series)).map((l) => l.id)];
  return ids.find((id) => id && id !== active) || cmp;
}

/** Is a voxel / raster source key shown in a series (extra grids always are)? */
function sourceInSeries(data, key, series) {
  if (!key || !data.source(key)) return false;
  const [type, ...rest] = key.split(':');
  return type === 'extra' || layerInSeries(data, data.layer(rest.join(':')), series);
}

/**
 * The series of a view applied to an item. An explicit series in the hash wins when the item
 * knows it. A link (a hash that names the item; it describes the whole view and leaves the
 * default series out) takes the series of the layer or the compare layer it names, else the
 * default series, the first of them that holds the item; else the first series (display order)
 * that holds it, so that a link to a stand opens in a series that holds it. Any other view (an
 * item chosen in the list) keeps the fallback.
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} hs parsed hash state
 * @param {string|null} fallback series of a view that is not a link (state value)
 * @param {boolean} link the hash names the item
 * @returns {string|null} state value (null = the default series)
 */
function hashSeries(data, hs, fallback, link) {
  const known = (k) => !!k && data.seriesList.some((s) => s.key === k);
  if (known(hs.series)) return seriesValue(data, hs.series);
  if (!link) return seriesValue(data, fallback);
  const named = [hs.active, hs.compareLayer].map((id) => (id ? data.seriesOfKey(id) : '')).filter(known);
  const holds = (k) => seriesHolds(data, k);
  const key = [...named, data.defaultSeries].find(holds) || data.seriesList.map((s) => s.key).find(holds);
  return seriesValue(data, key || data.defaultSeries);
}

/**
 * State patch for a change of the model series: the active and the compare layer move to
 * their counterparts in the new series (toSeries; the truth stays), else to the series'
 * defaults, and two compared layers stay two; a raster source of another series follows the
 * voxels again and the voxel mode is checked for the new active layer. Footprint, camera,
 * hidden and shown chart lines stay; a calibrated active layer whose line was drawn passes
 * the line on to its counterpart.
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @param {string} key series key
 * @returns {Object} state patch
 */
export function seriesPatch(data, st, key) {
  const series = seriesKey(data, key);
  // without a model of the shown series the truth (or nothing) only stood in: the new series
  // starts from its defaults
  const standIn = !data.models.some((l) => inSeries(data, st, l));
  const active = (!standIn && toSeries(data, st.active, series)) || defaultLayers(data, series).active;
  const compareLayer = distinctCompare(data, series, active,
    (!standIn && toSeries(data, st.compareLayer, series)) || defaultLayers(data, series, active).compareLayer,
    !!st.compareLayer && st.compareLayer !== st.active);
  const patch = {
    series: seriesValue(data, series),
    active,
    compareLayer,
    voxMode: validMode(data, st.voxMode, active) ? st.voxMode : 'value',
    rasterSrc: sourceInSeries(data, st.rasterSrc, series) ? st.rasterSrc : null,
  };
  // the chart draws the active calibrated layer as it drew the one it replaces (activatePatch)
  const shown = st.shownCalibrated || [];
  const l = data.layer(active);
  if (l && l.calibrated && shown.includes(st.active) && !shown.includes(active)) patch.shownCalibrated = [...shown, active];
  return patch;
}

/**
 * Why the item shows no (or not every) model of the current series, for a notice:
 * 'stale' = the catalog lists models of the series that a new preparation would add
 * (`missing`, the item may hold others of the series: `have`); 'none' = no model of the
 * series was evaluated on this item (`heldBy`: the series whose models were, when the series
 * does not hold the item); 'unknown' = no model of the series and a catalog that cannot tell
 * (written before the series).
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @param {Object|null} catItem the item's catalog entry (`missing_models`, else `meta.model_keys`)
 * @returns {{kind: 'stale'|'unknown'|'none', series: import('./series.js').SeriesInfo, missing: string[],
 *   have: number, heldBy: import('./series.js').SeriesInfo[]}|null} null when there is nothing to say
 */
export function seriesGap(data, st, catItem) {
  // without a series choice only the 'stale' notice applies
  const choice = hasSeriesChoice(data);
  const series = currentSeries(data, st) || (!choice && data.seriesList.length === 1 ? data.seriesList[0] : null);
  if (!series) return null;
  const have = data.models.filter((l) => l.series === series.key).length;
  let keys = null;
  if (catItem && Array.isArray(catItem.missing_models)) keys = catItem.missing_models;
  else if (catItem && catItem.meta && Array.isArray(catItem.meta.model_keys)) keys = catItem.meta.model_keys;
  // a catalog older than the loaded item may still list models the item now has
  const missing = keys ? keys.map(String).filter((k) => !data.layer(k) && data.seriesOfKey(k) === series.key) : [];
  const gap = { series, missing, have, heldBy: [] };
  if (missing.length) return { ...gap, kind: 'stale' };
  if (have || !choice) return null;
  if (!seriesHolds(data, series.key)) {
    return { ...gap, kind: 'none', heldBy: data.seriesList.filter((s) => data.heldBy.includes(s.key)) };
  }
  return { ...gap, kind: keys ? 'none' : 'unknown' };
}

/**
 * Note for a synthetic stand on the shown series' models it does not list: a stand shows only
 * the models whose test split holds it (their stored test predictions; no new inference), so the
 * series' other models are left out, grouped by the stand's role in their training set
 * (catalog item meta.split_roles by the model's training_dataset): 'train', 'val', or not in it.
 * Models the item should hold but lacks (a stale item) are seriesGap's; a series that holds
 * no model of the stand gets seriesGap's notice instead.
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @param {Object|null} catItem the item's catalog entry
 * @returns {string} plain text, or '' when nothing is left out
 */
export function heldOutNote(data, st, catItem) {
  // also with a single series, which the note then leaves unnamed
  if (!data.m || data.m.kind !== 'synthetic') return '';
  const series = currentSeries(data, st) || (data.seriesList.length === 1 ? data.seriesList[0] : null);
  if (!series || !series.models.length) return '';
  const meta = (catItem && catItem.meta) || {};
  const listed = Array.isArray(meta.model_keys) ? new Set(meta.model_keys.map(String)) : null;
  const absent = series.models.filter((k) => !(listed ? listed.has(k) : data.layer(k)));
  if (!absent.length || absent.length === series.models.length) return '';
  const roles = meta.split_roles && typeof meta.split_roles === 'object' ? meta.split_roles : null;
  const roleOf = (k) => {
    const ds = (data.catalogModels[k] || {}).training_dataset;
    return roles && ds ? (roles[ds] || 'none') : 'unknown';
  };
  const what = {
    train: 'were trained on this stand', val: 'used this stand for validation',
    none: 'were neither trained nor tested on this stand', unknown: 'were not tested on this stand',
  };
  const count = { train: 0, val: 0, none: 0, unknown: 0 };
  for (const k of absent) {
    const r = roleOf(k);
    count[r in what ? r : 'unknown'] += 1;
  }
  const groups = Object.keys(what).filter((r) => count[r]);
  // the series is named only where there is a choice
  const name = hasSeriesChoice(data) ? `${series.short} ` : '';
  const head = `Not shown: ${absent.length} of the ${series.models.length} ${name}models`;
  const why = groups.length === 1 ? `, which ${what[groups[0]]}`
    : ` (${groups.map((r) => `${count[r]} ${what[r]}`).join('; ')})`;
  return `${head}${why}.`;
}

/**
 * Name of the shown series for headings and captions ('models <short name>'), or '' when it
 * goes without saying: the item holds models of one series and the default series is shown.
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @returns {string}
 */
export function seriesCue(data, st) {
  if (!hasSeriesChoice(data)) return '';
  const s = currentSeries(data, st);
  const held = new Set(data.models.map((l) => l.series).filter(Boolean));
  return s && (held.size >= 2 || s.key !== data.defaultSeries) ? `models ${s.short}` : '';
}

/**
 * Layer ids visible in lists and the chart given the series and the tier filter (truth,
 * tiers 1-2, the active and the compare layer; every tier when "show all tiers" is on or
 * when the series has no main-text / appendix model on this item).
 * A calibrated layer (ECOSENSE) is listed together with its model: when the model is, or
 * when it is itself the active or the compare layer (then its model is listed too).
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @returns {Set<string>}
 */
export function visibleLayerIds(data, st) {
  const out = new Set();
  const all = st.showAllTiers || !data.models.some((l) => l.tier <= 2 && inSeries(data, st, l));
  const pinned = (l) => !!l && (l.id === st.active || l.id === st.compareLayer);
  for (const l of data.layers) {
    if (l.calibrated || !inSeries(data, st, l)) continue;
    if (l.kind === 'truth' || all || l.tier <= 2 || pinned(l) || pinned(l.cal)) {
      out.add(l.id);
      if (l.cal) out.add(l.cal.id);
    }
  }
  return out;
}

/**
 * Listed layers in list order: the manifest's order, each model followed by its
 * calibrated layer (compare-view select).
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @returns {Array<import('./itemdata.js').Layer>}
 */
export function listedLayers(data, st) {
  const vis = visibleLayerIds(data, st);
  const out = [];
  for (const l of data.layers) {
    if (l.calibrated || !vis.has(l.id)) continue;
    out.push(l);
    if (l.cal && vis.has(l.cal.id)) out.push(l.cal);
  }
  return out;
}

/**
 * State patch that makes a layer the active one (voxels + raster): voxel modes the layer
 * lacks fall back to its values, and a calibrated layer (whose chart line is hidden by
 * default) is drawn in the profile chart.
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @param {string} id layer id
 * @returns {Object} state patch
 */
export function activatePatch(data, st, id) {
  const l = data.layer(id);
  const patch = { active: id };
  if (st.voxMode === 'error' && l && l.kind === 'truth') patch.voxMode = 'value';
  if (st.voxMode === 'raw' && !(l && l.profileRaw)) patch.voxMode = 'value';
  if (String(st.voxMode).startsWith('extra:')) patch.voxMode = 'value';
  const shown = st.shownCalibrated || [];
  if (l && l.calibrated && !shown.includes(id)) patch.shownCalibrated = [...shown, id];
  // the selected model's line is drawn in the profile chart, also if its legend key hid it
  const hidden = st.hiddenLayers || [];
  if (l && !l.calibrated && hidden.includes(id)) patch.hiddenLayers = hidden.filter((x) => x !== id);
  return patch;
}

/**
 * Toggle a layer's line in the profile chart: calibrated layers are shown on request
 * (`shownCalibrated`), every other layer is hidden on request (`hiddenLayers`).
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @param {string} id layer (or series) id
 * @returns {Object} state patch
 */
export function chartTogglePatch(data, st, id) {
  const flip = (list) => (list.includes(id) ? list.filter((x) => x !== id) : [...list, id]);
  const l = data.layer(id);
  if (l && l.calibrated) return { shownCalibrated: flip(st.shownCalibrated || []) };
  return { hiddenLayers: flip(st.hiddenLayers) };
}

/**
 * Is a layer's line hidden in the profile chart?
 * @param {import('./itemdata.js').Layer} l
 * @param {Object} st state
 * @returns {boolean}
 */
export function chartHidden(l, st) {
  return l.calibrated ? !(st.shownCalibrated || []).includes(l.id) : st.hiddenLayers.includes(l.id);
}

/**
 * Voxel source key of the main view (the active layer in the current mode).
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @returns {string} 'layer:<id>' | 'error:<id>' | 'raw:<id>' | 'extra:<id>', '' without an
 *   active layer (an item with no model of the shown series and no truth)
 */
export function voxelKey(data, st) {
  if (typeof st.voxMode === 'string' && st.voxMode.startsWith('extra:') && data.source(st.voxMode)) return st.voxMode;
  if (!st.active) return '';
  if (st.voxMode === 'error' && data.source(`error:${st.active}`)) return `error:${st.active}`;
  if (st.voxMode === 'raw' && data.source(`raw:${st.active}`)) return `raw:${st.active}`;
  return `layer:${st.active}`;
}

/**
 * Voxel source key of the left half of the compare view: the compare layer in the
 * current mode where that mode exists for it, else its values.
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @returns {string} '' without a compare layer
 */
export function compareKey(data, st) {
  const c = st.compareLayer;
  if (!c) return '';
  if (st.voxMode === 'error' && data.source(`error:${c}`)) return `error:${c}`;
  if (st.voxMode === 'raw' && data.source(`raw:${c}`)) return `raw:${c}`;
  return `layer:${c}`;
}

/**
 * Raster source key of the main view: its own source when unlinked, else the voxels'.
 * The raster shows totals, and the sum of a Random Forest's raw (unscaled) profile is not
 * the model's total (that is the total forest, the paper's value), so in the raw-profile
 * mode the raster keeps the layer's total.
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @returns {string}
 */
export function rasterKey(data, st) {
  if (st.rasterSrc && data.source(st.rasterSrc)) return st.rasterSrc;
  const k = voxelKey(data, st);
  return k.startsWith('raw:') ? `layer:${st.active}` : k;
}

/**
 * Raster source key of the left half of the compare view (raw mode: the layer's total).
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @returns {string}
 */
export function compareRasterKey(data, st) {
  const k = compareKey(data, st);
  return k.startsWith('raw:') ? `layer:${st.compareLayer}` : k;
}

/**
 * Is a voxel mode available for a layer of this item?
 * @param {import('./itemdata.js').ItemData} data
 * @param {string} mode 'value' | 'error' | 'raw' | 'extra:<id>'
 * @param {string} active layer id
 * @returns {boolean}
 */
export function validMode(data, mode, active) {
  if (mode === 'value') return true;
  if (mode === 'error') return !!data.source(`error:${active}`);
  if (mode === 'raw') return !!data.source(`raw:${active}`);
  return typeof mode === 'string' && mode.startsWith('extra:') && !!data.source(mode);
}

/**
 * Item-dependent default state; the active and the compare layer are those of a series.
 * @param {import('./itemdata.js').ItemData} data
 * @param {number} defaultBudget point budget default of this device
 * @param {string} [series] series key of the layer defaults (default: the default series)
 * @returns {Object} (`series` = the default series)
 */
export function itemDefaults(data, defaultBudget, series = data.defaultSeries) {
  const { active, compareLayer } = defaultLayers(data, seriesKey(data, series));
  return {
    series: data.defaultSeries,
    active, compareLayer, voxMode: 'value', rasterSrc: null,
    colorBy: defaultColorBy(data.attributes), xRange: null, yRange: null, zRange: null,
    footprint: null, budget: defaultBudget,
  };
}

/**
 * State for a newly loaded item: hash values win, then valid carry-overs from the
 * previous item (same model, same point attribute, same footprint and transect clip on the
 * same grid), then the item's defaults. The model series carries over to an item chosen in the
 * list; a link (`hs.itemId`) brings its own (hashSeries). Layers of another series move to their
 * counterparts in the series (two compared layers stay two: distinctCompare).
 * @param {import('./itemdata.js').ItemData} data new item
 * @param {Object} hs state parsed from the URL hash (may be empty)
 * @param {import('./itemdata.js').ItemData|null} prev previous item
 * @param {Object} st current state
 * @param {number} defaultBudget
 * @returns {Object} state patch
 */
export function itemState(data, hs, prev, st, defaultBudget) {
  const out = { itemId: data.id };
  out.series = hashSeries(data, hs, st.series, !!hs.itemId);
  const series = seriesKey(data, out.series);
  const def = itemDefaults(data, defaultBudget, series);
  const pick = (key, valid) => {
    if (hs[key] !== undefined && hs[key] !== null && valid(hs[key])) return hs[key];
    if (prev && st[key] !== null && st[key] !== undefined && valid(st[key])) return st[key];
    return def[key];
  };
  // the previous item had no model of its series (it showed the truth or nothing as a stand-in):
  // its layers do not carry over, e.g. after the item was prepared again with the series' models
  const standIn = !!prev && hasSeriesChoice(prev)
    && !prev.models.some((l) => layerInSeries(prev, l, seriesKey(prev, st.series)));
  const layerPick = (key) => {
    const h = hs[key] !== undefined && hs[key] !== null ? toSeries(data, hs[key], series) : null;
    if (h) return h;
    const c = prev && !standIn && st[key] !== null && st[key] !== undefined ? toSeries(data, st[key], series) : null;
    return c || def[key];
  };
  // the layer the view names: the hash's, else the one of the previous item
  const named = (key) => (hs[key] !== undefined && hs[key] !== null ? hs[key]
    : (prev && !standIn && st[key] !== null && st[key] !== undefined ? st[key] : null));
  out.active = layerPick('active');
  out.compareLayer = distinctCompare(data, series, out.active, layerPick('compareLayer'),
    !!named('active') && !!named('compareLayer') && named('active') !== named('compareLayer'));
  const mode = pick('voxMode', (m) => validMode(data, m, out.active));
  out.voxMode = validMode(data, mode, out.active) ? mode : 'value';
  out.rasterSrc = hs.rasterSrc && sourceInSeries(data, hs.rasterSrc, series) ? hs.rasterSrc
    : (prev && st.rasterSrc && sourceInSeries(data, st.rasterSrc, series) ? st.rasterSrc : null);
  out.colorBy = pick('colorBy', (c) => c === 'single' || data.attributes.some((a) => a.name === c));
  const sameGrid = prev && prev.kind === data.kind && prev.grid.nx === data.grid.nx && prev.grid.ny === data.grid.ny
    && Math.abs(prev.grid.x0 - data.grid.x0) < 1e-6 && Math.abs(prev.grid.y0 - data.grid.y0) < 1e-6;
  const fpOk = (fp) => Array.isArray(fp) && data.inMask(fp[0], fp[1]);
  out.footprint = hs.footprint && fpOk(hs.footprint) ? hs.footprint : (sameGrid && fpOk(st.footprint) ? st.footprint : null);
  // the transect clip carries over on the same grid (every ECOSENSE trap-date: stepping the dates
  // keeps the slice), the height bins kept inside this item's bins
  for (const axis of AXES) {
    const key = RANGE_KEYS[axis];
    const h = hs[key] !== undefined ? validRange(data, axis, hs[key]) : undefined;
    out[key] = h !== undefined ? h : (sameGrid ? clampRange(st[key], axisSize(data, axis)) : null);
  }
  for (const [k, v] of Object.entries(hs)) if (!(k in out) && k !== 'itemId' && !ITEM_KEYS.includes(k)) out[k] = v;
  return out;
}

/**
 * State patch for a hash that names the loaded item: the hash describes the whole
 * view, so keys it leaves out take their defaults (the series too: then the series of the
 * layer it names, else the default series or the first that holds the item); invalid
 * values fall back, and two compared layers stay two (distinctCompare).
 * @param {import('./itemdata.js').ItemData} data loaded item
 * @param {Object} hs parsed hash state
 * @param {Object} base defaults (general defaults merged with the item defaults)
 * @returns {Object} state patch
 */
export function hashPatch(data, hs, base) {
  const patch = { ...base, ...hs };
  delete patch.itemId;
  patch.series = hashSeries(data, hs, null, true);
  const series = seriesKey(data, patch.series);
  const def = defaultLayers(data, series);
  patch.active = toSeries(data, hs.active, series) || def.active;
  patch.compareLayer = distinctCompare(data, series, patch.active, toSeries(data, hs.compareLayer, series) || def.compareLayer,
    !!hs.active && !!hs.compareLayer && hs.active !== hs.compareLayer);
  if (!validMode(data, patch.voxMode, patch.active)) patch.voxMode = 'value';
  if (patch.rasterSrc && !sourceInSeries(data, patch.rasterSrc, series)) patch.rasterSrc = null;
  if (patch.colorBy !== 'single' && !data.attributes.some((a) => a.name === patch.colorBy)) patch.colorBy = base.colorBy;
  if (patch.footprint && !data.inMask(patch.footprint[0], patch.footprint[1])) patch.footprint = null;
  for (const axis of AXES) patch[RANGE_KEYS[axis]] = validRange(data, axis, hs[RANGE_KEYS[axis]]) || null;
  return patch;
}

/**
 * Do two items share their frame closely enough to keep the camera (e.g. two dates
 * of one ECOSENSE trap)?
 * @param {import('./itemdata.js').ItemData|null} a
 * @param {import('./itemdata.js').ItemData} b
 * @returns {boolean}
 */
export function sameFrame(a, b) {
  if (!a || !b || a.kind !== b.kind) return false;
  const c = (bb) => [0, 1, 2].map((i) => (bb.min[i] + bb.max[i]) / 2);
  const size = (bb) => Math.hypot(bb.max[0] - bb.min[0], bb.max[1] - bb.min[1], bb.max[2] - bb.min[2]);
  const ca = c(a.bounds);
  const cb = c(b.bounds);
  const sa = size(a.bounds);
  const sb = size(b.bounds);
  return Math.hypot(ca[0] - cb[0], ca[1] - cb[1]) < 2 && Math.abs(sa - sb) / Math.max(sa, sb) < 0.25;
}

/**
 * Layer ids that share a colour scale: the layers the viewer lists (so ablation models
 * hidden behind "show all tiers" do not stretch the scale of the shown ones). Calibrated
 * layers join only as the active or the compare layer, so listing them under their models
 * leaves the scale of the uncalibrated layers as it was.
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @returns {string[]} sorted ids
 */
export function scalePool(data, st) {
  return [...visibleLayerIds(data, st)].filter((id) => {
    const l = data.layer(id);
    return !(l && l.calibrated) || id === st.active || id === st.compareLayer;
  }).sort();
}

/**
 * Colour scale of a source: from 0 for values, in the LAI map chosen for the voxels or the
 * raster (st.voxMap / st.rasterMap: the fading greens by default, whose `alpha` gives each voxel or
 * cell an opacity, or viridis); symmetric
 * diverging for errors (blue–white–red on the light theme, blue–dark–red on the dark theme); the
 * max is the 98th percentile shared by the listed layers (or the layer's own); no fixed max.
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state (st.theme selects the map variant)
 * @param {import('./itemdata.js').Source} src
 * @param {'partial'|'total'} what voxels or raster
 * @returns {{type: 'seq'|'div', map: string, from: number, to: number, max: number,
 *   color: (v: number, out: number[]) => number[], alpha?: ((v: number) => number)|null,
 *   seen?: (v: number, out: number[]) => number[]}} color: the voxel / cell colour; alpha: its
 *   opacity factor (fading maps only); seen: the colour shown on the empty canvas
 */
export function scaleFor(data, st, src, what) {
  const max = data.range(src, what, st.scaleMode, scalePool(data, st));
  const theme = st.theme === 'light' ? 'light' : 'dark';
  if (src.type === 'error') {
    const map = errorMapFor(theme);
    return { type: 'div', map, from: 0, to: 1, max, color: (v, out) => sample(map, 0.5 + (0.5 * v) / max, out) };
  }
  const chosen = what === 'partial' ? st.voxMap : st.rasterMap;
  const map = laiTableFor(LAI_MAPS.includes(chosen) ? chosen : LAI_MAPS[0], theme);
  const [from, to] = laiMapRange(map, theme);
  const at = (v) => from + (to - from) * Math.min(1, Math.max(0, v / max));
  return {
    type: 'seq', map, from, to, max,
    color: (v, out) => sample(map, at(v), out),
    alpha: fades(map) ? (v) => fadeAlpha(at(v)) : null,
    seen: (v, out) => seen(map, at(v), out),
  };
}

/**
 * Value below which voxels of a source are hidden: the partial-LAI threshold, or for
 * error sources the |error| threshold, a fraction of the error colour scale's max.
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @param {import('./itemdata.js').Source|null} src
 * @returns {number}
 */
export function voxelThreshold(data, st, src) {
  if (src && src.type === 'error') return (st.errThreshold ?? 0.15) * scaleFor(data, st, src, 'partial').max;
  return st.threshold;
}

/**
 * Unit line of a legend.
 * @param {import('./itemdata.js').Source} src
 * @param {'partial'|'total'} what
 * @returns {string}
 */
export function unitFor(src, what) {
  const base = what === 'partial' ? `partial LAI per ${src.grid.dz} m height bin` : 'total LAI';
  // a no-break space keeps the unit on one line when the legend wraps it
  const unit = '[m²\u00a0m⁻²]';
  return src.type === 'error' ? `Prediction − label, ${base} ${unit}` : `${base.charAt(0).toUpperCase()}${base.slice(1)} ${unit}`;
}

/**
 * Legend entries for the current view (points, voxels, raster). In the compare view every
 * entry belongs to one half (`side` 'left' / 'right'); when both halves use the same scale
 * one entry serves both (`side` 'shared'). The points legend is compact there by default.
 * @param {import('./itemdata.js').ItemData} data
 * @param {Object} st state
 * @param {Object|null} pointsLegend PointCloud.legend()
 * @returns {import('./overlays.js').LegendEntry[]}
 */
export function legendEntries(data, st, pointsLegend) {
  const out = [];
  const cmp = !!st.compare;
  if (st.showPoints && pointsLegend && pointsLegend.type !== 'single') {
    const dimmed = data.attributes.some((a) => a.name === 'ground') && !st.hideGround && st.colorBy !== 'ground';
    out.push({
      ...pointsLegend, key: 'points', side: cmp ? 'shared' : 'main', compactDefault: cmp,
      title: `Points · ${pointsLegend.title}`, note: dimmed ? 'gray: removed ground points' : null,
    });
  }
  const add = (what, pairs, visible) => {
    if (!visible) return;
    const entries = pairs.map(([side, key]) => {
      const src = data.source(key);
      return src ? { side, src, sc: scaleFor(data, st, src, what) } : null;
    }).filter(Boolean);
    if (!entries.length) return;
    // the layer names: "Partial LAI · <model>", "Total LAI · <model>"
    const name = what === 'partial' ? 'Partial LAI' : 'Total LAI';
    const entry = (e, side, title) => ({
      key: `${what}-${side}`, side, type: e.sc.type, map: e.sc.map, from: e.sc.from, to: e.sc.to,
      min: 0, max: e.sc.max, capped: true, title, unit: unitFor(e.src, what),
      sub: st.scaleMode === 'shared' && !e.src.extra
        ? `scale of all models for this ${data.kind === 'ecosense' ? 'position and date' : 'stand'}` : 'own scale',
    });
    if (entries.length === 1) {
      out.push(entry(entries[0], entries[0].side, `${name} · ${entries[0].src.short}`));
      return;
    }
    const [l, r] = entries;
    const same = l.sc.type === r.sc.type && l.sc.map === r.sc.map && l.src.grid.dz === r.src.grid.dz
      && Math.abs(l.sc.max - r.sc.max) < 1e-9;
    if (same) out.push(entry(r, 'shared', `${name} · both halves`));
    else out.push(entry(l, 'left', `${name} · ${l.src.short}`), entry(r, 'right', `${name} · ${r.src.short}`));
  };
  const vox = cmp ? [['left', compareKey(data, st)], ['right', voxelKey(data, st)]] : [['main', voxelKey(data, st)]];
  const ras = cmp ? [['left', compareRasterKey(data, st)], ['right', rasterKey(data, st)]] : [['main', rasterKey(data, st)]];
  add('partial', vox, st.showVoxels);
  add('total', ras, st.showRaster);
  return out;
}
