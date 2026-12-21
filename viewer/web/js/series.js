/**
 * Model series (FORMAT.md §3 `series`, §2.1 layer `series`): the model versions the viewer
 * shows one at a time, with a switch when there are two or more. The catalog lists them
 * (lai_viewer/registry.py is the source; it holds one series, exp21–23, the paper's models).
 * A model's `counterpart`, the model of the same role in another series, carries a selection
 * from one series into another. Catalogs and manifests without the series fields: a model's
 * series then follows its training set (fallbackSeries), and the texts of series_fallback.js
 * stand in. The truth, the gap-fraction baseline and the field references belong to every
 * series ('').
 */

import {
  ORDER, DEFAULT_KEY, ANCHOR_KEY, FALLBACK, FALLBACK_COUNTERPART, fallbackSeries,
} from './series_fallback.js';

export { fallbackSeries };

/**
 * One model series.
 * @typedef {Object} SeriesInfo
 * @property {string} key e.g. 'exp21_23'
 * @property {string} label e.g. 'The paper’s models'
 * @property {string} short e.g. 'paper' (switch, captions)
 * @property {string} description plain text
 * @property {boolean} default the catalog's default series
 * @property {string[]} models model keys of the series (registry order)
 */

/**
 * Series of a model, from its manifest layer or its catalog entry: its `series`, else the
 * fallback rule; '' = every series (the truth, the gap fraction).
 * @param {{series?: string, kind?: string, training_dataset?: string}|null} m
 * @returns {string}
 */
export function seriesOf(m) {
  if (!m) return '';
  return typeof m.series === 'string' ? m.series : fallbackSeries(m);
}

/**
 * Counterpart of a model (the model of the same role in another series; null when it names
 * none): from the first of the sources that has the key (the manifest layer, then the catalog
 * model); for manifests and catalogs without the key, the table of series_fallback.js.
 * @param {string} id model key
 * @param {...(Object|null|undefined)} sources manifest layer, catalog model
 * @returns {string|null}
 */
export function counterpartFrom(id, ...sources) {
  for (const m of sources) {
    if (m && 'counterpart' in m) return typeof m.counterpart === 'string' && m.counterpart ? m.counterpart : null;
  }
  return FALLBACK_COUNTERPART[id] || null;
}

/**
 * Series of a manifest layer given the series keys the catalog lists: a key the catalog does
 * not list (e.g. one renamed since the item was prepared) is read like a missing one.
 * @param {Object} l manifest layer
 * @param {Set<string>} keys listed series keys (empty: take the layer's as it is)
 * @returns {string}
 */
export function layerSeries(l, keys) {
  const s = seriesOf(l);
  if (!s || !keys.size || keys.has(s)) return s;
  const f = fallbackSeries(l);
  return keys.has(f) ? f : s;
}

/**
 * A series entry with every field; unknown series use their key as label.
 * @param {string} key
 * @param {Object} [s] catalog entry (label, short, description, default, models)
 * @param {string[]} [models] model keys when the entry lists none
 * @returns {SeriesInfo}
 */
function seriesEntry(key, s = {}, models = []) {
  const fb = FALLBACK[key] || {};
  return {
    key,
    label: String(s.label || fb.label || key),
    short: String(s.short || fb.short || s.label || key),
    description: String(s.description || fb.description || ''),
    default: typeof s.default === 'boolean' ? s.default : key === DEFAULT_KEY,
    models: Array.isArray(s.models) ? s.models.map(String) : [...models],
  };
}

/** Sort series entries into the display order (unknown keys last, in their order). */
function byDisplayOrder(list) {
  const rank = (s) => (ORDER.includes(s.key) ? ORDER.indexOf(s.key) : ORDER.length);
  return list.map((s, i) => [s, i]).sort((a, b) => rank(a[0]) - rank(b[0]) || a[1] - b[1]).map(([s]) => s);
}

/**
 * The catalog's series with at least one model, in catalog order; without a list (catalogs
 * before the series) derived from the catalog's models, in the display order.
 * @param {Object} cat catalog as served
 * @returns {SeriesInfo[]}
 */
export function catalogSeries(cat) {
  const models = cat.models || {};
  const keysOf = (key) => Object.keys(models).filter((k) => seriesOf(models[k]) === key);
  if (Array.isArray(cat.series) && cat.series.length) {
    return cat.series.filter((s) => s && typeof s.key === 'string' && s.key)
      .map((s) => seriesEntry(s.key, s, keysOf(s.key))).filter((s) => s.models.length);
  }
  const byKey = new Map();
  for (const [key, m] of Object.entries(models)) {
    const s = seriesOf(m);
    if (!s) continue;
    if (!byKey.has(s)) byKey.set(s, []);
    byKey.get(s).push(key);
  }
  return byDisplayOrder([...byKey].map(([key, keys]) => seriesEntry(key, {}, keys)));
}

/**
 * The series an item knows: the catalog's, plus series of the item's layers the catalog lacks
 * (each with the layer ids it holds; after the catalog's, in the display order).
 * @param {SeriesInfo[]} list catalog series
 * @param {Array<{id: string, series: string, seriesLabel?: string}>} models the item's model layers
 * @returns {SeriesInfo[]}
 */
export function knownSeries(list, models) {
  const out = list.map((s) => ({ ...s, models: [...s.models] }));
  const added = [];
  for (const l of models) {
    if (!l.series) continue;
    let s = out.find((x) => x.key === l.series) || added.find((x) => x.key === l.series);
    if (!s) {
      s = seriesEntry(l.series, l.seriesLabel ? { label: l.seriesLabel } : {});
      added.push(s);
    }
    if (!s.models.includes(l.id)) s.models.push(l.id);
  }
  return [...out, ...byDisplayOrder(added)];
}

/**
 * Key of the default series of a list: the entry marked default, else DEFAULT_KEY, else
 * ANCHOR_KEY (series_fallback.js), else the first ('' without series).
 * @param {SeriesInfo[]} list
 * @returns {string}
 */
export function defaultSeriesKey(list) {
  const s = list.find((x) => x.default) || list.find((x) => x.key === DEFAULT_KEY)
    || list.find((x) => x.key === ANCHOR_KEY) || list[0];
  return s ? s.key : '';
}

/**
 * A series key of the list, else the list's default series.
 * @param {SeriesInfo[]} list
 * @param {string|null} key
 * @returns {string}
 */
export function seriesKeyIn(list, key) {
  return key && list.some((s) => s.key === key) ? key : defaultSeriesKey(list);
}

/**
 * The series that hold a synthetic stand (their models were evaluated on it: the stand is in
 * the test split of their training set): the catalog item's `meta.series_models`, else (catalogs
 * before the series) the series of its `meta.model_keys`. Other kinds (ECOSENSE, demo) belong
 * to every series, as do stands without either field.
 * @param {Object|null} entry catalog item
 * @param {SeriesInfo[]} list known series
 * @param {Object} [models] catalog models (series of model keys the list does not name)
 * @returns {string[]|null} series keys in list order; null = every series
 */
export function itemSeries(entry, list, models = {}) {
  if (!entry || entry.kind !== 'synthetic' || list.length < 2) return null;
  const meta = entry.meta || {};
  const sm = meta.series_models;
  let keys = null;
  if (sm && typeof sm === 'object' && !Array.isArray(sm)) {
    keys = Object.keys(sm).filter((k) => Array.isArray(sm[k]) && sm[k].length);
  } else if (Array.isArray(meta.model_keys)) {
    keys = meta.model_keys.map((k) => {
      const s = list.find((x) => x.models.includes(String(k)));
      return s ? s.key : seriesOf(models[k] || null);
    });
  }
  const held = keys ? list.filter((s) => keys.includes(s.key)).map((s) => s.key) : [];
  return held.length ? held : null;
}

/**
 * Is a catalog item listed under a series (the stand list shows the stands of one series)?
 * @param {Object} entry catalog item
 * @param {string} key series key
 * @param {SeriesInfo[]} list known series
 * @param {Object} [models] catalog models
 * @returns {boolean}
 */
export function listedIn(entry, key, list, models = {}) {
  const held = itemSeries(entry, list, models);
  return !held || held.includes(key);
}
