/**
 * The model series of the full version (lai_viewer/registry.py `SERIES`) for catalogs and
 * manifests that name no series (FORMAT.md §3): the display order, the default key, the texts and
 * the series of a model by its training set. No model has a counterpart in another series, so
 * there is no anchor key and no counterpart table. The public preview
 * (python -m lai_viewer preview) ships viewer/preview/web/js/series_fallback.js in place of this
 * file: one series, named by the catalog, and no fallback data.
 */

/** Display order of the series (catalogs without a series list). */
export const ORDER = ['exp21_23'];

/** Default series when the catalog marks none (the paper's models). */
export const DEFAULT_KEY = 'exp21_23';

/** The series through whose models a selection maps between series (registry.py `counterpart`): none. */
export const ANCHOR_KEY = '';

/** Texts of the series for catalogs without a series list (registry.py SERIES, shortened). */
export const FALLBACK = {
  exp21_23: {
    // in the paper's words, as registry.py names it
    label: 'The paper’s models', short: 'paper',
    description: 'The paper’s models, trained on the training partition of the training set (51 stands, foliation ≤ 75 %) with the height shift and the LAI cap, and the side experiments: without return information, and trained on the training partition of the full stand set (73 stands).',
  },
};

/** Counterparts (registry.py `counterpart`) for catalogs and manifests that name none: none. */
export const FALLBACK_COUNTERPART = {};

/**
 * Series of a model that names none (catalogs and manifests without the series fields): a v2
 * training set = exp21_23; '' (every series) for the truth, the gap fraction and models of a
 * training set the registry does not know (e.g. the demo models).
 * @param {{kind?: string, training_dataset?: string}|null} m manifest layer or catalog model
 * @returns {string}
 */
export function fallbackSeries(m) {
  if (!m || m.kind === 'truth' || m.kind === 'plot_gap') return '';
  const ds = String(m.training_dataset || '');
  return ds.startsWith('v2_') ? 'exp21_23' : '';
}
