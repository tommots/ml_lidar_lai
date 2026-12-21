/**
 * Item picker: one tab per catalog kind, a search box filtering the synthetic stands on the
 * catalog's `search` text (the filter is offered for the synthetic stands only), synthetic
 * stands as a list grouped by the catalog groups, and ECOSENSE as a grid of the reference
 * positions (canopy-group badges) with the dates of the selected position grouped by year.
 * A static export shows no status (every item is ready; the preview says how many of the full
 * data's dates it holds); in server mode every row / chip
 * shows whether the item is ready (filled dot) or not available (not prepared: only prepared
 * items open, the viewer prepares nothing). The synthetic list shows the stands of the
 * shown model series (series.js listedIn; ECOSENSE belongs to every series). Ready items that
 * lack models of the series (catalog `missing_models`) are marked "update" (a ring instead of
 * the dot).
 */
import { h, clear, icon } from './ui.js';
import { KIND_LABELS, KIND_TABS } from './catalog.js';
import { listedIn } from './series.js';
import { OPERATOR } from './operator.js';

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const MONTHS_LONG = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
const CANOPY_ORDER = ['deciduous', 'mixed', 'mixed_conifer', 'mixed_coniferous', 'coniferous'];

/**
 * Display label of a canopy group key, in the paper's words: the paper has two canopy groups,
 * deciduous and mixed/coniferous (the catalog's key 'mixed_conifer').
 * @param {string} g e.g. 'deciduous', 'mixed_conifer'
 * @returns {string} 'Deciduous', 'Mixed/coniferous', else the key capitalised
 */
export function canopyLabel(g) {
  if (!g) return 'Other';
  const k = String(g).toLowerCase();
  if (k.startsWith('decid')) return 'Deciduous';
  if (k.includes('mix') || k.startsWith('conif')) return 'Mixed/coniferous';
  const s = String(g).replace(/_/g, ' ').replace(/\s+/g, ' ');
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/**
 * Number of things with its noun: '1 date', '38 dates'.
 * @param {number} n
 * @param {string} one singular noun
 * @param {string} [many] plural noun (default: one + 's')
 * @returns {string}
 */
function count(n, one, many = `${one}s`) {
  return `${n} ${n === 1 ? one : many}`;
}

function canopyClass(g) {
  const s = String(g || '').toLowerCase();
  if (s.startsWith('decid')) return 'cg-deciduous';
  if (s.startsWith('conif')) return 'cg-coniferous';
  if (s.includes('mix')) return 'cg-mixed';
  return 'cg-other';
}

function parseDate(s) {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(String(s || ''));
  return m ? { y: +m[1], m: +m[2] - 1, d: +m[3] } : null;
}

/**
 * Status of a catalog item: 'ready' (prepared) or 'missing' (only the local server lists those).
 * @param {Object} item catalog item
 * @returns {'ready'|'missing'}
 */
export function itemStatus(item) {
  return item.status === 'ready' ? 'ready' : 'missing';
}

/** Sidebar "Data" section: kind tabs, filter, synthetic list, ECOSENSE positions and date grid. */
export class Picker {
  /**
   * @param {HTMLElement} root container
   * @param {{onSelect: (item: Object, opts: Object) => void, defaultItem?: () => Object|null,
   *   busy?: () => boolean}} handlers `defaultItem`: the page's default data set; `busy`: a data set
   *   is loading or being prepared
   */
  constructor(root, handlers) {
    this.root = root;
    this.handlers = handlers;
    this.cat = null;
    this.kind = null;
    this.query = '';
    this.trap = null;
    this.current = null;
    this.lastOfKind = new Map();   // kind -> id of the data set of that kind shown last
    this.seriesKey = null;
    this.mode = h('p', { class: 'picker-mode', hidden: true });
    this.tabs = h('div', { class: 'tabs', role: 'tablist', 'aria-label': 'Data' });
    this.search = h('input', {
      type: 'search', class: 'search-input', placeholder: 'Filter: species, height, foliation…',
      'aria-label': 'Filter the synthetic stands', autocomplete: 'off', spellcheck: 'false',
    });
    this.search.addEventListener('input', () => { this.query = this.search.value.trim().toLowerCase(); this.render(); });
    this.body = h('div', { class: 'picker-body', role: 'tabpanel' });
    // the filter is offered for the synthetic stands only
    this.searchBox = h('div', { class: 'search' }, icon('search', { size: 16 }), this.search);
    root.append(this.mode, this.tabs, this.searchBox, this.body);
  }

  /**
   * Set (or refresh) the catalog.
   * @param {import('./catalog.js').Catalog} cat
   */
  setCatalog(cat) {
    this.cat = cat;
    if (!this.kind || !cat.kinds.includes(this.kind)) this.kind = cat.kinds[0] || null;
    // a static export (the public site) shows no status line; a server how many items are ready
    const server = cat.mode === 'server';
    const ready = cat.items.filter((i) => i.status === 'ready').length;
    this.mode.textContent = server ? `${ready} of ${cat.items.length} ready` : '';
    this.mode.hidden = !server;
    this.render();
  }

  /**
   * Mark the loaded item and show its tab / trap.
   * @param {string|null} id
   */
  setCurrent(id) {
    this.current = id;
    const it = id && this.cat ? this.cat.byId.get(id) : null;
    if (it) {
      this.kind = it.kind;
      this.lastOfKind.set(it.kind, it.id);
      if (it.kind === 'ecosense' && it.meta.trap) this.trap = it.meta.trap;
    }
    this.render();
  }

  /**
   * Can the picker open this item now: listed for the shown series and prepared.
   * @param {Object|null|undefined} it catalog item
   * @returns {boolean}
   */
  openable(it) {
    return !!it && this.listed(it) && this.available([it]).length > 0;
  }

  /**
   * The data set a kind's tab opens the first time: the page's default data set when it is of that
   * kind (ECOSENSE LT11), else the first of the list (synthetic: the first stand, in the order of
   * renderList; ECOSENSE: the first date of the first position).
   * @param {string} kind
   * @returns {Object|null} catalog item
   */
  firstOf(kind) {
    const def = this.handlers.defaultItem ? this.handlers.defaultItem() : null;
    if (def && def.kind === kind && this.openable(def)) return def;
    const items = this.cat.items.filter((i) => i.kind === kind && this.openable(i));
    if (kind === 'ecosense') {
      return items.sort((a, b) => String(a.meta.trap).localeCompare(String(b.meta.trap), undefined, { numeric: true })
        || String(a.meta.date).localeCompare(String(b.meta.date)))[0] || null;
    }
    const groups = this.cat.groups.filter((g) => g.kind === kind).map((g) => g.key);
    const rank = (i) => (groups.includes(i.group) ? groups.indexOf(i.group) : groups.length);
    return items.sort((a, b) => rank(a) - rank(b) || bySortKey(a, b))[0] || null;
  }

  /**
   * Show another kind's tab and open a data set of it: the one of that kind shown last, else
   * firstOf(kind). When that is the open data set, it is requested again only while another one
   * is loading, which cancels that load.
   * @param {string} k kind
   */
  switchKind(k) {
    if (!this.cat || k === this.kind) return;
    const cur = this.current ? this.cat.byId.get(this.current) : null;
    this.kind = k;
    this.render();
    const last = this.cat.byId.get(this.lastOfKind.get(k));
    const it = this.openable(last) ? last : this.firstOf(k);
    if (!it) return;
    if (cur && it.id === cur.id && !(this.handlers.busy && this.handlers.busy())) return;
    this.handlers.onSelect(it, {});
  }

  /** Focus the search box. */
  focusSearch() {
    if (!this.searchBox.hidden) this.search.focus();
  }

  /**
   * The shown model series: the synthetic list shows its stands, and prepared items lacking
   * some of its models are marked.
   * @param {string|null} key series key
   */
  setSeries(key) {
    if (key === this.seriesKey) return;
    this.seriesKey = key;
    this.render();
  }

  /**
   * The shown series' catalog entry; null when the catalog offers no choice of series (then
   * every item is listed, as before the series existed).
   * @returns {import('./series.js').SeriesInfo|null}
   */
  shownSeries() {
    const list = this.cat ? this.cat.series : [];
    return list.length >= 2 ? list.find((s) => s.key === this.seriesKey) || null : null;
  }

  /**
   * Is an item listed under the shown series? (A stand: when the series' models were evaluated
   * on it; ECOSENSE: always.)
   * @param {Object} it catalog item
   * @returns {boolean}
   */
  listed(it) {
    const s = this.shownSeries();
    return !s || listedIn(it, s.key, this.cat.series, this.cat.models);
  }

  /**
   * Was a prepared item prepared before models of the shown series were added?
   * @param {Object} it catalog item
   * @returns {boolean}
   */
  stale(it) {
    if (it.status !== 'ready' || !Array.isArray(it.missing_models) || !it.missing_models.length) return false;
    const s = this.shownSeries();
    // without a series choice every missing model counts
    return !s || it.missing_models.some((k) => s.models.includes(k));
  }

  /**
   * Neighbouring date of the current ECOSENSE item (same trap).
   * @param {number} delta -1 previous, +1 next
   * @returns {Object|null} catalog item
   */
  neighbourDate(delta) {
    const it = this.current && this.cat ? this.cat.byId.get(this.current) : null;
    if (!it || it.kind !== 'ecosense') return null;
    const list = this.cat.items.filter((x) => x.kind === 'ecosense' && x.meta.trap === it.meta.trap)
      .sort((a, b) => String(a.meta.date).localeCompare(String(b.meta.date)));
    const i = list.findIndex((x) => x.id === it.id);
    const usable = (x) => x.status === 'ready';
    for (let j = i + delta; j >= 0 && j < list.length; j += delta) if (usable(list[j])) return list[j];
    return null;
  }

  /**
   * Show the dates of a reference position. With an ECOSENSE data set open, also open the new
   * position on that data set's date, as a click on the date would; nothing opens where that date
   * is not prepared at the new position.
   * @param {{trap: string, items: Object[]}} t the position and its catalog items
   */
  selectTrap(t) {
    const cur = this.current && this.cat ? this.cat.byId.get(this.current) : null;
    this.trap = t.trap;
    this.render();
    if (!cur || cur.kind !== 'ecosense' || cur.meta.trap === t.trap) return;
    const it = t.items.find((i) => i.meta.date === cur.meta.date);
    if (it && this.available([it]).length) this.handlers.onSelect(it, {});
  }

  matches(item) {
    if (!this.query) return true;
    return this.query.split(/\s+/).every((t) => item.search.includes(t));
  }

  render() {
    if (!this.cat) return;
    const focusedId = document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.focusKey : null;
    // the filter is offered for the synthetic stands only: another tab clears it (before the tab
    // counts are drawn, so that the synthetic count is the unfiltered one again)
    const filterable = this.kind === 'synthetic';
    this.searchBox.hidden = !filterable;
    if (!filterable && this.query) { this.query = ''; this.search.value = ''; }
    this.renderTabs();
    clear(this.body);
    const all = this.cat.items.filter((i) => i.kind === this.kind);
    const items = all.filter((i) => this.listed(i));
    if (!all.length) {
      this.body.appendChild(h('p', { class: 'empty' }, 'No data.'));
    } else if (!items.length) {
      this.body.appendChild(h('p', { class: 'empty' }, 'No stand here was held out for the ',
        h('span', { class: 'series-name' }, this.shownSeries().short), ' models. Choose another model series under Models.'));
    } else if (this.kind === 'ecosense') this.renderEcosense(items);
    else this.renderList(items, all.length);
    if (focusedId) {
      const el = this.root.querySelector(`[data-focus-key="${CSS.escape(focusedId)}"]`);
      if (el) el.focus({ preventScroll: true });
    }
  }

  renderTabs() {
    clear(this.tabs);
    const kinds = this.cat.kinds;
    kinds.forEach((k, i) => {
      // the filter applies to the synthetic stands only: the other tabs count all their items
      const n = this.cat.items.filter((it) => it.kind === k && this.listed(it) && (k !== 'synthetic' || this.matches(it))).length;
      const selected = k === this.kind;
      const btn = h('button', {
        type: 'button', role: 'tab', class: 'tab', 'aria-selected': String(selected), tabindex: selected ? 0 : -1,
        dataset: { focusKey: `tab:${k}` },
        onclick: () => this.switchKind(k),
        onkeydown: (e) => {
          if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
          const j = (i + (e.key === 'ArrowRight' ? 1 : kinds.length - 1)) % kinds.length;
          this.switchKind(kinds[j]);
          this.tabs.querySelector('[aria-selected="true"]')?.focus();
        },
        title: KIND_LABELS[k] || k,
        'aria-label': `${KIND_LABELS[k] || k}, ${k === 'synthetic' ? count(n, 'stand') : (k === 'ecosense' ? count(n, 'position-date') : n)}`,
      }, h('span', { class: 'tab-label' }, KIND_TABS[k] || KIND_LABELS[k] || k), h('span', { class: 'tab-count' }, String(n)));
      this.tabs.appendChild(btn);
    });
  }

  /**
   * @param {Object[]} items items of the kind listed under the shown series
   * @param {number} total items of the kind
   */
  renderList(items, total) {
    const s = this.shownSeries();
    if (s && items.length < total) {
      this.body.appendChild(h('p', { class: 'hint picker-filter' }, 'Stands held out for the ',
        h('span', { class: 'series-name' }, s.short), ` models: ${items.length} of ${total}. Choose the model series under Models.`));
    }
    const groups = this.cat.groups.filter((g) => g.kind === this.kind);
    const known = new Set(groups.map((g) => g.key));
    const orphans = items.filter((i) => !known.has(i.group));
    const all = [...groups.map((g) => ({ ...g, items: items.filter((i) => i.group === g.key) }))];
    if (orphans.length) all.push({ key: '_other', label: groups.length ? 'Other' : '', items: orphans });
    let shown = 0;
    for (const g of all) {
      const list = g.items.filter((i) => this.matches(i)).sort(bySortKey);
      if (!list.length) continue;
      shown += list.length;
      const ul = h('ul', { class: 'item-list' });
      for (const it of list) ul.appendChild(this.row(it));
      this.body.appendChild(h('section', { class: 'item-group' },
        g.label ? h('h3', { class: 'group-title' }, g.label, h('span', { class: 'group-count' }, String(list.length))) : null,
        g.description ? h('p', { class: 'group-desc' }, g.description) : null,
        ul));
    }
    if (!shown) this.body.appendChild(h('p', { class: 'empty' }, `Nothing matches “${this.query}”.`));
  }

  /**
   * Status of an item for tooltips and assistive technology ('' when there is nothing to say).
   * @param {Object} it catalog item
   * @returns {string}
   */
  status(it) {
    return [statusText(it, this.cat), this.stale(it) ? this.staleText() : ''].filter(Boolean).join(', ');
  }

  row(it) {
    const st = itemStatus(it);
    const current = it.id === this.current;
    const li = h('li', { class: `item-row status-${st}${current ? ' current' : ''}` });
    const status = this.status(it);
    li.appendChild(h('button', {
      type: 'button', class: 'item-main', 'aria-current': current ? 'true' : null,
      dataset: { focusKey: `item:${it.id}` },
      'aria-label': status ? `${it.label}. ${status}` : it.label,
      onclick: () => this.handlers.onSelect(it),
    },
    h('span', { class: 'item-title' }, it.label),
    it.subtitle ? h('span', { class: 'item-sub' }, it.subtitle) : null,
    h('span', { class: 'item-foot' },
      h('span', { class: 'item-tags' }, it.tags.map((t) => h('span', { class: 'tag' }, t))),
      this.badge(it, st))));
    return li;
  }

  /** Why an item is marked "update" (plain text). */
  staleText() {
    const s = this.shownSeries();
    return s ? `some ${s.short} models are missing` : 'some models are missing';
  }

  badge(it, st) {
    if (st === 'ready') {
      // a static export holds ready items only, so it shows no "ready" badge
      const ready = this.cat.mode === 'server'
        ? h('span', { class: 'status-badge ready', title: 'Ready: opens at once' },
          h('span', { class: 'dot', 'aria-hidden': 'true' }), h('span', { class: 'badge-text' }, 'ready'))
        : null;
      if (!this.stale(it)) return ready;
      const why = this.staleText();
      const how = this.cat.mode === 'server' ? OPERATOR.rebuildStaleClause : '';
      return h('span', { class: 'status-pair' }, ready, h('span', {
        class: 'status-badge stale', 'aria-hidden': 'true',
        title: `${why.charAt(0).toUpperCase()}${why.slice(1)}${how}`,
      }, 'update'));
    }
    return h('span', { class: 'status-badge missing' }, 'not available');
  }

  renderEcosense(items) {
    const traps = new Map();
    for (const it of items) {
      const t = it.meta.trap || '?';
      if (!traps.has(t)) traps.set(t, { trap: t, group: it.meta.canopy_group || '', items: [] });
      traps.get(t).items.push(it);
    }
    const trapList = [...traps.values()].sort((a, b) => a.trap.localeCompare(b.trap, undefined, { numeric: true }));
    const matching = trapList.filter((t) => t.items.some((i) => this.matches(i)));
    if (!this.trap || !traps.has(this.trap) || (this.query && !matching.some((t) => t.trap === this.trap))) {
      this.trap = (matching[0] || trapList[0]).trap;
    }
    // Trap tiles in their field layout: one grid of 6 rows x 4 columns, LT<row><column> placed at
    // that row and column. Row 1 lies in the north and column 1 in the west (checked against the
    // trap coordinates: row index vs northing r = -0.99, column index vs easting r = 0.98), so the
    // grid shows the positions north up. A trap whose id does not follow LT<digit><digit> keeps the
    // next free cell. The tiles carry the canopy badges and colours, and one legend line names the
    // canopy groups with their counts (no direction marker).
    const byGroup = new Map();
    for (const t of trapList) {
      const g = t.group || '';
      if (!byGroup.has(g)) byGroup.set(g, []);
      byGroup.get(g).push(t);
    }
    const groupKeys = [...byGroup.keys()].sort((a, b) => rankGroup(a) - rankGroup(b) || a.localeCompare(b));
    const legend = h('h3', { class: 'group-title trap-legend' },
      groupKeys.map((g) => h('span', { class: 'trap-legend-item' },
        h('span', { class: `cg-badge ${canopyClass(g)}`, 'aria-hidden': 'true' }, canopyLabel(g).charAt(0)),
        `${canopyLabel(g)} canopy`, h('span', { class: 'group-count' }, String(byGroup.get(g).length)))));
    const tiles = h('div', { class: 'trap-tiles trap-map' });
    for (const t of trapList) {
      const n = this.available(t.items).length;
      const hit = t.items.some((i) => this.matches(i));
      const selected = t.trap === this.trap;
      const hasCurrent = t.items.some((i) => i.id === this.current);
      const rc = /^LT(\d)(\d)$/.exec(t.trap);
      tiles.appendChild(h('button', {
        type: 'button', class: `trap-tile${selected ? ' selected' : ''}${hit ? '' : ' dim'}${hasCurrent ? ' has-current' : ''}`,
        style: rc ? { gridRow: rc[1], gridColumn: rc[2] } : null,
        'aria-pressed': String(selected), dataset: { focusKey: `trap:${t.trap}` },
        'aria-label': `Reference position ${t.trap}, ${canopyLabel(t.group).toLowerCase()} canopy, ${count(n, 'date')}`,
        onclick: () => this.selectTrap(t),
      },
      h('span', { class: 'trap-name' }, t.trap),
      h('span', { class: `cg-badge ${canopyClass(t.group)}`, title: `${canopyLabel(t.group)} canopy`, 'aria-hidden': 'true' }, canopyLabel(t.group).charAt(0)),
      h('span', { class: 'trap-ready', 'aria-hidden': 'true' }, count(n, 'date')),
      hasCurrent ? h('span', { class: 'sr-only' }, ' (shown now)') : null));
    }
    const trapsEl = h('div', { class: 'trap-groups' }, h('div', { class: 'trap-group' }, legend, tiles));
    this.body.appendChild(h('section', { class: 'eco-traps', 'aria-label': 'Reference positions' }, trapsEl));
    this.body.appendChild(this.dateGrid(traps.get(this.trap)));
  }

  /**
   * The items of a list that can be opened: the ready ones (a static export lists only those).
   * @param {Object[]} list catalog items
   * @returns {Object[]}
   */
  available(list) {
    return list.filter((i) => i.status === 'ready');
  }

  dateGrid(t) {
    const list = [...t.items].sort((a, b) => String(a.meta.date).localeCompare(String(b.meta.date)));
    const shown = list.filter((i) => this.matches(i));
    const wrap = h('section', { class: 'date-panel', 'aria-label': `Dates at reference position ${t.trap}` });
    wrap.appendChild(h('div', { class: 'date-head' },
      h('h3', { class: 'date-title' }, `${t.trap}`,
        h('span', { class: 'date-title-sub' }, ` · ${canopyLabel(t.group).toLowerCase()} canopy · ${count(this.available(list).length, 'date')}`))));
    // the dates grouped by year (no seasons: the paper defines its seasons by HDHP-LAI, not by month)
    const years = new Map();
    for (const it of shown) {
      const d = parseDate(it.meta.date);
      if (!d) continue;
      if (!years.has(d.y)) years.set(d.y, []);
      years.get(d.y).push({ it, d });
    }
    for (const [y, arr] of [...years.entries()].sort((a, b) => a[0] - b[0])) {
      wrap.appendChild(h('div', { class: 'year' }, h('div', { class: 'year-label' }, String(y)),
        h('div', { class: 'chips' }, arr.map(({ it, d }) => this.chip(it, d)))));
    }
    if (!shown.length) wrap.appendChild(h('p', { class: 'empty' }, `No date at ${t.trap} matches “${this.query}”.`));
    // the status dots need a key only where not every date is ready (server mode)
    const server = this.cat.mode === 'server';
    const missing = list.filter((i) => itemStatus(i) === 'missing');
    const missingText = missing.length ? 'not available' : null;
    const stale = shown.some((i) => this.stale(i));
    wrap.appendChild(h('p', { class: 'date-legend' },
      server ? h('span', {}, h('span', { class: 'chip-dot ready', 'aria-hidden': 'true' }), 'ready') : null,
      stale ? h('span', {}, h('span', { class: 'chip-dot ready stale', 'aria-hidden': 'true' }), this.staleText()) : null,
      missingText ? h('span', {}, h('span', { class: 'chip-dot missing', 'aria-hidden': 'true' }), missingText) : null,
      h('span', {}, h('span', { class: 'hdhp-mark', 'aria-hidden': 'true' }, 'H'), 'HDHP-LAI on this date')));
    // the preview holds a few dates only: say how many of the full data's
    const pv = this.cat.preview;
    if (pv && !pv.full) {
      wrap.appendChild(h('p', { class: 'hint date-preview' }, pv.datesTotal > pv.datesShown
        ? `Preview version: ${pv.datesShown} of the ${pv.datesTotal} LiDAR acquisition dates are available.`
        : 'Preview version: only these dates are available.'));
    }
    return wrap;
  }

  chip(it, d) {
    const st = itemStatus(it);
    const current = it.id === this.current;
    const hdhp = !!it.meta.has_hdhp;
    const stale = this.stale(it);
    const status = this.status(it);
    const desc = [`${d.d} ${MONTHS_LONG[d.m]} ${d.y}`, status, hdhp ? 'with HDHP-LAI' : ''].filter(Boolean).join(', ');
    const disabled = st === 'missing';
    return h('button', {
      type: 'button', class: `date-chip st-${st}${current ? ' current' : ''}${hdhp ? ' hdhp' : ''}${stale ? ' stale' : ''}`,
      'aria-label': desc, title: status ? `${it.label}\n${status}` : it.label,
      'aria-current': current ? 'true' : null, disabled,
      dataset: { focusKey: `item:${it.id}` },
      onclick: () => this.handlers.onSelect(it, {}),
    },
    // the status dot only where a date can be in another state than ready (server mode) or lacks
    // models; a static export (the preview) holds ready dates only
    this.cat.mode === 'server' || stale ? h('span', { class: 'chip-dot', 'aria-hidden': 'true' }) : null,
    `${d.d} ${MONTHS[d.m]}`,
    hdhp ? h('span', { class: 'hdhp-mark', 'aria-hidden': 'true' }, 'H') : null);
  }
}

/**
 * Status of an item in plain words: '' for a ready item of a static export (everything there is
 * ready); on the local server 'ready' or 'not available' (not prepared).
 * @param {Object} it catalog item
 * @param {{mode: string}} cat catalog
 * @returns {string}
 */
function statusText(it, cat) {
  if (itemStatus(it) === 'ready') return cat.mode === 'server' ? 'ready' : '';
  return 'not available';
}

function rankGroup(g) {
  const i = CANOPY_ORDER.indexOf(String(g).toLowerCase());
  return i < 0 ? 99 : i;
}

function bySortKey(a, b) {
  const ka = Array.isArray(a.sort_key) ? a.sort_key : [a.label];
  const kb = Array.isArray(b.sort_key) ? b.sort_key : [b.label];
  for (let i = 0; i < Math.max(ka.length, kb.length); i++) {
    const x = ka[i];
    const y = kb[i];
    if (x === y) continue;
    if (x === undefined) return -1;
    if (y === undefined) return 1;
    if (typeof x === 'number' && typeof y === 'number') return x - y;
    return String(x).localeCompare(String(y), undefined, { numeric: true });
  }
  return 0;
}
