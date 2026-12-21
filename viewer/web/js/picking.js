/**
 * Pointer and keyboard interaction with the 3-D view: hover tooltip on footprints and
 * voxels, click to select a footprint (its profile goes to the chart), keyboard pan / rotate /
 * zoom.
 *
 * Picking is analytic on the footprint grid (no GPU picking): the first drawn voxel
 * along the ray (exact slab test; in every colour map, so the faint voxels of a fading map
 * can be hovered too), else the raster / ground plane of the cell. Voxels and
 * cells removed by the transect clip (clip.js) are not picked.
 */
import { Vector3 } from 'three';
import { fmt, fmtSigned, rafThrottle } from './ui.js';
import { voxelKey, compareKey, rasterKey, compareRasterKey, voxelThreshold, scaleFor } from './viewstate.js';
import { keepXY, voxelTests } from './clip.js';

/**
 * Visibility test of voxel values for a source (the same rule as voxels.js).
 * @param {number} thr threshold (on |value| for error sources)
 * @param {boolean} abs error source
 * @returns {(v: number) => boolean}
 */
export function voxelFilter(thr, abs) {
  return (v) => (abs ? Math.abs(v) >= thr && Math.abs(v) > 1e-9 : v >= thr && v > 1e-9);
}

/** Share of full opacity below which a voxel of a fading colour map hides no label behind it. */
const OCCLUDER_MIN_ALPHA = 0.1;

/**
 * Voxels that hide a ground label behind them (app.js markerOccluded): the drawn ones
 * (voxelFilter), except that in a fading colour map a voxel drawn at under a tenth of full
 * opacity looks like background and hides nothing. Picking does not use this: the pointer
 * reaches every drawn voxel in every colour map.
 * @param {import('./itemdata.js').ItemData} d
 * @param {Object} st state
 * @param {import('./itemdata.js').Source} src
 * @returns {(v: number) => boolean}
 */
export function occluderFilter(d, st, src) {
  const drawn = voxelFilter(voxelThreshold(d, st, src), src.type === 'error');
  const alpha = scaleFor(d, st, src, 'partial').alpha;
  return alpha ? (v) => drawn(v) && alpha(v) >= OCCLUDER_MIN_ALPHA : drawn;
}

/**
 * Pick the footprint (and voxel) under a client position.
 * @param {Object} app application object (viewer, cur, store)
 * @param {number} clientX
 * @param {number} clientY
 * @returns {Object|null} {view, vp, ray, fp?, voxel?, point?, groundPoint?, grid?, cell?, zCell?, vSrc, rSrc}
 */
export function pickAt(app, clientX, clientY) {
  if (!app.cur) return null;
  const r = app.viewer.rayAt(clientX, clientY);
  if (!r) return null;
  const st = app.store.state;
  const d = app.cur.data;
  const view = r.vp.id;
  const vSrc = d.source(view === 'cmp' ? compareKey(d, st) : voxelKey(d, st));
  const rSrc = d.source(view === 'cmp' ? compareRasterKey(d, st) : rasterKey(d, st));
  const res = { view, vp: r.vp, x: r.x, y: r.y, ray: r.ray, vSrc, rSrc };
  const clip = app.cur.clip;   // the applied transect clip (app.js)
  if (st.showVoxels && vSrc) {
    const visible = voxelFilter(voxelThreshold(d, st, vSrc), vSrc.type === 'error');
    const hit = d.raycastVoxels(r.ray, vSrc, visible, voxelTests(clip, vSrc));
    if (hit) {
      const [cx, cy] = d.cellCenter(hit.ix, hit.iy, vSrc.grid);
      return {
        ...res, voxel: hit, fp: d.cellOf(cx, cy), point: r.ray.at(hit.t, new Vector3()),
        grid: vSrc.grid, cell: [hit.ix, hit.iy], zCell: vSrc.rasterZ(hit.ix, hit.iy),
      };
    }
  }
  // the raster's own grid when it is shown, else the item grid (items without layers too)
  const src = (st.showRaster && rSrc) || (st.active ? d.source(`layer:${st.active}`) : null);
  const grid = src ? src.grid : d.grid;
  const zOf = src ? (src.rasterZ || src.groundAt) : d.rasterZ;
  const g = d.raycastGround(r.ray, grid, zOf);
  if (!g) return res;
  const extra = !!(src && src.extra);
  const inside = (extra ? src.inMask(g.ix, g.iy) : d.inMask(g.ix, g.iy)) && keepXY(clip, ...d.cellCenter(g.ix, g.iy, grid));
  if (!inside) return { ...res, groundPoint: g.point };
  const fp = extra ? d.cellOf(...d.cellCenter(g.ix, g.iy, grid)) : [g.ix, g.iy];
  return { ...res, fp, grid, cell: [g.ix, g.iy], zCell: zOf(g.ix, g.iy), groundPoint: g.point };
}

/**
 * Attach hover, click and keyboard handlers to the canvas host.
 * @param {Object} app application object (viewer, cur, store, tooltip)
 * @param {HTMLElement} el canvas host element
 * @param {{cssVar: (name: string) => string, viewport: HTMLElement}} env
 */
export function wireCanvas(app, el, env) {
  // keyboard: arrows pan, Shift / Ctrl + arrows rotate (OrbitControls), + / - zoom, Home resets
  el.tabIndex = 0;
  el.setAttribute('role', 'application');
  el.setAttribute('aria-label', '3D view. Arrow keys pan, Shift and arrow keys rotate, plus and minus zoom, Home resets the view.');
  app.viewer.controls.listenToKeyEvents(el);
  el.addEventListener('keydown', (e) => {
    if (!app.cur) return;
    const v = app.viewer;
    if (['+', '=', '-', '_'].includes(e.key)) {
      e.preventDefault();
      const f = e.key === '-' || e.key === '_' ? 1.15 : 1 / 1.15;
      const t = v.controls.target;
      v.moveTo(v.camera.position.clone().sub(t).multiplyScalar(f).add(t), t.clone(), false);
    } else if (e.key === 'Home') {
      e.preventDefault();
      v.fit(app.cur.data.fitBounds(), 'oblique', true);
    }
  });

  const hover = rafThrottle((e) => onHover(app, el, env, e));
  let down = null;
  el.addEventListener('pointermove', hover);
  el.addEventListener('pointerleave', () => {
    app.tooltip.hide();
    setHoverOutline(app, null);
  });
  el.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY, t: performance.now() }; app.tooltip.hide(); });
  el.addEventListener('pointerup', (e) => {
    if (!down) return;
    const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
    const dt = performance.now() - down.t;
    down = null;
    if (moved < 5 && dt < 600 && e.button === 0) {
      // click selects a footprint; a click on empty ground goes back to the mean
      const p = pickAt(app, e.clientX, e.clientY);
      const d = app.cur && app.cur.data;
      app.store.set({ footprint: p && p.fp && d && d.inMask(p.fp[0], p.fp[1]) ? p.fp : null });
    }
  });
}

/**
 * Move the hover outline; renders only when the outlined cell changes (pointer moves
 * inside one footprint only move the DOM tooltip).
 * @param {Object} app
 * @param {{ix: number, iy: number, grid: Object, z: number, view?: string}|null} hov
 */
export function setHoverOutline(app, hov) {
  const key = hov ? `${hov.view}|${hov.grid.x0}|${hov.grid.y0}|${hov.grid.cell}|${hov.ix}|${hov.iy}|${hov.z.toFixed(3)}` : '';
  if (key === (app.hoverKey || '')) return;
  app.hoverKey = key;
  if (!app.cur) return;
  app.cur.markers.setHover(hov);
  app.viewer.requestRender();
}

function onHover(app, el, env, e) {
  if (!app.cur || e.buttons) { app.tooltip.hide(); return; }
  const p = pickAt(app, e.clientX, e.clientY);
  const d = app.cur.data;
  if (!p || !p.fp || !d.inMask(p.fp[0], p.fp[1])) {
    app.tooltip.hide();
    setHoverOutline(app, null);
    el.style.cursor = '';
    return;
  }
  const host = env.viewport.getBoundingClientRect();
  const at = { x: e.clientX - host.left, y: e.clientY - host.top, bounds: { w: host.width, h: host.height } };
  const tipKey = `${p.view}|${p.fp}|${p.voxel ? p.voxel.k : '-'}|${p.vSrc ? p.vSrc.key : ''}`;
  if (app.tooltip.key === tipKey && !app.tooltip.el.hidden) {
    app.tooltip.move(at.x, at.y, at.bounds);
    return;
  }
  const st = app.store.state;
  const textColor = env.cssVar('--text');
  const rows = [];
  let title = `Prediction column (${p.fp[0]}, ${p.fp[1]})`;
  if (p.voxel) {
    const dz = p.vSrc.grid.dz;
    title += ` · ${fmtH(p.voxel.k * dz)}–${fmtH((p.voxel.k + 1) * dz)} m`;
    if (p.vSrc.extra) title += ` · ${p.vSrc.label}`;
    const err = p.vSrc.type === 'error';
    // an error source's name already says "− label"
    rows.push({ value: err ? fmtSigned(p.voxel.value, 3) : fmt(p.voxel.value, 3), label: `partial LAI · ${p.vSrc.short}`, color: p.vSrc.color || null });
  }
  // the total rows name the drawn Total LAI source, not the active model; a finer source (the
  // 1 m label voxels) is read at the hovered fine cell
  const rSrc = d.source(p.view === 'cmp' ? compareRasterKey(d, st) : rasterKey(d, st));
  const c = !rSrc || !rSrc.total ? null : (rSrc.grid === d.grid ? p.fp : (p.cell && p.grid === rSrc.grid ? p.cell : null));
  if (c) {
    const v = rSrc.total[c[1] * rSrc.grid.nx + c[0]];
    const err = rSrc.type === 'error';
    const base = rSrc.layerId ? d.layer(rSrc.layerId) : null;
    const plain = rSrc.extra || (base && base.kind === 'truth');
    rows.push({ value: err ? fmtSigned(v, 2) : fmt(v, 2), label: `total LAI · ${rSrc.short}`, color: plain ? textColor : (rSrc.color || null) });
    if (d.truth && base && base.kind === 'model' && !err && rSrc.grid === d.grid) {
      const tt = d.totalAt(d.truth.id, p.fp);
      rows.push({ value: fmt(tt, 2), label: `total LAI · ${d.truth.short}`, color: textColor });
      rows.push({ value: fmtSigned(v - tt, 2), label: 'prediction − label' });
    }
  }
  app.tooltip.show(at.x, at.y, { title, rows, note: 'Click: profile of this column' }, at.bounds, tipKey);
  setHoverOutline(app, {
    view: p.view, ix: p.cell ? p.cell[0] : p.fp[0], iy: p.cell ? p.cell[1] : p.fp[1], grid: p.grid || d.grid,
    z: p.zCell ?? d.rasterZ(p.fp[0], p.fp[1]),
  });
  el.style.cursor = 'pointer';
}

function fmtH(v) {
  return Number.isInteger(v) ? String(v) : v.toFixed(1);
}
