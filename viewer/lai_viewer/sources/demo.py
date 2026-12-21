"""Procedural demo items — clearly labeled demo data, not project results.

They exercise every feature of the data contract (FORMAT.md) without touching
``data/`` or ``runs/``, so the viewer and the server can be developed and
tested anywhere:

    demo-stand      synthetic-like stand: leaf/wood/tree/species attributes, a truth
                    layer, model layers of several groups and tiers, tree markers,
                    a 1 m extra grid
    demo-cylinder   ECOSENSE-like cylinder: sloped terrain with per-cell ground,
                    RGB, intensity, ground flag, cylinder mask (109 of 11 x 11 cells),
                    reference and baseline values, trap and circle markers
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import fmt
from ..config import CELL_M, DZ_M, NZ
from .base import Progress, Source, no_progress

DEMO_NOTE = "Procedural demo data for testing the viewer. Not a project result."

SPECIES = {1: "beech", 2: "oak", 3: "birch", 4: "maple", 5: "silver fir", 6: "Scots pine"}
SPECIES_COLORS = {1: "#c9a227", 2: "#7a5c2e", 3: "#e3e1d4", 4: "#d1495b", 5: "#2a6f4e", 6: "#5b8e7d"}
DEMO_MODELS = [
    # id, label, group, group_label, tier, color, gain, noise
    ("demo_pn2", "Point encoder (demo)", "raw-point encoder", "Raw-point encoders", 1, "#3a6ea5", 1.15, 0.25),
    ("demo_rf", "Forest on features (demo)", "hand-crafted features", "Hand-crafted features", 1, "#7a8b2e", 0.95, 0.15),
    ("demo_mlp", "MLP on features (demo)", "hand-crafted features", "Hand-crafted features", 1, "#4f8a4a", 0.9, 0.2),
    ("demo_fusion", "Fusion (demo)", "fusion", "Fusion", 2, "#8e6bbf", 1.05, 0.2),
    ("demo_abl", "Ablation (demo)", "raw-point encoder", "Raw-point encoders", 3, "#7fb3e0", 1.4, 0.3),
]


def _tree_points(rng, x, y, z0, height, crown_r, fid, species, n_leaf, n_wood):
    """Trunk + branches (wood) and an ellipsoidal crown shell (leaves)."""
    crown_base = z0 + 0.4 * height
    crown_c = z0 + 0.7 * height
    crown_h = 0.3 * height
    # leaves: denser towards the crown surface
    u = rng.normal(size=(n_leaf, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    rad = rng.beta(4, 1.3, n_leaf)[:, None]
    leaf = u * rad * np.array([crown_r, crown_r, crown_h])
    leaf += np.array([x, y, crown_c])
    # wood: trunk to the crown center and a few branches
    t = rng.uniform(0, 1, n_wood)
    trunk = np.c_[x + rng.normal(0, 0.12, n_wood), y + rng.normal(0, 0.12, n_wood),
                  z0 + t * (crown_c - z0)]
    nb = n_wood // 3
    ang = rng.uniform(0, 2 * np.pi, 7)[rng.integers(0, 7, nb)]
    s = rng.uniform(0, 0.8, nb)
    zb = rng.uniform(crown_base, crown_c, nb)
    trunk[:nb] = np.c_[x + np.cos(ang) * s * crown_r, y + np.sin(ang) * s * crown_r, zb + s * 1.5]
    xyz = np.r_[leaf, trunk]
    material = np.r_[np.ones(n_leaf), np.full(n_wood, 2)].astype(np.uint8)
    tree = np.full(len(xyz), fid, np.uint8)
    spec = np.full(len(xyz), species, np.uint8)
    return xyz, material, tree, spec


def _returns(rng, n):
    nret = rng.choice([1, 2, 3, 4], n, p=[0.45, 0.3, 0.17, 0.08]).astype(np.uint8)
    rnum = (rng.integers(0, 4, n) % nret + 1).astype(np.uint8)
    return rnum, nret


def _profiles_from_points(xyz_leaf, ground_z, grid: fmt.GridSpec, lai_per_point: float):
    """Partial LAI per (cell, bin) proportional to leaf hits (demo 'truth')."""
    ix = np.floor((xyz_leaf[:, 0] - grid.x0) / grid.cell).astype(int)
    iy = np.floor((xyz_leaf[:, 1] - grid.y0) / grid.cell).astype(int)
    ok = (ix >= 0) & (ix < grid.nx) & (iy >= 0) & (iy < grid.ny)
    g = ground_z[iy[ok], ix[ok]]
    k = np.floor((xyz_leaf[ok, 2] - g) / grid.dz).astype(int)
    ok2 = (k >= 0) & (k < grid.nz)
    prof = np.zeros((grid.ny, grid.nx, grid.nz), np.float64)
    np.add.at(prof, (iy[ok][ok2], ix[ok][ok2], k[ok2]), lai_per_point)
    return prof


def _model_layers(rng, truth, mask, smooth=False):
    out = []
    for mid, label, group, glabel, tier, color, gain, noise in DEMO_MODELS:
        p = truth * gain * np.exp(rng.normal(0, noise, truth.shape))
        if smooth:
            p = 0.5 * p + 0.25 * (np.roll(p, 1, axis=2) + np.roll(p, -1, axis=2))
        p[~mask] = np.nan
        out.append((dict(id=mid, kind="model", label=label, short=label.split(" (")[0],
                         group=group, group_label=glabel, tier=tier,
                         tier_label={1: "main text", 2: "appendix", 3: "ablation"}[tier],
                         color=color, held_out=True, training_dataset="demo",
                         series="", series_label="", counterpart=None,   # every series
                         notes=DEMO_NOTE, provenance={"source": "procedural"}), p))
    return out


class DemoSource(Source):
    kind = "demo"

    def groups(self) -> list[dict]:
        return [{"key": "demo", "label": "Demo data (procedural)", "kind": "demo",
                 "description": DEMO_NOTE}]

    def list_items(self) -> list[dict]:
        base = dict(kind="demo", group="demo", est_seconds=5, est_bytes=20_000_000)
        keys = [m[0] for m in DEMO_MODELS]          # the model layers prepare() writes
        return [
            dict(base, id="demo-stand", label="Demo stand · 5 procedural trees",
                 short_label="Demo stand", subtitle="Synthetic-like test item (procedural)",
                 tags=["demo"], search="demo stand synthetic procedural", sort_key=[0],
                 meta={"like": "synthetic", "model_keys": list(keys)}),
            dict(base, id="demo-cylinder", label="Demo cylinder · sloped terrain",
                 short_label="Demo cylinder", subtitle="ECOSENSE-like test item (procedural)",
                 tags=["demo"], search="demo cylinder ecosense procedural", sort_key=[1],
                 meta={"like": "ecosense", "trap": "DEMO", "date": "2026-01-01",
                       "canopy_group": "deciduous", "has_hdhp": True, "model_keys": list(keys)}),
        ]

    def prepare(self, item_id: str, cache_root: Path, progress: Progress = no_progress) -> Path:
        if item_id == "demo-stand":
            return self._stand(cache_root, progress)
        if item_id == "demo-cylinder":
            return self._cylinder(cache_root, progress)
        raise KeyError(item_id)

    # ------------------------------------------------------------------
    def _stand(self, cache_root: Path, progress: Progress) -> Path:
        rng = np.random.default_rng(11)
        progress(0.05, "growing procedural trees")
        trees = [(-4.0, -2.5, 14, 3.2, 1, 1), (1.0, -3.0, 12, 2.8, 2, 2), (5.0, -1.5, 9, 2.2, 3, 3),
                 (-2.0, 3.0, 16, 3.6, 4, 4), (3.5, 3.5, 11, 2.0, 5, 5)]
        parts = [_tree_points(rng, x, y, 0.0, h, r, fid, sp, 260_000, 40_000)
                 for x, y, h, r, fid, sp in trees]
        xyz = np.concatenate([p[0] for p in parts])
        keep = xyz[:, 2] >= 1.0                     # like the synthetic ground filter
        xyz = xyz[keep]
        material = np.concatenate([p[1] for p in parts])[keep]
        tree = np.concatenate([p[2] for p in parts])[keep]
        species = np.concatenate([p[3] for p in parts])[keep]
        rnum, nret = _returns(rng, len(xyz))
        amp = rng.gamma(4, 0.08, len(xyz))
        grid = fmt.GridSpec(x0=-8.0, y0=-6.0, nx=8, ny=6, cell=CELL_M, nz=NZ, dz=DZ_M)
        ground = np.zeros((grid.ny, grid.nx))
        truth = _profiles_from_points(xyz[material == 1], ground, grid, lai_per_point=1.5e-4)
        mask = np.ones((grid.ny, grid.nx), bool)
        attrs = [
            fmt.PointAttribute("height", "Height above ground", "scalar",
                               fmt.scalar_to_uint8(xyz[:, 2], 0, 50), value_range=(0, 50), unit="m"),
            fmt.PointAttribute("material", "Leaf / wood", "category", material,
                               {1: "leaf", 2: "wood"}, colors={1: "#5fa55a", 2: "#8c6d4f"}),
            fmt.PointAttribute("tree", "Tree", "category", tree,
                               {fid: f"tree {fid} ({SPECIES[sp]})" for _, _, _, _, fid, sp in trees}),
            fmt.PointAttribute("species", "Species", "category", species,
                               {sp: SPECIES[sp] for *_, sp in trees},
                               colors={sp: SPECIES_COLORS[sp] for *_, sp in trees}),
            fmt.PointAttribute("return_number", "Return number", "category", rnum,
                               {i: str(i) for i in range(1, 5)}),
            fmt.PointAttribute("number_of_returns", "Number of returns", "category", nret,
                               {i: str(i) for i in range(1, 5)}),
            fmt.PointAttribute("amplitude", "Amplitude", "scalar",
                               fmt.scalar_to_uint8(amp, 0, 1), value_range=(0, 1)),
        ]
        progress(0.4, "writing points")
        with fmt.ItemWriter(cache_root, "demo-stand") as w:
            w.write_points(xyz, attrs, seed=1)
            w.add_grid("mask", mask.astype(np.float32))
            layers = [dict(id="truth", kind="truth", label="Reference (demo truth)", short="Truth",
                           color="#111111", profile="profile:truth", total="total:truth",
                           notes=DEMO_NOTE)]
            w.add_grid("profile:truth", truth)
            w.add_grid("total:truth", truth.sum(axis=2))
            layers[0]["mean_total"] = float(truth.sum(axis=2).mean())
            for meta, prof in _model_layers(rng, truth, mask, smooth=True):
                w.add_grid(f"profile:{meta['id']}", prof)
                tot = np.nansum(prof, axis=2)
                w.add_grid(f"total:{meta['id']}", tot)
                layers.append(dict(meta, profile=f"profile:{meta['id']}", total=f"total:{meta['id']}",
                                   mean_total=float(tot[mask].mean())))
            # 1 m extra grid of the truth (finer voxels)
            g1 = fmt.GridSpec(x0=-8.0, y0=-6.0, nx=16, ny=12, cell=1.0, nz=50, dz=1.0)
            fine = _profiles_from_points(xyz[material == 1], np.zeros((12, 16)), g1, 1.5e-4 * 4)
            w.add_grid("profile1m:truth", fine)
            progress(0.8, "writing manifest")
            w.finish(dict(
                kind="demo", label="Demo stand · 5 procedural trees", short_label="Demo stand",
                subtitle="Procedural test item — not a project result", description=DEMO_NOTE,
                frame={"name": "stand", "units": "m", "z_up": True, "origin_world": None, "crs": None,
                       "description": "Demo stand frame; ground at z = 0"},
                bounds={"min": xyz.min(axis=0).tolist(), "max": xyz.max(axis=0).tolist()},
                grid=grid, mask="mask", layers=layers, default_layer="demo_pn2",
                compare_default="truth",
                values={"references": [], "baselines": []},
                markers=[{"type": "tree", "x": x, "y": y, "label": SPECIES[sp], "fid": fid}
                         for x, y, _, _, fid, sp in trees],
                extra_grids=[{"id": "truth_1m", "label": "Demo truth (1 m voxels)",
                              "grid": g1.meta(), "profile": "profile1m:truth"}],
                info=[["Item", "Demo stand"], ["Trees", "5 procedural trees"], ["Note", DEMO_NOTE]],
                provenance={"generator": "lai_viewer.sources.demo", "inputs": []},
            ))
        progress(1.0, "done")
        return Path(cache_root) / "items" / "demo-stand"

    # ------------------------------------------------------------------
    def _cylinder(self, cache_root: Path, progress: Progress) -> Path:
        rng = np.random.default_rng(23)
        progress(0.05, "building terrain and canopy")
        grid = fmt.GridSpec(x0=-11.0, y0=-11.0, nx=11, ny=11, cell=CELL_M, nz=NZ, dz=DZ_M)

        def terrain(x, y):
            return 0.18 * x + 0.06 * y + 0.4 * np.sin(x / 3.0)

        cx = grid.x0 + (np.arange(grid.nx) + 0.5) * grid.cell
        cy = grid.y0 + (np.arange(grid.ny) + 0.5) * grid.cell
        CX, CY = np.meshgrid(cx, cy)
        # per-cell ground = lowest terrain in the 6 x 6 m context window (as the pipeline does)
        ground = np.min([terrain(CX + dx, CY + dy) for dx in (-3, 0, 3) for dy in (-3, 0, 3)], axis=0)
        # cylinder mask: footprint square touched by the r = 10.9 m disk
        dx = np.maximum(np.abs(CX) - 1, 0)
        dy = np.maximum(np.abs(CY) - 1, 0)
        mask = np.hypot(dx, dy) <= 10.9
        parts = []
        for i in range(14):
            x, y = rng.uniform(-10, 10, 2)
            h = rng.uniform(18, 30)
            parts.append(_tree_points(rng, x, y, terrain(x, y), h, rng.uniform(2.5, 4.5),
                                      i + 1, 1, 70_000, 9_000))
        xyz_c = np.concatenate([p[0] for p in parts])
        mat_c = np.concatenate([p[1] for p in parts])
        ng = 250_000
        gx, gy = rng.uniform(-11, 11, ng), rng.uniform(-11, 11, ng)
        xyz_g = np.c_[gx, gy, terrain(gx, gy) + rng.normal(0, 0.05, ng)]
        xyz = np.r_[xyz_c, xyz_g]
        inside = (np.abs(xyz[:, 0]) <= 11) & (np.abs(xyz[:, 1]) <= 11)
        xyz = xyz[inside]
        hag = xyz[:, 2] - terrain(xyz[:, 0], xyz[:, 1])
        is_ground = (hag < 1.0).astype(np.uint8)
        leaf = np.r_[mat_c == 1, np.zeros(ng, bool)][inside]
        rgb = np.where(leaf[:, None], [70, 120, 60], [120, 100, 80]).astype(np.float64)
        rgb = np.clip(rgb + rng.normal(0, 18, rgb.shape), 0, 255).astype(np.uint8)
        rgb[is_ground == 1] = np.clip(np.array([110, 95, 75]) + rng.normal(0, 12, (is_ground.sum(), 3)),
                                      0, 255).astype(np.uint8)
        rnum, nret = _returns(rng, len(xyz))
        inten = rng.gamma(3, 600, len(xyz))
        truth = _profiles_from_points(xyz[leaf & (is_ground == 0)], ground, grid, 4.8e-4)
        attrs = [
            fmt.PointAttribute("height", "Height above ground", "scalar",
                               fmt.scalar_to_uint8(hag, 0, 50), value_range=(0, 50), unit="m"),
            fmt.PointAttribute("rgb", "True colour", "rgb", rgb),
            fmt.PointAttribute("intensity", "Intensity", "scalar",
                               fmt.scalar_to_uint8(inten, 0, 5000), value_range=(0, 5000)),
            fmt.PointAttribute("return_number", "Return number", "category", rnum,
                               {i: str(i) for i in range(1, 5)}),
            fmt.PointAttribute("number_of_returns", "Number of returns", "category", nret,
                               {i: str(i) for i in range(1, 5)}),
            fmt.PointAttribute("ground", "Ground cut", "flag", is_ground,
                               {0: "kept (model input)", 1: "removed (below the 1 m floor)"},
                               colors={0: "#4caf50", 1: "#9e9e9e"}),
        ]
        progress(0.4, "writing points")
        with fmt.ItemWriter(cache_root, "demo-cylinder") as w:
            w.write_points(xyz, attrs, seed=2)
            w.add_grid("mask", mask.astype(np.float32))
            w.add_grid("ground", ground.astype(np.float32))
            layers = []
            for meta, prof in _model_layers(rng, truth, mask):
                w.add_grid(f"profile:{meta['id']}", prof)
                tot = np.where(mask, np.nansum(prof, axis=2), np.nan)
                w.add_grid(f"total:{meta['id']}", tot)
                mt = float(np.nanmean(tot[mask]))
                layers.append(dict(meta, profile=f"profile:{meta['id']}", total=f"total:{meta['id']}",
                                   mean_total=mt, item_value=mt, held_out=None))
            g_trap = float(terrain(0.0, 0.0))
            grid.ground = {"mode": "per_cell", "array": "ground"}
            progress(0.8, "writing manifest")
            w.finish(dict(
                kind="demo", label="Demo cylinder · sloped terrain", short_label="Demo cylinder",
                subtitle="Procedural test item — not a project result", description=DEMO_NOTE,
                frame={"name": "trap", "units": "m", "z_up": True, "origin_world": None, "crs": None,
                       "description": "Demo trap frame; x, y from the trap, z from the trap's ground"},
                bounds={"min": [-11, -11, float(xyz[:, 2].min())],
                        "max": [11, 11, float(xyz[:, 2].max())]},
                grid=grid, mask="mask", layers=layers, default_layer="demo_pn2",
                compare_default="demo_mlp",
                values={"cylinder": {"radius_m": 10.9, "n_footprints": int(mask.sum())},
                        "references": [
                            {"key": "HDHP", "label": "HDHP-LAI", "value": 4.1,
                             "description": "demo reference value"},
                            {"key": "DHP", "label": "DHP-LAI", "value": None,
                             "description": "no value on this date (demo)"}],
                        "baselines": [{"key": "plot_gap", "label": "Gap fraction", "value": 3.3,
                                       "color": "#c1553f", "description": "demo baseline value"}]},
                markers=[{"type": "trap", "x": 0.0, "y": 0.0, "z": g_trap, "label": "DEMO trap"},
                         {"type": "circle", "x": 0.0, "y": 0.0, "z": g_trap, "r": 10.9,
                          "label": "10.9 m canopy cylinder"}],
                info=[["Item", "Demo cylinder"], ["Note", DEMO_NOTE]],
                provenance={"generator": "lai_viewer.sources.demo", "inputs": []},
            ))
        progress(1.0, "done")
        return Path(cache_root) / "items" / "demo-cylinder"
