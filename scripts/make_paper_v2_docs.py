#!/usr/bin/env python
"""Generation-2 (exp21) versions of the paper's method and model-documentation floats.

The first generation of each float was drawn from the exp16* runs by an existing generator
(the source comments of the manuscript's results, methods and appendix sections). This script
runs the same generators with the same options for the exp21* runs
(v2_foliage_max75_zshift: pulse10 re-scans, 45 m z-shift, LAI cap; scripts/make_paper_v2.py).
It edits none of them. It sets their command line, or rebinds the module constants and
functions that hard-code the first generation, and then calls their main(). The visible labels
are the paper's short labels (make_paper_v2.LABEL), which these generators already use.

Subcommands, generators and outputs (OUTDIR = runs/summary/exp21_23/v2_foliage_max75_zshift_paper/)
    featimp       plot_feature_importance.py --experiment v2_foliage_max75_zshift_exp21b_baselines
                  -> fig_feature_importance.{pdf,png}, table_feature_importance.{csv,tex}
                     fig_feature_importance_numbers.json   shares quoted in the text
    arch          plot_model_architectures.py --exp-family exp21
                  -> fig_arch_{rawpoint,handcrafted,fusion}.{pdf,png}
    attention     plot_vertical_attention.py --exp-family exp21
                  -> fig_vertical_attention.{pdf,png}
    modelconfigs  make_table_model_configs.py --exp-family exp21
                  -> table_model_configs.{csv,tex}; the script also checks its values against the
                     hand-edited tables/model_configs.tex of the manuscript sources (--manuscript;
                     the check is skipped with a note when that file is absent)
    overview      plot_methods_overview.py (cache and 3D renders, MODELS -> exp21*) and
                  plot_methods_overview_groups.py (ECOSENSE counts of all 24 traps, compose)
                  -> runs/summary/exp21_23/methods_fig_cache/ (the panel cache)
                     fig_methods_overview.{pdf,png}
                     fig_methods_overview_numbers.json   counts and totals drawn, gen. 1 and 2
    cpu           featimp, arch, attention and modelconfigs (none of them uses a GPU)

What the overview swaps (plot_methods_overview.py is written for new_foliage_max75 / exp16*):
    MODELS                  the five exp16* runs -> the exp21* runs in the same roles
    --dataset               v2/foliage_max75_zshift (the subset; scripts/synthetic_data.py): stand
                            cloud, labels and samples of the figure's two exemplar stands, both
                            test stands in either generation
    dataset_facts()         its full inventory, v1/all_stands, ->
                            v2/foliage_max75_zshift (--full-inventory), so panels a and b show
                            the synthetic dataset of the paper's models: 51 stands and their 70,245
                            column samples (train, val and test, with the rotation, thinning and
                            height-shift copies)
    figure labels           at save time, the real-data subtitle of panel d ("600 stands") becomes
                            "600 canopy clips (24 DHP positions on 25 dates)" (counted from the
                            same pairs, REAL_SUBTITLE), and the panel e title and the note above it
                            name the clip beside the stand (RELABEL_NOTE, RELABEL_TITLE_E); each
                            text must match exactly once. The two panel-e axes read "mean LAI"
                            for "total LAI" (RELABEL_X_E; both texts must match). The
                            real-data subtitle stays on one line
                            inside the frame: both panel-d subtitles shrink alike if needed, to no
                            less than 6.6 pt, and it moves off its column center only as needed
    panels a to c           plot_methods_overview_panels.py: STAND -> the 60 %
                            six-species stand of fig:mesh-to-point-cloud and SAMPLE_COL -> its
                            column by the generator's rule; render_mesh -> a Blender Cycles render
                            in the view of that figure, render_cloud, render_cloud_grid and
                            render_gt_voxels -> the same view (orthographic, no ground plane);
                            build_mesh_cache and render_stand_wide -> skipped (the figure draws
                            no VTK mesh); _draw_methods -> the relabelled gap-fraction box. The
                            stand cache is rebuilt when stand.json in the cache names another stand
    build_pred_cache()      the PointNet++ inference runs on cuda:0, the one card visible
    compose()               dataset name passed by plot_methods_overview_groups.py, hard-coded
                            "v1/foliage_max75", -> v2/foliage_max75_zshift
    plot_methods_overview_groups: CACHE, GROUPS_DIR, PAIRS (exp21_HDHP.csv), NINE
                            (ecosense_mixed_conifer_traps/exp21) and ecosense_counts_24() (its
                            PointNet++ bundle, hard-coded exp16, -> exp21)
The cache is built with plot_methods_overview.py's own stages into runs/summary/exp21_23/
(--outdir), with its compose suppressed there; the figure is composed once, by
plot_methods_overview_groups.py, into OUTDIR.

GPU (overview stages cache, render and both only)
    The cache stage runs one PointNet++ inference (torch), the render stage a Blender Cycles
    render of the stand mesh (growpy env, on the visible card) and VTK/EGL renders of the
    clouds and voxels. Start it with
        CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
    so that torch sees GPU 1 (PCI bus 0000:02:00.0, the card for figure renders) as cuda:0. The
    script stops unless exactly that card is visible (--gpu-bus). VTK does not follow
    CUDA_VISIBLE_DEVICES: it renders on an EGL device, and EGL lists the cards in another order
    (on the machine of the study, EGL device 3 is bus 02:00.0 and EGL device 1 is GPU 3). This
    VTK build (9.6.2) takes the device from VTK_DEFAULT_EGL_DEVICE_INDEX; SetDeviceIndex() on the
    render window, which is what plot_methods_overview.py's --gpu sets, leaves the render on the
    default device. The script therefore looks up the EGL device whose CUDA device is the visible
    card (EGL_NV_device_cuda, no context created), sets VTK_DEFAULT_EGL_DEVICE_INDEX to it
    before VTK loads, and passes the same index as --gpu.

Inputs (read only)
    runs/v2_foliage_max75_zshift_exp21*/    config_resolved.yaml, run_manifest.json,
                                            eval/predictions_profile.npz, ecosense_validation_*/,
                                            best.pt (PointNet++), random_forest/fit_summary.json
    runs/ecosense_mixed_conifer_traps/exp21/predictions_per_lt_date.csv   the 9 other traps
    runs/summary/exp21_23/trap_groups/all/pairs/exp21_HDHP.csv     make_paper_v2.py trapgroups
    data/v2/                                voxels_1m, filtered_pc, samples (two stands) and
                                            subsets/foliage_max75_zshift/splits.json, the stand
                                            mesh (voxel metadata mesh_path),
    data/validation/ecosense/               cube and samples of LT62 on 2024-09-20
    runs/ecosense_baselines/plot_gap/       the gap-fraction total of that trap-date
    <manuscript>/tables/model_configs.tex   the manuscript's hand-edited table, for the check of
                                            modelconfigs only (--manuscript DIR, default
                                            papers/manuscript; skipped when the file is absent)

Run from the repo root with the project env, after make_paper_v2.py trapgroups:
    PY=python                                      # the interpreter of the project env
    $PY scripts/make_paper_v2_docs.py cpu
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $PY scripts/make_paper_v2_docs.py overview
    $PY scripts/make_paper_v2_docs.py overview --stage compose     # redraw from the cache, no GPU
    (every subcommand takes --out-root DIR, the summary tree of make_paper_v2.py;
     modelconfigs and cpu also take --manuscript DIR, the manuscript sources)
    # re-render some panels only (plot_methods_overview.RENDER_KEYS; the point clouds here), then
    # compose; leaving out mesh skips the Blender render of the full stand mesh
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $PY scripts/make_paper_v2_docs.py overview \\
        --stage render --only cloud,cloudgrid,volumes
    # panels a to c on another card (here GPU 3; --gpu-bus names its PCI bus)
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 $PY scripts/make_paper_v2_docs.py overview \\
        --stage render --only mesh,cloud,cloudgrid,gtvox,sample --gpu-bus 0000:C2:00.0
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import make_paper_v2 as P2  # noqa: E402  (also puts src/ and scripts/ on sys.path)
import synthetic_data as SD  # noqa: E402  the synthetic datasets, read through the layout resolver

RUNS = REPO / "runs"
DATASET = P2.DATASET_F                       # v2_foliage_max75_zshift: the run prefix, not a data folder
SYN_DATA = P2.ZSHIFT_SUBSET                  # v2/foliage_max75_zshift: the subset the exp21 runs trained on
FAMILY = P2.MAIN                             # exp21


@P2.under_out
def _paths() -> None:
    """The outputs under P2.OUT (rebound by --out-root)."""
    global OUTDIR, CACHE_PARENT, CACHE
    OUTDIR = P2.OUT / f"{DATASET}_paper"     # runs/summary/exp21_23/v2_foliage_max75_zshift_paper
    CACHE_PARENT = P2.OUT                    # plot_methods_overview.py puts its cache in <outdir>/methods_fig_cache
    CACHE = CACHE_PARENT / "methods_fig_cache"


# Panels a and b show the synthetic dataset of the paper's models: the 51 stands and their
# 70,245 column samples (54,387 / 11,448 / 4,410 train / val / test, rotation, thinning and
# height-shift copies included, as app:zshift counts them).
# (v2_all_stands gives the 73-stand set, 68,157 samples; v2_all_stands_zshift 94,176.)
FULL_INVENTORY = SYN_DATA
# The figure's own labels call each ECOSENSE trap-date a "stand" (plot_methods_overview.ecosense_counts).
# These replace them at save time; each old text must match exactly one text of the figure. The
# panel-d subtitle of the real data is built in cmd_overview from the counts.
REAL_SUBTITLE = "{n} canopy clips ({traps} DHP positions on {dates} dates), {cols:,} column samples"
RELABEL_NOTE = ("Stand LAI = mean LAI of all stand column samples",
                "Stand or clip LAI = mean LAI of its column samples")
RELABEL_TITLE_E = ("e) Predicted stand LAI and comparison to reference labels",
                   "e) Predicted stand and clip LAI and comparison to reference labels")
# the x label of both panel-e axes, the mean over the column samples of the note above
RELABEL_X_E = ("total LAI", "mean LAI")
# The real-data subtitle of panel d stays on one line: a second line would run into the "30" tick
# label of the profile axes, which start 0.010 of the figure height below it. It must lie between
# the synthetic profile axes (right edge 0.479) and the panel frame (0.970). If it does not fit at the
# generator's FS_CAP, both panel-d subtitles shrink alike, to no less than FS_TICK (6.6 pt), the
# figure's smallest text, and the real one moves left of its column center only as far as needed.
SUBTITLE_LEFT_LIMIT, SUBTITLE_RIGHT_LIMIT = 0.485, 0.962
SUBTITLE_MIN_PT = 6.6
SYN_SUBTITLE = re.compile(r"^\d+ stands, [\d,]+ column samples$")
GPU_BUS = "0000:02:00.0"                     # GPU 1 (nvidia-smi index 1), the card for renders

# the run prefix that the generators' defaults name (rebound to DATASET; never read)
GEN1_DATASET = "new_foliage_max75"
# default of --manuscript: the manuscript sources, read only for the check of modelconfigs
MANUSCRIPT = REPO / "papers" / "manuscript"
PAPER_TABLE = MANUSCRIPT / "tables" / "model_configs.tex"

# generation-1 key -> generation-2 key in the same role (exp16b -> exp21b, ...)
GEN2_OF = {v: k for k, v in P2.ROLE_OF.items() if k.startswith(FAMILY)}


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def _run_dir(dataset: str, key: str) -> Path:
    """runs/<dataset>_<key>[_*], matching the key exactly (exp21 must not catch exp21a)."""
    hits = [h for h in sorted(RUNS.glob(f"{dataset}_{key}*"))
            if h.is_dir() and h.name[len(dataset) + 1:].split("_")[0] == key]
    if len(hits) != 1:
        raise SystemExit(f"expected one run bundle for {dataset}_{key}, found {[h.name for h in hits]}")
    return hits[0]


def _run(module, argv: list[str]):
    """Call a generator's main() with its command line set."""
    sys.argv = [f"{module.__name__}.py", *argv]
    print(f"\n$ {' '.join(sys.argv)}", flush=True)
    return module.main()


def _featimp_numbers(fit_summary: Path, pfi) -> dict:
    """Shares the text quotes, from one fit_summary.json, on the figure's entries."""
    s = json.loads(fit_summary.read_text())
    block_of = {key: blk for key, blk, _ in pfi.DISPLAY}
    out = {"source": _rel(fit_summary), "n_train_samples": int(s["n_train_samples"]),
           "rf_params": s["params"]}
    for key, title in pfi.HEADS:
        entries = pfi._collapse(s[key])          # the 25 bin counts pooled, as drawn
        ranked = sorted(entries.items(), key=lambda kv: -kv[1])
        blocks: dict[str, float] = {}
        for k, v in entries.items():
            blocks[block_of[k]] = blocks.get(block_of[k], 0.0) + v
        out[title] = {
            "entries_ranked": [{"feature": "count_z* (25 bins pooled)" if k == "__bins__" else k,
                                "block": block_of[k], "importance": round(v, 6)} for k, v in ranked],
            "top3_entries": [k for k, _ in ranked[:3]],
            "top3_sum": round(sum(v for _, v in ranked[:3]), 6),
            "blocks_ranked": [{"block": b, "importance": round(v, 6)}
                              for b, v in sorted(blocks.items(), key=lambda kv: -kv[1])],
            "rank_of_total_point_count": 1 + [k for k, _ in ranked].index("n_points"),
        }
    return out


def cmd_featimp(_args) -> int:
    import plot_feature_importance as pfi
    exp = f"{DATASET}_{FAMILY}b_baselines"
    _run(pfi, ["--experiment", exp, "--dataset", DATASET, "--outdir", str(OUTDIR)])
    g = _featimp_numbers(RUNS / exp / "random_forest" / "fit_summary.json", pfi)
    (OUTDIR / "fig_feature_importance_numbers.json").write_text(json.dumps(g, indent=2) + "\n")
    tot, prof = g["Total LAI"], g["Vertical LAI profile"]
    pct = next(b["importance"] for b in prof["blocks_ranked"] if b["block"] == "height percentiles")
    print(f"  total-LAI top 3 {tot['top3_entries']} = {tot['top3_sum']:.3f}; "
          f"profile height percentiles {pct:.3f}, blocks {[b['block'] for b in prof['blocks_ranked'][:3]]}; "
          f"n_train {g['n_train_samples']:,}")
    return 0


# =============================================================================
# fig:arch-point, fig:arch-hand, fig:arch-fusion, fig:vertical-attention
# =============================================================================

def cmd_arch(_args) -> int:
    import plot_model_architectures as pma
    _run(pma, ["--dataset", DATASET, "--exp-family", FAMILY, "--outdir", str(OUTDIR)])
    return 0


def cmd_attention(_args) -> int:
    import plot_vertical_attention as pva
    # its default outdir is runs/summary/exp14_17/<dataset>_paper/, so it is always passed
    _run(pva, ["--dataset", DATASET, "--exp-family", FAMILY, "--outdir", str(OUTDIR)])
    return 0


# =============================================================================
# tab:modelconfigs
# =============================================================================

def _tex_rows(path: Path) -> dict[str, list[str]]:
    """{model: cells} of the body rows of a booktabs table."""
    rows, body = {}, False
    for line in path.read_text().splitlines():
        s = line.strip()
        if s.startswith(r"\midrule"):
            body = True
            continue
        if s.startswith(r"\bottomrule"):
            break
        if body and "&" in s:
            cells = [c.strip() for c in s.rstrip("\\").rstrip().rstrip("\\").split("&")]
            rows[cells[0]] = cells
    return rows


def _numbers(cells: list[str]) -> Counter:
    txt = " ".join(cells).replace("{,}", "")
    return Counter(re.findall(r"\d+(?:\.\d+)?", txt))


def cmd_modelconfigs(args) -> int:
    import pandas as pd
    import make_table_model_configs as mtc
    _run(mtc, ["--dataset", DATASET, "--exp-family", FAMILY, "--outdir", str(OUTDIR)])

    # against the hand-edited table of the manuscript: the numbers of the encoder, fusion
    # and size columns per model (its wording, order and columns were edited by hand). Print
    # only; skipped when the manuscript sources (--manuscript) do not hold the table.
    paper_table = Path(getattr(args, "manuscript", MANUSCRIPT)) / PAPER_TABLE.relative_to(MANUSCRIPT)
    if not paper_table.is_file():
        print(f"  manuscript table not found ({_rel(paper_table)}): check against the manuscript skipped")
    else:
        hand, gen = _tex_rows(paper_table), _tex_rows(OUTDIR / "table_model_configs.tex")
        for model in gen:
            if model not in hand:
                print(f"  {model}: not in {_rel(paper_table)}")
                continue
            a, b = _numbers(hand[model][3:6]), _numbers(gen[model][3:6])
            print(f"  {model:14s} encoder/fusion/size values vs {paper_table.name}: "
                  + ("agree" if a == b else f"DIFFER (paper {dict(a)}, generation 2 {dict(b)})"))
    return 0


# =============================================================================
# fig:overview
# =============================================================================

def _cuda_device0_bus() -> str:
    """PCI bus id of this process's CUDA device 0 (cuInit and device queries, no context)."""
    cu = ctypes.CDLL("libcuda.so.1")
    if cu.cuInit(0) != 0:
        raise SystemExit("cuInit failed: no usable CUDA device")
    n = ctypes.c_int()
    cu.cuDeviceGetCount(ctypes.byref(n))
    if n.value != 1:
        raise SystemExit(f"{n.value} CUDA devices visible; make exactly one card visible")
    dev, buf = ctypes.c_int(), ctypes.create_string_buffer(64)
    cu.cuDeviceGet(ctypes.byref(dev), 0)
    cu.cuDeviceGetPCIBusId(buf, 64, dev)
    return buf.value.decode()


def _egl_device_of_cuda0() -> int:
    """Index, in eglQueryDevicesEXT order (the order VTK's EGL device index counts in), of the
    EGL device whose CUDA device is this process's device 0. No EGL display or context is made."""
    egl = ctypes.CDLL("libEGL.so.1")
    egl.eglGetProcAddress.restype = ctypes.c_void_p
    egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]

    def proc(name, restype, *argtypes):
        addr = egl.eglGetProcAddress(name.encode())
        if not addr:
            raise SystemExit(f"EGL has no {name}")
        return ctypes.CFUNCTYPE(restype, *argtypes)(addr)

    dev_t = ctypes.c_void_p
    query = proc("eglQueryDevicesEXT", ctypes.c_uint, ctypes.c_int, ctypes.POINTER(dev_t),
                 ctypes.POINTER(ctypes.c_int))
    string = proc("eglQueryDeviceStringEXT", ctypes.c_char_p, dev_t, ctypes.c_int)
    attrib = proc("eglQueryDeviceAttribEXT", ctypes.c_uint, dev_t, ctypes.c_int,
                  ctypes.POINTER(ctypes.c_long))
    egl_extensions, egl_cuda_device_nv = 0x3055, 0x323A
    n = ctypes.c_int(0)
    query(0, None, ctypes.byref(n))
    devices = (dev_t * n.value)()
    query(n.value, devices, ctypes.byref(n))
    hits = []
    for i in range(n.value):
        ext = (string(devices[i], egl_extensions) or b"").decode()
        cuda = ctypes.c_long(-1)
        if "EGL_NV_device_cuda" in ext and attrib(devices[i], egl_cuda_device_nv, ctypes.byref(cuda)) \
                and cuda.value == 0:
            hits.append(i)
    if len(hits) != 1:
        raise SystemExit(f"EGL devices on CUDA device 0: {hits} (expected one)")
    return hits[0]


def _pin_render_gpu(bus: str) -> int:
    """Stop unless exactly the card on `bus` is visible; return its EGL device index and pin VTK
    to it (VTK_DEFAULT_EGL_DEVICE_INDEX must be set before VTK loads)."""
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise SystemExit("set CUDA_DEVICE_ORDER=PCI_BUS_ID (and CUDA_VISIBLE_DEVICES=1)")
    if "vtkmodules" in sys.modules:
        raise SystemExit("VTK already loaded; the EGL device can no longer be chosen")
    seen = _cuda_device0_bus()
    if seen.lower() != bus.lower():
        raise SystemExit(f"the visible CUDA device sits on bus {seen}, not {bus}")
    idx = _egl_device_of_cuda0()
    os.environ["VTK_DEFAULT_EGL_DEVICE_INDEX"] = str(idx)
    print(f"GPU: CUDA device 0 = bus {seen} (CUDA_VISIBLE_DEVICES="
          f"{os.environ.get('CUDA_VISIBLE_DEVICES')}); VTK/EGL device index {idx}, pid {os.getpid()}",
          flush=True)
    return idx


def _gen2_rel(rel: str) -> str:
    """A plot_methods_overview MODELS path of generation 1 -> the same role in generation 2."""
    run, _, sub = rel.partition("/")
    key = run[len(GEN1_DATASET) + 1:].split("_")[0]
    if not run.startswith(f"{GEN1_DATASET}_") or key not in GEN2_OF:
        raise SystemExit(f"plot_methods_overview.MODELS entry {rel!r} is not an exp16 run")
    d = _run_dir(DATASET, GEN2_OF[key])
    return f"{d.name}/{sub}" if sub else d.name


def _axis_top(profiles, gt, dz: float) -> float:
    """Top of a panel-d profile axis, as plot_methods_overview._profile_ax sets it."""
    import numpy as np
    z = (np.arange(profiles.shape[1]) + 0.5) * dz

    def mass_top(series, q=0.99):
        tot = series.sum()
        if tot <= 0:
            return z[-1]
        k = np.nonzero(np.cumsum(series) >= q * tot)[0]
        return z[k[0]] + dz if k.size else z[-1]

    top = mass_top(profiles.mean(0))
    if gt is not None:
        k = np.nonzero(gt > 0.001)[0]
        if k.size:
            top = max(top, z[k[-1]] + dz)
    return float(top)


def _overview_numbers(pmo, cache: Path, facts: dict, eco: tuple[int, int]) -> dict:
    """What the figure prints and draws from one cache: panel titles, panel d and e."""
    import numpy as np
    m = dict(np.load(cache / "pred_models.npz", allow_pickle=True))
    keep = np.array([str(g) not in pmo.EXCLUDED_GROUPS and str(lab) not in pmo.EXCLUDED_MODELS
                     for g, lab in zip(m["groups"], m["labels"])])
    labels = [str(x) for x in m["labels"][keep]]
    ref = json.loads((cache / "field_reference.json").read_text())
    sv, rv = np.load(cache / "pred_syn_volume.npz"), np.load(cache / "pred_real_volume.npz")
    rz0 = float(rv["ground_z"].mean())
    return {
        "cache": _rel(cache),
        "panel_a_stands": facts["n_all_stands"],
        "panel_b_title": {"column_samples": facts["n_all_samples"], "stands": facts["n_all_stands"]},
        "panel_d_synthetic": {"stands": facts["n_test"], "column_samples": facts["n_test_samples"],
                              "profile_axis_top_m": _axis_top(m["syn_profile"][keep], m["gt_profile"],
                                                              pmo.PRED_Z),
                              "volume_columns": int(len(sv["pred"])),
                              "volume_canopy_cap_m": float(pmo.canopy_cap(sv["pred"], 0.0))},
        "panel_d_real": {"stands": eco[0], "column_samples": eco[1],
                         "trap_date": f"{pmo.ECO_LT} {pmo.ECO_DATE}",
                         "profile_axis_top_m": _axis_top(m["real_profile"][keep], None, pmo.PRED_Z),
                         "volume_columns": int(len(rv["profile"])),
                         "volume_canopy_cap_m": float(pmo.canopy_cap(rv["profile"], rz0) - rz0)},
        "panel_d_models": labels,
        "panel_e_synthetic_total": {lab: round(float(v), 4) for lab, v in
                                    zip(labels, m["syn_total"][keep])} | {"true (mesh)": round(float(m["gt_total"]), 4)},
        "panel_e_real_total": {lab: round(float(v), 4) for lab, v in zip(labels, m["real_total"][keep])}
                              | {pmo.PHYSICS_LABEL: ref.get("physics_total"),
                                 "litter trap": ref.get("LTLAI"), "hemispherical photo": ref.get("DHPLAI")},
    }


def cmd_overview(args) -> int:
    gpu = args.stage != "compose"
    egl = _pin_render_gpu(args.gpu_bus) if gpu else None
    import pandas as pd
    import plot_methods_overview as pmo
    import plot_methods_overview_groups as pmog

    # --- plot_methods_overview: the exp21 runs, the v2 data and the one visible card ---------
    pmo.MODELS = [(lab, grp, _gen2_rel(rel)) for lab, grp, rel in pmo.MODELS]
    for lab, _, rel in pmo.MODELS:
        key = rel.split("/")[0][len(DATASET) + 1:].split("_")[0]
        if P2.LABEL[key] != lab:
            raise SystemExit(f"{rel}: label {lab!r} is not the paper's {P2.LABEL[key]!r}")
        print(f"  {lab:14s} <- runs/{rel}")

    pmo.FULL_INVENTORY = args.full_inventory          # the generator's own read of the full inventory
    facts_of = pmo.dataset_facts

    def dataset_facts(dataset: str) -> dict:
        facts = facts_of(dataset)
        full = SD.splits(SD.dataset(args.full_inventory))
        facts.update(n_all_stands=int(full["n_stands"]),
                     n_all_samples=int(sum(full["n_files_per_split"].values())))
        return facts

    pmo.dataset_facts = dataset_facts
    pred_cache = pmo.build_pred_cache
    pmo.build_pred_cache = lambda dataset, cache, device=None: pred_cache(dataset, cache, device="cuda:0")
    compose = pmo.compose

    # --- panels a to c: the stand and view of fig:mesh-to-point-cloud, and the relabelled
    # gap-fraction box (plot_methods_overview_panels.py) ---------------------------------------
    import plot_methods_overview_panels as pmop
    pmo.STAND = pmop.STAND
    pmo.SAMPLE_COL = pmop.sample_col(SYN_DATA)
    pmo.build_mesh_cache = pmop.skip_mesh_cache
    pmo.render_mesh = pmop.render_mesh
    pmo.render_stand_wide = pmop.skip_wide
    pmo.render_cloud = pmop.render_cloud
    pmo.render_cloud_grid = pmop.render_cloud_grid
    pmo.render_gt_voxels = pmop.render_gt_voxels
    pmo._draw_methods = pmop.draw_methods
    # every LAI voxel of the figure in the viewer's Fading green (plot_lai_colormap.py)
    pmo.render_sample = pmop.render_sample
    pmo.render_volume = pmop.render_volume
    pmo.LAI_CMAP = pmop.colorbar_cmap()
    stand = pmop.ensure_stand_cache(SYN_DATA, CACHE) if gpu else pmop.check_stand_cache(CACHE)
    print(f"  panels a and b: {stand['stand']}, column {stand['sample_col']}; "
          f"orthographic scale {stand['frames']['mesh']['ortho_scale']} m")

    if gpu:
        pmo.compose = lambda *_a, **_k: print("  (compose deferred to plot_methods_overview_groups)")
        argv = (["--dataset", SYN_DATA, "--stage", args.stage, "--gpu", str(egl),
                 "--outdir", str(CACHE_PARENT)] + (["--rebuild-cache"] if args.rebuild_cache else [])
                + (["--only", args.only] if args.only else []))
        _run(pmo, argv)
        if args.stage == "cache":
            print(f"cache in {_rel(CACHE)}; --stage render draws the panels and the figure")
            return 0

    # --- plot_methods_overview_groups: 24-trap counts from the exp21 bundles, compose ---------
    units: dict = {}

    def ecosense_counts_24() -> tuple[int, int]:
        """plot_methods_overview_groups.ecosense_counts_24 with exp21's PointNet++ bundle."""
        bundles = sorted((RUNS / f"{DATASET}_{FAMILY}").glob("ecosense_validation_*"))
        if len(bundles) != 1:
            raise SystemExit(f"expected one PointNet++ ECOSENSE bundle, found {len(bundles)}")
        per = pd.concat([pd.read_csv(bundles[0] / "predictions_per_lt_date.csv"),
                         pd.read_csv(pmog.NINE)], ignore_index=True)[["lt", "date", "n_samples"]]
        if per.duplicated(["lt", "date"]).any():
            raise SystemExit("a trap-date appears in both prediction sets")
        pairs = pd.read_csv(pmog.PAIRS)
        keep = pairs.loc[pairs["HDHP_sub"].notna(), ["lt", "date"]]
        m = per.merge(keep, on=["lt", "date"], how="inner")
        if len(m) != len(keep) or m["lt"].nunique() != 24:
            raise SystemExit(f"{len(m)} of {len(keep)} reference trap-dates have predictions "
                             f"over {m['lt'].nunique()} traps")
        units.update(traps=int(m["lt"].nunique()), dates=int(m["date"].nunique()))
        if len(m) != units["traps"] * units["dates"]:
            raise SystemExit(f"{len(m)} trap-dates are not {units['traps']} traps on every one of "
                             f"{units['dates']} dates; the panel d label would be wrong")
        return int(len(m)), int(m["n_samples"].sum())

    pmog.GROUPS_DIR = P2.TG_OUT
    pmog.CACHE = CACHE
    pmog.PAIRS = P2.TG_OUT / "all" / "pairs" / f"{FAMILY}_HDHP.csv"
    pmog.NINE = RUNS / "ecosense_mixed_conifer_traps" / FAMILY / "predictions_per_lt_date.csv"
    pmog.ecosense_counts_24 = ecosense_counts_24
    pmo.compose = lambda cache, outdir, _dataset: compose(cache, outdir, SYN_DATA)

    # The generator's labels are hard-coded in compose(); replace four of them in the figure
    # just before each save, and stop unless each old text (or, at the second save, its
    # replacement) occurs exactly as often as given (once, and twice for the panel-e axes).
    import math
    import matplotlib.figure as mfig
    from matplotlib.text import Text
    n_obs, n_cols = ecosense_counts_24()
    real_sub = REAL_SUBTITLE.format(n=n_obs, traps=units["traps"], dates=units["dates"], cols=n_cols)
    swaps = ((f"{n_obs} stands, {n_cols:,} column samples", real_sub, 1), (*RELABEL_NOTE, 1),
             (*RELABEL_TITLE_E, 1), (*RELABEL_X_E, 2))
    savefig = mfig.Figure.savefig
    fit: dict = {}

    def fit_subtitles(fig, texts) -> None:
        """Fit the real-data subtitle of panel d on one line between SUBTITLE_LEFT_LIMIT and
        SUBTITLE_RIGHT_LIMIT: shrink both panel-d subtitles alike if needed (not below
        SUBTITLE_MIN_PT), then center it on its column as far as the limits allow."""
        real = [t for t in texts if t.get_text() == real_sub]
        syn = [t for t in texts if SYN_SUBTITLE.match(t.get_text())]
        if len(real) != 1 or len(syn) != 1:
            raise SystemExit(f"panel-d subtitles: {len(real)} real, {len(syn)} synthetic (expected 1, 1)")
        get = getattr(fig.canvas, "get_renderer", None)
        renderer = get() if get is not None else fig._get_renderer()
        inv = fig.transFigure.inverted()

        def extent() -> tuple[float, float]:
            b = inv.transform(real[0].get_window_extent(renderer))
            return float(b[0, 0]), float(b[1, 0])

        # the first save records the generator's values; the second finds the text already fitted
        fit.setdefault("generator_fontsize_pt", float(real[0].get_fontsize()))
        fit.setdefault("column_centre", float(real[0].get_position()[0]))
        lo, hi = SUBTITLE_LEFT_LIMIT, SUBTITLE_RIGHT_LIMIT
        fs = float(real[0].get_fontsize())
        while extent()[1] - extent()[0] > hi - lo:
            x0, x1 = extent()
            fs = math.floor(10 * fs * (hi - lo) / (x1 - x0)) / 10
            if fs < SUBTITLE_MIN_PT:
                raise SystemExit(f"the panel-d subtitle {real_sub!r} needs {fs} pt to fit on one line, "
                                 f"below the figure's smallest text ({SUBTITLE_MIN_PT} pt); shorten it")
            for t in (real[0], syn[0]):
                t.set_fontsize(fs)
        x0, x1 = extent()
        half = (x1 - x0) / 2
        centre = min(max(fit["column_centre"], lo + half), hi - half)
        real[0].set_x(centre)
        x0, x1 = extent()
        fit.update(fontsize_pt=fs, centre=round(centre, 4), left_edge=round(x0, 4),
                   right_edge=round(x1, 4))

    def relabelled_savefig(fig, *a, **k):
        texts = fig.findobj(Text)
        for old, new, n in swaps:
            n_old = sum(t.get_text() == old for t in texts)
            n_new = sum(t.get_text() == new for t in texts)
            if n_old == n and n_new == 0:
                for t in texts:
                    if t.get_text() == old:
                        t.set_text(new)
            elif not (n_old == 0 and n_new == n):
                raise SystemExit(f"relabel: {n_old} texts read {old!r}, {n_new} read {new!r} "
                                 f"(expected {n})")
        fit_subtitles(fig, texts)
        stand["altitude_arrow_base"] = pmop.place_altitude_arrow(fig, CACHE)
        stand["label_key_color"] = pmop.recolor_label_key(fig)
        return savefig(fig, *a, **k)

    mfig.Figure.savefig = relabelled_savefig
    try:
        _run(pmog, ["--outdir", str(OUTDIR)])
    finally:
        mfig.Figure.savefig = savefig
    for old, new, n in swaps:
        print(f"  relabelled: {old!r} -> {new!r} ({n}x)")
    print(f"  panel-d subtitles at {fit['fontsize_pt']} pt (generator {fit['generator_fontsize_pt']} pt); "
          f"real-data subtitle from x = {fit['left_edge']} to {fit['right_edge']}, centred at "
          f"{fit['centre']} (column centre {round(fit['column_centre'], 4)})")

    gen2 = _overview_numbers(pmo, CACHE, dataset_facts(SYN_DATA), ecosense_counts_24())
    gen2["labels"] = {"panel_d_real_subtitle": swaps[0][1], "note_above_e": swaps[1][1],
                      "panel_e_title": swaps[2][1], "panel_e_x_label": swaps[3][1],
                      "panel_c_baseline": [pmop.NAME_BASELINE, pmop.SUB_BASELINE],
                      "panel_d_subtitle_fit": fit}
    gen2["panels_a_b"] = stand
    gen2["full_inventory"] = args.full_inventory
    out = OUTDIR / "fig_methods_overview_numbers.json"
    out.write_text(json.dumps(gen2, indent=2) + "\n")
    print(f"wrote {_rel(out)}")
    for k in ("panel_b_title", "panel_d_synthetic", "panel_d_real"):
        print(f"  {k}: {gen2[k]}")
    return 0


# =============================================================================

def cmd_cpu(args) -> int:
    for fn in (cmd_featimp, cmd_arch, cmd_attention, cmd_modelconfigs):
        fn(args)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("featimp", cmd_featimp), ("arch", cmd_arch), ("attention", cmd_attention),
                     ("modelconfigs", cmd_modelconfigs), ("cpu", cmd_cpu)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        P2.add_out_root(p)
        if name in ("modelconfigs", "cpu"):
            p.add_argument("--manuscript", default=str(MANUSCRIPT), metavar="DIR",
                           help="manuscript sources whose tables/model_configs.tex the generated "
                                "table is checked against (default: papers/manuscript); without "
                                "that file the check is skipped")
    ov = sub.add_parser("overview", help="fig:overview (GPU for the stages cache, render, both)")
    ov.add_argument("--stage", choices=("both", "cache", "render", "compose"), default="both",
                    help="plot_methods_overview.py stage; 'compose' only redraws from the cache")
    ov.add_argument("--rebuild-cache", action="store_true")
    ov.add_argument("--only", default=None,
                    help="plot_methods_overview.py render keys to redraw (stage render or both), "
                         "e.g. cloud,cloudgrid,volumes; default all of them")
    ov.add_argument("--gpu-bus", default=GPU_BUS, help="PCI bus of the one visible card")
    ov.add_argument("--full-inventory", default=FULL_INVENTORY,
                    help="synthetic subset <version>/<subset> (or a legacy name) whose splits.json gives the "
                         "stand and sample counts of panels a and b")
    ov.set_defaults(fn=cmd_overview)
    P2.add_out_root(ov)
    args = ap.parse_args()
    P2.set_out_root(args.out_root)
    if not (args.cmd == "overview" and args.stage != "compose"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""      # these steps need no GPU; keep it so
    OUTDIR.mkdir(parents=True, exist_ok=True)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
