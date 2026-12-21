#!/usr/bin/env python
"""Architecture + hyperparameter schematics for the paper appendix.

One figure per model group (hand-crafted features, raw-point encoders, fusion).
Each figure draws the data path of the models in that group and annotates every
layer with the hyperparameters that were *actually executed*: widths, sampling
schedules, radii, fusion settings and trained parameter counts are read from the
resolved run configs and run manifests archived with each run bundle, never
hard-coded here. Only the drawing geometry is layout code.

Inputs
------
    runs/<dataset>_<exp>*/config_resolved.yaml   resolved config per run
    runs/<dataset>_<exp>*/run_manifest.json      model.n_parameters
    runs/<dataset>_<exp>b_baselines/random_forest/fit_summary.json
                                                 Random-Forest hyperparameters
    src/ml_lidar_lai/models/baselines.py         hand-crafted descriptor layout
                                                 (feature_names / *_dim)
    src/ml_lidar_lai/models/pointnet.py          PointNet layer defaults (PointNetConfig)
    src/ml_lidar_lai/models/heads.py             VerticalAttentionHead (ffn_mult default)

Outputs  (runs/summary/<dataset>_paper/)
----------------------------------------
    fig_arch_handcrafted.{pdf,png}   all points inside the prediction column -> descriptor
                                     -> Feature-MLP / Random Forest
    fig_arch_rawpoint.{pdf,png}      PointNet++ / PointNet / KPConv + shared output module
    fig_arch_fusion.{pdf,png}        PointNet++ + descriptor branch, Fusion-A/B/C

Notes
-----
Explanatory remarks belong in the paper's figure captions, not on the canvas;
the figures carry only what the boxes and their labels state.

Two facts the captions must carry, because they are easy to get wrong:
  * The normalized model frame is anisotropic (dataset.normalize_to_footprint):
    the xy unit is the 6 m context width and the z unit is the 50 m column
    height, so a neighborhood ball of radius r spans 6r m horizontally and
    50r m vertically.
  * The Random Forest fits two independent forests, one for the total and one
    multi-output forest for the profile, so the head identity total =
    sum(profile) that the neural heads enforce does not hold for it.

One style for the four architecture figures
-------------------------------------------
These three figures and fig_vertical_attention (scripts/plot_vertical_attention.py,
which draws with the primitives below) share one style, so that an element looks
the same wherever it appears:
  * Printed size: each figure is drawn at the 16 cm text width (TEXT_WIDTH_IN) and
    saved as the whole canvas, so the PDF is exactly \\linewidth wide and every font
    prints as set, as in the scatter figures: 7 pt text, 8 pt bold model names,
    10 pt bold panel letters.
  * Inputs: the input box names the points a model receives, in the manuscript's
    terms: "16,384 points of the 6 m x 6 m context window" for the point encoders,
    "all points inside the 2 m x 2 m prediction column" for the descriptor, which
    is computed before the subsample (data.dataset._compute_handcrafted).
  * Models: a box in the group color with the bold model name, as the paper writes
    it, over the trained size, then a white box with the layer settings. PointNet++
    and KPConv list their three layers in one table layout, so the shared sampling
    schedule lines up.
  * The output module (the manuscript's term, Methods 2.2.3) and the output box are
    drawn identically in every figure; the predictions are always in the blue box.
  * Bold only for model names and panel letters.
save() stops if a box text overruns its box or any text leaves the canvas,
measured with the PDF renderer.

Writes into the paper output folder and only reads the runs/<exp>/ bundles.

Run with the project env:
    python scripts/plot_model_architectures.py --dataset new_foliage_max75
"""
from __future__ import annotations

import argparse
import dataclasses
import inspect
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfFile, RendererPdf
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import yaml

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
sys.path.insert(0, str(REPO / "src"))

# experiment suffix -> display label, matching scripts/plot_paper_figures.py and
# scripts/make_table_model_configs.py so the appendix agrees with the figures.
SUFFIX_LABEL = {
    "b": "Random Forest", "d": "Feature-MLP", "": "PointNet++", "a": "PointNet",
    "c": "KPConv", "e": "Fusion-A", "f": "Fusion-B", "g": "Fusion-C",
}

# palette: reuse the model-group colors of plot_paper_figures.py
C_IN    = "#f3f0e7"   # inputs and shared data
C_HAND  = "#b6d7a8"   # hand-crafted features
C_POINT = "#9fc5e8"   # raw-point encoders
C_FUSE  = "#d9c2f0"   # fusion
C_HEAD  = "#ffe599"   # shared output module
C_OUT   = "#c9daf8"   # predictions
EDGE = "#444444"
C_NOTE = "#444444"    # trained size under a model name, table headers

# printed size and type: drawn at the text width, so fonts print as set
TEXT_WIDTH_IN = 16.0 / 2.54
FS_PANEL, FS_NAME, FS_TEXT = 10.0, 8.0, 7.0
LS = 1.3                      # line spacing of multi-line text
LW = 0.8                      # box edges, arrows and lines, pt
LINE = FS_TEXT * LS / 72      # one line of text, in
PAD_Y = 0.07                  # text block to the top and bottom box edges, in
PAD_X = 0.05                  # least distance of a box text to the side edges, in (checked)
X0 = 0.26                     # left edge of the drawing; the panel letters sit left of it
X1 = TEXT_WIDTH_IN - 0.03     # right edge of the drawing
XC = (X0 + X1) / 2
TOP = BOTTOM = 0.03           # canvas margins above and below the drawing, in
GAP = 0.14                    # arrow between two stacked boxes
GAP_BUS = 0.22                # fan-out or merge through a horizontal line
COL_GAP = 0.12                # between side-by-side boxes
COL_W = (X1 - X0 - 2 * COL_GAP) / 3    # one of three model columns
TITLE_H = 0.38                # model box: name over trained size
HEAD_W, HEAD_H = 3.12, 0.78   # output-module box, identical in every figure
OUT_W, OUT_H = 1.36, 0.46     # output box, identical in every figure


# --------------------------------------------------------------------------- #
# reading what was actually run                                               #
# --------------------------------------------------------------------------- #

def _run_dir(dataset: str, exp_token: str) -> Path:
    """Locate runs/<dataset>_<exp_token>*; the dataset name itself has underscores."""
    hits = sorted(RUNS.glob(f"{dataset}_{exp_token}*"))
    hits = [h for h in hits
            if h.is_dir() and h.name[len(dataset) + 1:].split("_")[0] == exp_token]
    if not hits:
        raise FileNotFoundError(f"no run bundle for {dataset}_{exp_token}* under {RUNS}")
    return hits[0]


def load_runs(dataset: str, exp_family: str) -> dict:
    """Return {display label: {'cfg': resolved config, 'n_par': int|None, 'dir': Path}}."""
    out = {}
    for sfx, label in SUFFIX_LABEL.items():
        if label == "Random Forest":
            continue  # not a torch model: no manifest; handled by load_rf()
        d = _run_dir(dataset, f"{exp_family}{sfx}")
        cfg = yaml.safe_load((d / "config_resolved.yaml").read_text())
        n_par = None
        man = d / "run_manifest.json"
        if man.exists():
            n_par = json.loads(man.read_text()).get("model", {}).get("n_parameters")
        out[label] = {"cfg": cfg, "n_par": n_par, "dir": d}
    return out


def load_rf(dataset: str, exp_family: str) -> dict:
    d = _run_dir(dataset, f"{exp_family}b") / "random_forest" / "fit_summary.json"
    return json.loads(d.read_text())["params"]


def descriptor_blocks(n_z: int) -> list[tuple[str, int]]:
    """The hand-crafted descriptor, as (label, width) blocks summing to n_z + 10.

    Derived from models.baselines.feature_names so the figure cannot drift from
    the vector the Random Forest and the Feature-MLP actually consume.
    """
    from ml_lidar_lai.models.baselines import feature_names, handcrafted_feature_dim
    names = feature_names(n_z)
    assert len(names) == handcrafted_feature_dim(n_z)
    groups = [
        ("point count", [n for n in names if n == "n_points"]),
        ("points per height bin", [n for n in names if n.startswith("count_z")]),
        ("height percentiles $p_{05}$, $p_{25}$, $p_{50}$, $p_{75}$, $p_{95}$",
         [n for n in names if n.startswith("z_p")]),
        ("mean and standard deviation of height",
         [n for n in names if n in ("z_mean", "z_std")]),
        ("vertical entropy of the height-bin counts",
         [n for n in names if n == "z_entropy"]),
        ("fraction of multi-return points",
         [n for n in names if n == "frac_nreturns_gt1"]),
    ]
    covered = sum(len(v) for _, v in groups)
    assert covered == len(names), f"descriptor blocks cover {covered}/{len(names)}"
    return [(lbl, len(v)) for lbl, v in groups]


def input_channels(cfg: dict, in_ch: int) -> list[str]:
    """The per-point input channels, from data.features of the resolved config."""
    f = cfg["data"]["features"]
    names, n = [], 0
    if f.get("use_xyz", True):
        names.append("normalized $x$, $y$, $z$")
        n += 3
    for key, label in (("use_number_of_returns", "number of returns"),
                       ("use_return_number", "return number")):
        if f.get(key, False):
            names.append(label)
            n += 1
    assert n == in_ch, f"data.features give {n} channels, model.in_channels {in_ch}"
    return names


def _pointnet_default(key: str):
    """A PointNet layer setting the config leaves at its PointNetConfig default."""
    from ml_lidar_lai.models.pointnet import PointNetConfig
    f = {fl.name: fl for fl in dataclasses.fields(PointNetConfig)}[key]
    return f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default


def _nsample_line(stages) -> str:
    """One line naming the neighbor count, pulled out of the per-stage lines.

    Every stage of both hierarchical encoders queries the same number of
    neighbors, so stating it once keeps the stage lines inside their column.
    Falls back to a per-stage listing if that ever stops being true.
    """
    ns = sorted({int(s["nsample"]) for s in stages})
    if len(ns) == 1:
        return f"{ns[0]} neighbors per query point"
    return "neighbors per query point: " + ", ".join(str(n) for n in ns)


def _M(n: int | None) -> str:
    return "--" if n is None else f"{n / 1e6:.2f} M"


def _widths(seq) -> str:
    return "-".join(str(int(c)) for c in seq)


# --------------------------------------------------------------------------- #
# drawing primitives, shared with scripts/plot_vertical_attention.py           #
# --------------------------------------------------------------------------- #

_MEASURE: tuple | None = None


def text_w(s: str, fontsize: float = FS_TEXT, weight: str = "normal") -> float:
    """Printed width of a text in inches, measured with the PDF renderer."""
    global _MEASURE
    if _MEASURE is None:
        f = Figure(figsize=(TEXT_WIDTH_IN, 2.0), dpi=72)
        _MEASURE = (f, RendererPdf(PdfFile(io.BytesIO()), 72, 2.0 * 72, TEXT_WIDTH_IN * 72))
    f, r = _MEASURE
    t = f.text(0, 0, s, fontsize=fontsize, fontweight=weight)
    w = t.get_window_extent(renderer=r).width / 72
    t.remove()
    return w


def h_lines(n: int) -> float:
    """Height of a box that holds n lines of FS_TEXT text."""
    return n * LINE + 2 * PAD_Y


def canvas():
    """A figure one text width wide whose axes fill it; y is in inches below the top."""
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 4.0))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, TEXT_WIDTH_IN)
    ax.axis("off")
    fig._box_texts = []
    return fig, ax


def finish(fig, ax, y_bottom: float) -> None:
    """Cut the canvas to the drawing, which ends at y_bottom."""
    h = BOTTOM - y_bottom
    fig.set_size_inches(TEXT_WIDTH_IN, h)
    ax.set_ylim(-h, 0)


def _fits(ax, t, rect) -> None:
    """Register a text that must stay inside rect (x, y, w, h); checked by save()."""
    ax.figure._box_texts.append((t, rect))


def box(ax, x, y, w, h, text, fc, fontsize=FS_TEXT, weight="normal", ls="-"):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.010,rounding_size=0.025",
        linewidth=LW, edgecolor=EDGE, facecolor=fc, linestyle=ls, zorder=2))
    if text:
        t = ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                    fontsize=fontsize, zorder=3, linespacing=LS, fontweight=weight)
        _fits(ax, t, (x, y, w, h))


def cbox(ax, xc, y_top, w, h, text, fc, **kw) -> float:
    """box() placed by its top center; returns its bottom."""
    box(ax, xc - w / 2, y_top - h, w, h, text, fc, **kw)
    return y_top - h


def arrow(ax, p, q, lw=LW):
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle="-|>", color=EDGE, linewidth=lw, mutation_scale=8,
        shrinkA=1.0, shrinkB=1.0, zorder=1, connectionstyle="arc3,rad=0"))


def bus(ax, x_src, y_src, y_bus, x_targets, y_target):
    """Fan one source out to several targets through a shared horizontal line."""
    ax.plot([x_src, x_src], [y_src, y_bus], color=EDGE, lw=LW, zorder=1)
    xs = list(x_targets) + [x_src]
    ax.plot([min(xs), max(xs)], [y_bus, y_bus], color=EDGE, lw=LW, zorder=1)
    for x in x_targets:
        arrow(ax, (x, y_bus), (x, y_target))


def merge(ax, x_sources, y_src, y_bus, x_target, y_target):
    """Join several sources into one target through a shared horizontal line."""
    for x in x_sources:
        ax.plot([x, x], [y_src, y_bus], color=EDGE, lw=LW, zorder=1)
    xs = list(x_sources) + [x_target]
    ax.plot([min(xs), max(xs)], [y_bus, y_bus], color=EDGE, lw=LW, zorder=1)
    arrow(ax, (x_target, y_bus), (x_target, y_target))


def panel(ax, y, letter):
    """Panel letter in the left margin, vertically centered on its band."""
    ax.text(0.02, y, letter, fontsize=FS_PANEL, fontweight="bold", ha="left", va="center")


def model_box(ax, xc, y_top, name, size, fc, w=COL_W) -> float:
    """Box in the group color with the bold model name over its size; returns its bottom."""
    y = y_top - TITLE_H
    box(ax, xc - w / 2, y, w, TITLE_H, "", fc)
    for dy, s, kw in ((0.07, name, dict(fontsize=FS_NAME, fontweight="bold")),
                      (-0.08, size, dict(fontsize=FS_TEXT, color=C_NOTE))):
        t = ax.text(xc, y + TITLE_H / 2 + dy, s, ha="center", va="center", zorder=3, **kw)
        _fits(ax, t, (xc - w / 2, y, w, TITLE_H))
    return y


def table_columns(tables, width: float) -> list[float]:
    """Column centers, from the left edge, for tables of equal shape set in one width.

    Each column is as wide as its widest cell over all the tables and the free
    space is shared equally between the columns, so tables placed in boxes of the
    same width line up column by column.
    """
    n = len(tables[0][0])
    cw = [max(text_w(row[j]) for rows in tables for row in rows) for j in range(n)]
    gap = (width - sum(cw)) / (n - 1)
    xs, x = [], 0.0
    for w in cw:
        xs.append(x + w / 2)
        x += w + gap
    return xs


def details(ax, xc, y_top, h, items, w=COL_W, fc="#ffffff", cols=None) -> float:
    """Box of layer settings; returns its bottom.

    items are centered lines (str) or one table (a list of rows, the first the
    header), whose column centers cols are measured from the box's inner left edge.
    """
    x = xc - w / 2
    box(ax, x, y_top - h, w, h, "", fc)
    rect = (x, y_top - h, w, h)
    rows = []
    for it in items:
        if isinstance(it, str):
            rows.append((None, it))
        else:
            rows += [(i == 0, r) for i, r in enumerate(it)]
    base = 0.35 * FS_TEXT / 72          # baseline below the line center: half a cap height
    n = len(rows)
    for i, (header, r) in enumerate(rows):
        y = y_top - h / 2 + ((n - 1) / 2 - i) * LINE - base
        if header is None:
            t = ax.text(xc, y, r, ha="center", va="baseline", fontsize=FS_TEXT, zorder=3)
            _fits(ax, t, rect)
            continue
        for s, cx in zip(r, cols):
            t = ax.text(x + 0.12 + cx, y, s, ha="center", va="baseline", fontsize=FS_TEXT,
                        zorder=3, color=C_NOTE if header else "black",
                        style="italic" if header and not s.startswith("$") else "normal")
            _fits(ax, t, rect)
    return y_top - h


def ffn_width(head: dict) -> int:
    """Feed-forward width of the output module: d_model x ffn_mult (signature default)."""
    mult = head.get("ffn_mult")
    if mult is None:
        from ml_lidar_lai.models.heads import VerticalAttentionHead
        mult = inspect.signature(VerticalAttentionHead.__init__).parameters["ffn_mult"].default
    return int(head["d_model"]) * int(mult)


def head_text(head: dict, n_z: int) -> str:
    """Text of the output-module box, from the resolved config; one text for every figure."""
    d = int(head["d_model"])
    return ("vertical-attention output module\n"
            f"linear $\\rightarrow$ column token, $d$ = {d}\n"
            f"{n_z} height-bin queries: learned + sinusoidal height encoding\n"
            f"{int(head['n_layers'])} pre-norm transformer layers, {int(head['n_heads'])} heads, "
            f"feed-forward {ffn_width(head)}\n"
            f"dropout {head['dropout']:g};  linear + softplus per height bin")


def head_box(ax, xc, y_top, head: dict, n_z: int) -> float:
    """The output-module box; returns its bottom."""
    return cbox(ax, xc, y_top, HEAD_W, HEAD_H, head_text(head, n_z), C_HEAD)


def out_text(n_z: int) -> str:
    """Text of the output box; one text for every figure."""
    return (f"vertical profile $\\hat{{\\mathbf{{p}}}} \\in \\mathbb{{R}}^{{{n_z}}}_{{\\geq 0}}$\n"
            "total LAI $\\widehat{\\mathrm{LAI}}_{\\mathrm{tot}} = \\sum_k \\hat p_k$")


def out_box(ax, xc, y_top, n_z: int) -> float:
    """The output box; returns its bottom."""
    return cbox(ax, xc, y_top, OUT_W, OUT_H, out_text(n_z), C_OUT)


def check_fit(fig) -> None:
    """Stop if a box text overruns its box or any text leaves the canvas.

    Measured with the PDF renderer, which sets the text as it prints; the Agg
    canvas lays out mathtext taller.
    """
    w_in, h_in = fig.get_size_inches()
    fig.set_dpi(72)
    r = RendererPdf(PdfFile(io.BytesIO()), 72, h_in * 72, w_in * 72)
    ax = fig.axes[0]
    to_in = ax.transData.inverted()
    bad = []
    for t, (x, y, w, h) in fig._box_texts:
        bb = t.get_window_extent(renderer=r).transformed(to_in)
        if (bb.x0 < x + PAD_X or bb.x1 > x + w - PAD_X
                or bb.y0 < y + 0.02 or bb.y1 > y + h - 0.02):
            bad.append(f"{t.get_text()!r}: x {bb.x0:.3f}-{bb.x1:.3f}, y {bb.y0:.3f}-{bb.y1:.3f} "
                       f"in box x {x:.3f}-{x + w:.3f}, y {y:.3f}-{y + h:.3f}")
    for t in ax.texts:
        bb = t.get_window_extent(renderer=r)
        if bb.x0 < 0 or bb.y0 < 0 or bb.x1 > w_in * 72 or bb.y1 > h_in * 72:
            bad.append(f"{t.get_text()!r} leaves the canvas")
    if bad:
        raise SystemExit("text does not fit:\n  " + "\n  ".join(bad))


def save(fig, outdir: Path, stem: str):
    """Check the fit, then save the whole canvas: the PDF is exactly the text width."""
    check_fit(fig)
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"{stem}.{ext}", dpi=300 if ext == "png" else 72)
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"wrote {outdir / stem}.pdf / .png  ({w * 2.54:.2f} cm x {h * 2.54:.2f} cm)")


# --------------------------------------------------------------------------- #
# figure 1: hand-crafted features                                             #
# --------------------------------------------------------------------------- #

def fig_handcrafted(runs: dict, rf: dict, n_z: int, footprint_m: float, outdir: Path):
    mlp = runs["Feature-MLP"]["cfg"]["model"]
    blocks = descriptor_blocks(n_z)
    dim = sum(w for _, w in blocks)
    fp = f"{footprint_m:g} m × {footprint_m:g} m"
    x_mlp = X0 + 1.65                # the Feature-MLP, over the output-module box
    x_rf = X1 - 1.30                 # the Random Forest, two forests side by side

    fig, ax = canvas()

    # --- a: all points of the prediction column and their descriptor ---------
    # the two point-count blocks share a line, so the figure fits one page with
    # fig_vertical_attention
    (l_n, w_n), (l_bins, w_bins), *rest = blocks
    assert (l_n, l_bins) == ("point count", "points per height bin"), blocks[:2]
    lines = ([f"hand-crafted descriptor of {dim} values",
              f"point count, total ({w_n}) and per height bin ({w_bins})"]
             + [f"{lbl}  ({w})" for lbl, w in rest])
    h_d = h_lines(len(lines))
    w_in, w_d = 1.75, 2.40
    x_d = X0 + w_in + 0.30
    y_mid = -TOP - h_d / 2
    box(ax, x_d, -TOP - h_d, w_d, h_d, "\n".join(lines), C_HAND)
    h_i = h_lines(3)
    box(ax, X0, y_mid - h_i / 2, w_in, h_i,
        f"all points inside the\n{fp} prediction column\nheights in meters above ground", C_IN)
    arrow(ax, (X0 + w_in, y_mid), (x_d, y_mid))
    panel(ax, y_mid, "a")
    y = -TOP - h_d
    bus(ax, x_d + w_d / 2, y, y - 0.12, [x_mlp, x_rf], y - GAP_BUS)

    # --- b: the two learning algorithms ---------------------------------------
    y_b = y - GAP_BUS
    y = model_box(ax, x_rf, y_b, "Random Forest",
                  f"2 forests of {int(rf['n_estimators'])} trees", C_HAND)
    model_box(ax, x_mlp, y_b, "Feature-MLP", f"{_M(runs['Feature-MLP']['n_par'])} parameters",
              C_HAND)
    for x in (x_rf, x_mlp):
        arrow(ax, (x, y), (x, y - GAP))
    y -= GAP
    h_det = h_lines(2)
    depth = "unlimited depth" if rf.get("max_depth") is None else f"depth {rf['max_depth']}"
    details(ax, x_rf, y, h_det, [f"minimum {int(rf['min_samples_leaf'])} samples per leaf",
                                 f"{depth}, seed {int(rf['random_state'])}"])
    y = details(ax, x_mlp, y, h_det, [f"input BatchNorm, MLP {_widths(mlp['hidden'])}",
                                      "(Linear + BatchNorm + ReLU)"])
    arrow(ax, (x_mlp, y), (x_mlp, y - GAP))
    y_head = y - GAP
    y_out = head_box(ax, x_mlp, y_head, mlp["head"], n_z) - GAP
    arrow(ax, (x_mlp, y_out + GAP), (x_mlp, y_out))
    y_end = out_box(ax, x_mlp, y_out, n_z)

    # the two forests sit level with the output module, their predictions with its output
    w_f = (2 * 1.30 - COL_GAP) / 2
    xf = [x_rf - (w_f + COL_GAP) / 2, x_rf + (w_f + COL_GAP) / 2]
    h_f = h_lines(2)
    y_f = y_head - (HEAD_H - h_f) / 2
    bus(ax, x_rf, y, y - 0.10, xf, y_f)
    for x, text in zip(xf, ("forest 1\n1 output", f"forest 2\n{n_z} outputs")):
        cbox(ax, x, y_f, w_f, h_f, text, C_HAND)
        arrow(ax, (x, y_f - h_f), (x, y_out))
    cbox(ax, xf[0], y_out, w_f, OUT_H,
         "total LAI\n$\\widehat{\\mathrm{LAI}}_{\\mathrm{tot}}$", C_OUT)
    cbox(ax, xf[1], y_out, w_f, OUT_H,
         f"vertical profile\n$\\hat{{\\mathbf{{p}}}} \\in \\mathbb{{R}}^{{{n_z}}}_{{\\geq 0}}$",
         C_OUT)
    panel(ax, (y_b + y_end) / 2, "b")

    finish(fig, ax, y_end)
    save(fig, outdir, "fig_arch_handcrafted")


# --------------------------------------------------------------------------- #
# figure 2: raw-point encoders                                                #
# --------------------------------------------------------------------------- #

def fig_rawpoint(runs: dict, n_z: int, k_points: int, in_ch: int, context_m: float,
                 channels: list[str], outdir: Path):
    pn = runs["PointNet"]["cfg"]["model"]
    p2 = runs["PointNet++"]["cfg"]["model"]
    kp = runs["KPConv"]["cfg"]["model"]
    cx = [X0 + COL_W / 2 + i * (COL_W + COL_GAP) for i in range(3)]

    fig, ax = canvas()

    # --- a: shared input ---------------------------------------------------
    h = h_lines(3)
    y = cbox(ax, XC, -TOP, 3.40, h,
             f"{k_points:,} points of the {context_m:g} m × {context_m:g} m context window\n"
             f"channels: {'; '.join(channels)}\n"
             "+ validity mask marking zero-padded slots", C_IN)
    panel(ax, -TOP - h / 2, "a")
    bus(ax, XC, y, y - 0.12, cx, y - GAP_BUS)

    # --- b: three encoders -------------------------------------------------
    y_b = y - GAP_BUS
    pn_items = []
    if pn.get("use_input_tnet", _pointnet_default("use_input_tnet")):
        pn_items.append("input T-Net (3 × 3 transform)")
    pn_items.append("shared MLP " + _widths(pn.get("feat_mlp1", _pointnet_default("feat_mlp1"))))
    if pn.get("use_feature_tnet", _pointnet_default("use_feature_tnet")):
        pn_items.append("feature T-Net")
    pn_items += ["shared MLP " + _widths(pn.get("feat_mlp2", _pointnet_default("feat_mlp2"))),
                 "1 × 1 convolutions per point,", "no local neighborhoods"]
    # PointNet++ and KPConv list their layers in one column layout, so the shared
    # sampling schedule (FPS centroids, radius) lines up between the two boxes
    p2_tab = [["", "FPS", "$r$", "shared MLP"]] + [
        [f"layer {i + 1}", f"{int(l['npoint'])}", f"{l['radius']:g}", _widths(l["mlp"])]
        for i, l in enumerate(p2["sa_layers"])]
    kp_tab = [["", "FPS", "$r$", "channels"]] + [
        [f"layer {i + 1}", f"{int(s['npoint'])}", f"{s['radius']:g}", f"{int(s['out_channels'])}"]
        for i, s in enumerate(kp["stages"])]
    cols = table_columns([p2_tab, kp_tab], COL_W - 0.24)
    # columns in the paper's model order
    bodies = [
        ("PointNet++", p2, ["single-scale grouping (SSG)", p2_tab, _nsample_line(p2["sa_layers"])]),
        ("PointNet", pn, pn_items),
        ("KPConv", kp,
         [f"stem: linear {in_ch} $\\rightarrow$ {int(kp['stages'][0]['out_channels'])}", kp_tab,
          _nsample_line(kp["stages"]), f"{int(kp['n_kernel_points'])} rigid kernel points",
          f"kernel radius {kp['kp_radius_factor']:g}$\\,r$,  "
          f"$\\sigma$ = {kp['sigma_factor']:g}$\\,r$"]),
    ]
    n_lines = max(sum(1 if isinstance(it, str) else len(it) for it in items)
                  for _, _, items in bodies)
    for xc, (name, cfg, items) in zip(cx, bodies):
        y = model_box(ax, xc, y_b, name, f"{_M(runs[name]['n_par'])} parameters", C_POINT)
        arrow(ax, (xc, y), (xc, y - GAP))
        y = details(ax, xc, y - GAP, h_lines(n_lines), items, cols=cols)
        arrow(ax, (xc, y), (xc, y - GAP))
        y = cbox(ax, xc, y - GAP, COL_W, h_lines(2),
                 f"masked global max-pool\nMLP {_widths(cfg['global_mlp'])}", C_POINT)
    panel(ax, (y_b + y) / 2, "b")

    # --- c: shared output module -------------------------------------------
    merge(ax, cx, y, y - 0.12, XC, y - GAP_BUS)
    y = head_box(ax, XC, y - GAP_BUS, p2["head"], n_z)
    panel(ax, y + HEAD_H / 2, "c")
    arrow(ax, (XC, y), (XC, y - GAP))
    y = out_box(ax, XC, y - GAP, n_z)

    finish(fig, ax, y)
    save(fig, outdir, "fig_arch_rawpoint")


# --------------------------------------------------------------------------- #
# figure 3: fusion                                                            #
# --------------------------------------------------------------------------- #

def fig_fusion(runs: dict, n_z: int, k_points: int, in_ch: int, context_m: float,
               footprint_m: float, dim: int, outdir: Path):
    variants = ["Fusion-A", "Fusion-B", "Fusion-C"]
    cfgs = {v: runs[v]["cfg"]["model"] for v in variants}
    ref = cfgs["Fusion-B"]          # the fully featured variant, for the diagram
    hmlp = list(ref.get("handcrafted_mlp") or [64, 64])
    w = 2.70
    cl, cr = X0 + w / 2, X1 - w / 2
    cm = (cl + cr) / 2

    fig, ax = canvas()

    # --- a: the two branches and their fusion ----------------------------------
    h_in = h_lines(2)
    cbox(ax, cl, -TOP, w, h_in,
         f"{k_points:,} points of the {context_m:g} m × {context_m:g} m context window\n"
         f"{in_ch} channels + validity mask", C_IN)
    y = cbox(ax, cr, -TOP, w, h_in,
             f"all points inside the {footprint_m:g} m × {footprint_m:g} m prediction column\n"
             "heights in meters above ground", C_IN)
    for c in (cl, cr):
        arrow(ax, (c, y), (c, y - GAP))
    y -= GAP
    h_desc, h_branch = h_lines(1), h_lines(3)
    h_enc = h_desc + GAP + h_branch
    sa = ref["sa_layers"]
    cbox(ax, cl, y, w, h_enc,
         "PointNet++ encoder\n"
         "FPS " + " / ".join(str(int(l["npoint"])) for l in sa)
         + ",  $r$ = " + " / ".join(f"{l['radius']:g}" for l in sa)
         + f"\nmasked global max-pool, MLP {_widths(ref['global_mlp'])}", C_POINT)
    yd = cbox(ax, cr, y, w, h_desc, f"hand-crafted descriptor of {dim} values", C_HAND)
    arrow(ax, (cr, yd), (cr, yd - GAP))
    cbox(ax, cr, yd - GAP, w, h_branch,
         f"descriptor branch\ninput BatchNorm, MLP {_widths(hmlp)}\n(Linear + BatchNorm + ReLU)",
         C_HAND)
    y -= h_enc
    for c in (cl, cr):
        arrow(ax, (c, y), (c, y - GAP))
    y -= GAP
    h_opt = h_lines(4)
    cbox(ax, cl, y, w, h_opt,
         f"linear projection $\\rightarrow$ {int(ref['fuse_point_proj'])}\nLayerNorm\n"
         "modality dropout: zero the whole\npoint branch with probability $p$",
         C_FUSE, ls="--")
    cbox(ax, cr, y, w, h_opt,
         "LayerNorm\nauxiliary output module on this\nbranch alone, loss weight $\\lambda$",
         C_FUSE, ls="--")
    ax.text(cm, y - h_opt / 2, "optional\n(B, C)", fontsize=FS_TEXT, ha="center", va="center",
            style="italic", color=C_NOTE, linespacing=LS)
    y -= h_opt
    merge(ax, [cl, cr], y, y - 0.12, cm, y - GAP_BUS)
    y = cbox(ax, cm, y - GAP_BUS, 2.10, h_lines(1), "concatenate the two branch features",
             C_FUSE)
    arrow(ax, (cm, y), (cm, y - GAP))
    y = head_box(ax, cm, y - GAP, ref["head"], n_z)
    arrow(ax, (cm, y), (cm, y - GAP))
    y = out_box(ax, cm, y - GAP, n_z)
    panel(ax, (-TOP + y) / 2, "a")

    # --- b: the three configurations ---------------------------------------
    rows = [
        ("point projection",
         lambda c: str(int(c["fuse_point_proj"])) if int(c.get("fuse_point_proj", 0)) else "none"),
        ("LayerNorm on both branches", lambda c: "yes" if c.get("fuse_normalize") else "no"),
        ("point-branch dropout $p$", lambda c: f"{c.get('fuse_point_dropout', 0.0):g}"),
        ("auxiliary loss weight $\\lambda$",
         lambda c: f"{c['fuse_aux_weight']:g}" if c.get("fuse_aux_head") else "none"),
        ("trained parameters", None),
    ]
    xs = [X0 + 2.30 + j * 0.95 for j in range(len(variants))]
    dy = 0.17
    y_top = y - 0.24
    base = 0.35 * FS_TEXT / 72
    for x, v in zip(xs, variants):
        ax.text(x, y_top - 0.08, v, fontsize=FS_NAME, ha="center", va="center",
                fontweight="bold")
    y_rule = y_top - 0.19
    ax.plot([X0, xs[-1] + 0.45], [y_rule, y_rule], color=EDGE, lw=0.6)
    for i, (lbl, fn) in enumerate(rows):
        yr = y_rule - 0.14 - i * dy - base
        ax.text(X0, yr, lbl, fontsize=FS_TEXT, ha="left", va="baseline")
        for x, v in zip(xs, variants):
            val = _M(runs[v]["n_par"]) if fn is None else fn(cfgs[v])
            ax.text(x, yr, val, fontsize=FS_TEXT, ha="center", va="baseline")
    y_end = y_rule - 0.14 - (len(rows) - 1) * dy - 0.08
    panel(ax, (y_top + y_end) / 2, "b")

    finish(fig, ax, y_end)
    save(fig, outdir, "fig_arch_fusion")


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="new_foliage_max75",
                    help="run-bundle prefix, e.g. new_foliage_max75")
    ap.add_argument("--exp-family", default="exp13",
                    help="experiment family within the dataset, e.g. exp13")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    outdir = Path(args.outdir) if args.outdir else RUNS / "summary" / f"{args.dataset}_paper"
    runs = load_runs(args.dataset, args.exp_family)
    rf = load_rf(args.dataset, args.exp_family)

    # geometry constants, read from the reference run rather than hard-coded
    ref = runs["PointNet++"]["cfg"]
    n_z = int(ref["samples"]["max_height_m"] / ref["samples"]["prediction_size_z"])
    k_points = int(ref["data"]["n_points_per_sample"])
    in_ch = int(ref["model"]["in_channels"])
    footprint_m = float(ref["samples"]["prediction_size_xy"])
    context_m = float(ref["samples"]["context_size_xy"])
    channels = input_channels(ref, in_ch)
    dim = sum(w for _, w in descriptor_blocks(n_z))
    assert n_z == int(rf["n_z"]), f"n_z mismatch: config {n_z} vs RF {rf['n_z']}"

    fig_handcrafted(runs, rf, n_z, footprint_m, outdir)
    fig_rawpoint(runs, n_z, k_points, in_ch, context_m, channels, outdir)
    fig_fusion(runs, n_z, k_points, in_ch, context_m, footprint_m, dim, outdir)


if __name__ == "__main__":
    main()
