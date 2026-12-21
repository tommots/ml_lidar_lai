#!/usr/bin/env python
"""Schematic of the vertical-attention output module, for the paper appendix.

All seven neural models (Feature-MLP, PointNet, PointNet++, KPConv and the three
fused models) end in the same output module, models.heads.VerticalAttentionHead.
The architecture figures of scripts/plot_model_architectures.py list its
hyperparameters as text; this figure draws how it works:

    encoder feature vector --linear--> column token
    one query token per height bin  (learned embedding + sinusoidal height code)
    [column token, query tokens] --> transformer encoder (self-attention + FFN)
    each updated query --linear + softplus--> partial LAI of its bin;  total = sum

Every number on the canvas is read, not typed: the head settings (d_model,
n_heads, n_layers, ffn_mult) and the number and size of the height bins from the
resolved run configs, the width of each encoder's feature vector from the same
configs (for a fused model the point feature, projected if configured, plus the
descriptor branch: models.pointnet2), and the ffn_mult default from the
VerticalAttentionHead signature. The script asserts that the seven neural models
share one head configuration. Only the layout is code. Explanations belong in
the figure caption, not on the canvas, as for the other architecture figures.

Style: drawn with the primitives, palette, type sizes and printed width of
scripts/plot_model_architectures.py (see "One style for the four architecture
figures" there), so the figure prints at the 16 cm text width with the fonts as
set, and its output box is the one of the other three figures. The
encoder-feature box lists the raw-point encoders, the Feature-MLP and the fused
models, whose concatenated feature enters the same module (fig_arch_fusion).

Inputs
------
    runs/<dataset>_<exp>{,a,c,d,e,f,g}*/config_resolved.yaml
    src/dl_lidar_lai/models/heads.py     VerticalAttentionHead (ffn_mult default)

Outputs
-------
    <outdir>/fig_vertical_attention.{pdf,png}

Imports the drawing primitives and palette of scripts/plot_model_architectures.py
so the figure matches the other architecture figures.

Run with the project env:
    python scripts/plot_vertical_attention.py --dataset new_foliage_max75 \
        --exp-family exp16 --outdir runs/summary/exp14_17/new_foliage_max75_paper
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Circle
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_model_architectures as pma  # noqa: E402  (primitives, palette, sizes, _run_dir)

REPO = pma.REPO
RUNS = pma.RUNS
sys.path.insert(0, str(REPO / "src"))

NEURAL = {"": "PointNet++", "a": "PointNet", "c": "KPConv", "d": "Feature-MLP",
          "e": "Fusion-A", "f": "Fusion-B", "g": "Fusion-C"}
# encoder families as the input box names them, in this order, the paper's model order
FAMILIES = {"Feature-MLP": ("Feature-MLP",),
            "raw-point encoders": ("PointNet++", "PointNet", "KPConv"),
            "fused models": ("Fusion-A", "Fusion-B", "Fusion-C")}
C_TOKEN = "#ffffff"     # column token
C_QUERY = pma.C_HEAD    # height-bin queries
C_BAND = "#fff2cc"      # transformer
C_OUT = pma.C_OUT       # predictions
EDGE = pma.EDGE


def _feature_width(m: dict) -> int:
    """Width of the feature vector a model hands to its output module."""
    if m["name"] == "feature_mlp":
        return int(m["hidden"][-1])
    point = int(m["global_mlp"][-1])
    if not m.get("fuse_handcrafted"):
        return point
    if int(m.get("fuse_point_proj", 0)) > 0:
        point = int(m["fuse_point_proj"])
    return point + int((m.get("handcrafted_mlp") or [64, 64])[-1])   # pointnet2 default


def load(dataset: str, exp_family: str) -> dict:
    """Head settings, bin geometry and feature-vector widths from the resolved configs."""
    heads, widths, geo = {}, {}, set()
    for sfx, label in NEURAL.items():
        cfg = yaml.safe_load((pma._run_dir(dataset, f"{exp_family}{sfx}")
                              / "config_resolved.yaml").read_text())
        m = cfg["model"]
        head = dict(m["head"])
        if head.get("name") != "vertical_attention":
            raise SystemExit(f"{label}: output module is {head.get('name')!r}, "
                             "not vertical_attention")
        heads[label] = {k: head.get(k) for k in ("d_model", "n_heads", "n_layers", "ffn_mult")}
        widths[label] = _feature_width(m)
        s = cfg["samples"]
        geo.add((float(s["max_height_m"]), float(s["prediction_size_z"])))
    if len({tuple(sorted(h.items())) for h in heads.values()}) != 1:
        raise SystemExit(f"the neural models do not share one head configuration: {heads}")
    if len(geo) != 1:
        raise SystemExit(f"the neural models disagree on the height bins: {geo}")
    head = next(iter(heads.values()))
    max_h, dz = geo.pop()
    return {"head": head, "widths": widths, "n_z": int(round(max_h / dz)), "dz": dz}


def _bin(k: int, dz: float) -> str:
    """Height range of bin k (1-based), in meters."""
    return f"{(k - 1) * dz:g}–{k * dz:g} m"


def figure(info: dict, outdir: Path) -> None:
    head, n_z, dz = info["head"], info["n_z"], info["dz"]
    d, nh, nl = int(head["d_model"]), int(head["n_heads"]), int(head["n_layers"])
    ffn = pma.ffn_width(head)

    fig, ax = pma.canvas()

    # rows: the column token on top, then the queries ordered by height
    y_col = -0.45
    rows = [(n_z, y_col - 0.39), (n_z - 1, y_col - 0.76), (None, y_col - 1.10),
            (2, y_col - 1.44), (1, y_col - 1.81)]
    h = 0.26                            # token boxes
    x_in, w_in = 0.02, 1.46             # encoder feature vector
    x_tok, w_tok = 1.98, 0.78           # token boxes
    x_l, x_r = 2.98, 3.90               # transformer input / output nodes
    x_out, w_out = 4.16, 0.36           # partial-LAI boxes
    x_res = pma.X1 - pma.OUT_W          # output box

    # --- encoder feature vector -> column token --------------------------------
    lines = ["encoder feature vector"] + [
        f"{fam}: " + " or ".join(f"{w:,}" for w in sorted({info["widths"][m] for m in members},
                                                           reverse=True))
        for fam, members in FAMILIES.items()]
    h_in = pma.h_lines(len(lines))
    pma.box(ax, x_in, y_col - h_in / 2, w_in, h_in, "\n".join(lines), pma.C_IN)
    pma.arrow(ax, (x_in + w_in, y_col), (x_tok, y_col))
    ax.text((x_in + w_in + x_tok) / 2, y_col + 0.04, f"linear\n$d$ = {d}", fontsize=pma.FS_TEXT,
            ha="center", va="bottom", linespacing=1.15)
    pma.box(ax, x_tok, y_col - h / 2, w_tok, h, "column token", C_TOKEN)

    # --- height-bin queries -----------------------------------------------------
    for k, y in rows:
        if k is None:
            for x in (x_tok + w_tok / 2, x_l, x_r, x_out + w_out / 2):
                ax.text(x, y, "$\\vdots$", fontsize=pma.FS_TEXT + 2, ha="center", va="center")
            continue
        pma.box(ax, x_tok, y - h / 2, w_tok, h, f"$q_{{{k}}}$   {_bin(k, dz)}", C_QUERY)
    y_top, y_bot = rows[0][1] + h / 2, rows[-1][1] - h / 2
    xb = x_tok - 0.08
    ax.plot([xb, xb - 0.05, xb - 0.05, xb], [y_top, y_top, y_bot, y_bot],
            color=EDGE, lw=pma.LW)
    ax.text(xb - 0.10, (y_top + y_bot) / 2,
            f"{n_z} height-bin queries\nlearned embedding\n+ sinusoidal height\nencoding",
            fontsize=pma.FS_TEXT, ha="right", va="center", linespacing=pma.LS)

    # --- transformer --------------------------------------------------------------
    band_top, band_bot = y_col + h / 2 + 0.27, y_bot - 0.48
    pma.box(ax, x_l - 0.18, band_bot, (x_r - x_l) + 0.36, band_top - band_bot, "", C_BAND)
    ax.patches[-1].set_zorder(0)   # behind the arrows and attention lines
    ax.text((x_l + x_r) / 2, band_top - 0.14, f"transformer, {nl} layers",
            fontsize=pma.FS_TEXT, ha="center", va="center")
    ax.text((x_l + x_r) / 2, band_bot + 0.24,
            f"per layer:\nself-attention ({nh} heads)\n+ feed-forward ({ffn})",
            fontsize=pma.FS_TEXT, ha="center", va="center", linespacing=pma.LS)

    ys = [y_col] + [y for k, y in rows if k is not None]
    for y in ys:
        fc = C_TOKEN if y == y_col else C_QUERY
        for x in (x_l, x_r):
            ax.add_patch(Circle((x, y), 0.05, facecolor=fc, edgecolor=EDGE,
                                linewidth=pma.LW, zorder=3))
    # attention into one output token, drawn for q_2
    y_q2 = dict(rows)[2]
    for y in ys:
        ax.plot([x_l + 0.05, x_r - 0.05], [y, y_q2], color="#7f6000",
                lw=0.8, alpha=0.85, zorder=2)

    # --- arrows across the band ----------------------------------------------------
    for y in ys:
        pma.arrow(ax, (x_tok + w_tok, y), (x_l - 0.055, y))
    for k, y in rows:
        if k is not None:
            pma.arrow(ax, (x_r + 0.055, y), (x_out, y))

    # --- partial LAI per bin and the output box ----------------------------------
    ax.text(x_out + w_out / 2, y_col, "linear +\nsoftplus", fontsize=pma.FS_TEXT,
            ha="center", va="center", linespacing=pma.LS)
    for k, y in rows:
        if k is not None:
            pma.box(ax, x_out, y - h / 2, w_out, h, f"$\\hat p_{{{k}}}$", C_OUT)
    xs = x_out + w_out + 0.06
    ax.plot([xs, xs + 0.05, xs + 0.05, xs], [y_top, y_top, y_bot, y_bot],
            color=EDGE, lw=pma.LW)
    y_mid = (y_top + y_bot) / 2
    pma.arrow(ax, (xs + 0.05, y_mid), (x_res, y_mid))
    pma.box(ax, x_res, y_mid - pma.OUT_H / 2, pma.OUT_W, pma.OUT_H, pma.out_text(n_z), C_OUT)

    pma.finish(fig, ax, band_bot - 0.01)
    pma.save(fig, outdir, "fig_vertical_attention")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="new_foliage_max75")
    ap.add_argument("--exp-family", default="exp16")
    ap.add_argument("--outdir", default=None,
                    help="default: runs/summary/exp14_17/<dataset>_paper/")
    args = ap.parse_args()
    outdir = (Path(args.outdir) if args.outdir
              else RUNS / "summary" / "exp14_17" / f"{args.dataset}_paper")
    info = load(args.dataset, args.exp_family)
    print("head:", info["head"], "| widths:", info["widths"], "| n_z:", info["n_z"])
    figure(info, outdir)


if __name__ == "__main__":
    main()
