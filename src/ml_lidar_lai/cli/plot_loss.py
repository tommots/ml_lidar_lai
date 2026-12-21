"""CLI: plot training/validation loss curves from a run's ``history.json``.

Reads ``runs/<exp>/history.json`` written by the training loop and emits a
multi-panel PNG showing:

    * total training loss and its profile / total components,
    * validation total-LAI MAE and validation profile-LAI MAE,
    * learning-rate schedule,
    * per-epoch wall time.

Usage::

    ml-lidar-lai-plot-loss --run runs/<exp>
    ml-lidar-lai-plot-loss --history runs/<exp>/history.json --out my_plots/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ..utils.io import ensure_dir
from ..utils.logging_utils import get_logger, setup_logging

_log = get_logger(__name__)


def plot_loss_curves(history: list[dict], out_dir: Path,
                     *, exp_name: str | None = None) -> Path:
    """Render the multi-panel loss/metric/LR/wall-time figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not history:
        raise ValueError("history is empty; nothing to plot")

    epoch = np.asarray([h["epoch"] for h in history])
    train_loss = np.asarray([h["train_loss"] for h in history])
    train_lp = np.asarray([h.get("train_loss_profile", np.nan) for h in history])
    train_lt = np.asarray([h.get("train_loss_total", np.nan) for h in history])
    val_tot_mae = np.asarray([h["val_total"]["mae"] for h in history])
    val_tot_r2 = np.asarray([h["val_total"].get("r2", np.nan) for h in history])
    val_prof_mae = np.asarray([h.get("val_profile_overall", {}).get("mae", np.nan) for h in history])
    lr = np.asarray([h.get("lr", np.nan) for h in history])
    wall = np.asarray([h.get("wall_s", np.nan) for h in history])

    ensure_dir(out_dir)
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))

    ax = axs[0, 0]
    ax.plot(epoch, train_loss, "C0-", lw=2, label="train total")
    ax.plot(epoch, train_lp,   "C1--", lw=1.2, label="train profile term")
    ax.plot(epoch, train_lt,   "C2--", lw=1.2, label="train total term")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss")
    ax.set_title("Training loss components")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax = axs[0, 1]
    ax.plot(epoch, val_tot_mae,  "C3-",  lw=2, label="val total MAE")
    ax.plot(epoch, val_prof_mae, "C4--", lw=1.5, label="val profile MAE")
    ax.set_xlabel("epoch"); ax.set_ylabel("MAE (LAI)")
    ax.set_title("Validation MAE")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper right")
    if np.isfinite(val_tot_r2).any():
        ax2 = ax.twinx()
        ax2.plot(epoch, val_tot_r2, "C5:", lw=1, label="val total R²")
        ax2.set_ylabel("R²", color="C5")
        ax2.tick_params(axis="y", labelcolor="C5")

    ax = axs[1, 0]
    ax.plot(epoch, lr, "C6-", lw=2)
    ax.set_xlabel("epoch"); ax.set_ylabel("learning rate")
    ax.set_title("LR schedule")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")

    ax = axs[1, 1]
    ax.plot(epoch, wall, "C7-", lw=2, label="per-epoch")
    if wall.size >= 2:
        cum = np.cumsum(np.where(np.isfinite(wall), wall, 0.0)) / 60.0
        ax2 = ax.twinx()
        ax2.plot(epoch, cum, "C8--", lw=1, label="cumulative (min)")
        ax2.set_ylabel("cumulative minutes", color="C8")
        ax2.tick_params(axis="y", labelcolor="C8")
    ax.set_xlabel("epoch"); ax.set_ylabel("seconds / epoch")
    ax.set_title("Wall time")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("Training history", fontsize=12)
    fig.tight_layout()
    if exp_name:
        # Top-of-figure header with the experiment name (above suptitle).
        fig.text(
            0.5, 1.005, exp_name,
            ha="center", va="bottom",
            fontsize=11, fontweight="bold",
            transform=fig.transFigure,
        )
    out_path = out_dir / "loss_curves.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot training/validation loss curves from history.json.",
    )
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--run", type=str, default=None,
                     help="Run directory containing history.json (e.g. runs/exp01).")
    grp.add_argument("--history", type=str, default=None,
                     help="Direct path to history.json (alternative to --run).")
    parser.add_argument("--out", type=str, default=None,
                        help="Output directory for the figure (default: same as the run dir).")
    args = parser.parse_args()

    setup_logging(log_dir=None, log_file="run.log", level="INFO")

    if args.run is not None:
        run_dir = Path(args.run)
        history_path = run_dir / "history.json"
        out_dir = Path(args.out) if args.out else run_dir
        exp_name = run_dir.name
    else:
        history_path = Path(args.history)
        out_dir = Path(args.out) if args.out else history_path.parent
        exp_name = history_path.parent.name

    if not history_path.is_file():
        _log.error("history file not found: %s", history_path)
        return 2
    history = json.loads(history_path.read_text())
    out_path = plot_loss_curves(history, out_dir, exp_name=exp_name)
    _log.info("wrote %s (%d epochs)", out_path, len(history))
    return 0


if __name__ == "__main__":
    sys.exit(main())
