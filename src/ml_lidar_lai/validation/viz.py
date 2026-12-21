"""Diagnostic multi-view plots for the (LT, date) cubes.

Each plot shows three orthographic projections (xy top, xz side, yz side)
plus a vertical density histogram, making it easy to verify visually that
the ground-cut stage actually removed the floor returns. Points are
colored by height (viridis) and randomly subsampled to
``max_points_plotted`` for speed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from ..utils.io import ensure_dir
from ..utils.logging_utils import get_logger

_log = get_logger(__name__)


def _subsample(xyz: np.ndarray, n_max: int, rng: np.random.Generator) -> np.ndarray:
    if xyz.shape[0] <= n_max:
        return xyz
    sel = rng.choice(xyz.shape[0], size=n_max, replace=False)
    return xyz[sel]


def plot_cube_views(
    cube_npz_path: Path,
    out_path: Path,
    *,
    max_points_plotted: int = 50_000,
    max_height_m: Optional[float] = None,
    cube_extent_m: Optional[float] = None,
    title_suffix: str = "",
) -> None:
    """Render 4-panel diagnostic figure for one cube NPZ."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(cube_npz_path, allow_pickle=False) as d:
        xyz = d["points_xyz"].astype(np.float32)
        lt = str(d["lt"]) if "lt" in d.files else cube_npz_path.stem
        date = str(d["date"]) if "date" in d.files else ""
        ext = float(d["cube_extent_m"]) if "cube_extent_m" in d.files else (cube_extent_m or 10.0)
        h_max = float(d["max_height_m"]) if "max_height_m" in d.files else (max_height_m or 50.0)
        cut = float(d["ground_cut_m"]) if "ground_cut_m" in d.files else 0.0

    rng = np.random.default_rng(0)
    n_total = int(xyz.shape[0])
    if n_total == 0:
        _log.warning("[%s] empty cube — skipping plot", cube_npz_path.name)
        return
    xyz_p = _subsample(xyz, max_points_plotted, rng)

    fig = plt.figure(figsize=(13, 10))
    suptitle = f"{lt}  {date}  (n={n_total:,}, cut={cut:g} m){title_suffix}"
    fig.suptitle(suptitle, fontsize=11)

    half = ext / 2.0

    # ---- (1) top-down xy ----------------------------------------------------
    ax1 = fig.add_subplot(2, 2, 1)
    sc1 = ax1.scatter(xyz_p[:, 0], xyz_p[:, 1], c=xyz_p[:, 2],
                      s=2, cmap="viridis", vmin=0, vmax=h_max)
    ax1.set_xlim(-half, half); ax1.set_ylim(-half, half)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("x [m] (LT-local)"); ax1.set_ylabel("y [m] (LT-local)")
    ax1.set_title("Top view (xy)")
    ax1.axhline(0, color="r", lw=0.5, alpha=0.5)
    ax1.axvline(0, color="r", lw=0.5, alpha=0.5)
    fig.colorbar(sc1, ax=ax1, fraction=0.046, pad=0.04, label="z [m]")

    # ---- (2) side view xz ---------------------------------------------------
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.scatter(xyz_p[:, 0], xyz_p[:, 2], c=xyz_p[:, 2],
                s=2, cmap="viridis", vmin=0, vmax=h_max)
    ax2.axhline(0, color="brown", lw=0.8, label="z = 0 (cube floor)")
    if cut > 0:
        ax2.axhline(cut, color="orange", lw=0.6, ls=":", label=f"ground cut z={cut:.1f} m")
    ax2.set_xlim(-half, half); ax2.set_ylim(0, h_max)
    ax2.set_xlabel("x [m]"); ax2.set_ylabel("z [m]")
    ax2.set_title("Side view (xz)")
    ax2.legend(loc="upper right", fontsize=7)

    # ---- (3) side view yz ---------------------------------------------------
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.scatter(xyz_p[:, 1], xyz_p[:, 2], c=xyz_p[:, 2],
                s=2, cmap="viridis", vmin=0, vmax=h_max)
    ax3.axhline(0, color="brown", lw=0.8, label="z = 0 (cube floor)")
    ax3.set_xlim(-half, half); ax3.set_ylim(0, h_max)
    ax3.set_xlabel("y [m]"); ax3.set_ylabel("z [m]")
    ax3.set_title("Side view (yz)")
    ax3.legend(loc="upper right", fontsize=7)

    # ---- (4) z histogram ----------------------------------------------------
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.hist(xyz[:, 2], bins=int(max(20, h_max)), color="steelblue",
             edgecolor="white", orientation="horizontal")
    ax4.set_ylim(0, h_max)
    ax4.set_xlabel("count"); ax4.set_ylabel("z [m]")
    ax4.set_title(f"Vertical density (n_total={n_total:,})")
    ax4.axhline(0, color="brown", lw=0.8)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _plot_one(job: tuple) -> int:  # pragma: no cover - runs in a worker
    """Module-level so a spawned process pool can pickle it."""
    src, dst, max_points_plotted, title_suffix = job
    plot_cube_views(
        Path(src), Path(dst),
        max_points_plotted=max_points_plotted,
        title_suffix=title_suffix,
    )
    return 1


def plot_directory(
    cubes_dir: Path,
    out_dir: Path,
    *,
    max_points_plotted: int = 50_000,
    title_suffix: str = "",
    litter_traps: Optional[Iterable[str]] = None,
    dates: Optional[Iterable[str]] = None,
    num_workers: int = 1,
    skip_existing: bool = False,
) -> int:
    """Render plots for every ``<LT>_<date>.npz`` under ``cubes_dir``.

    The work is dominated by decompressing each cube's ``points_xyz``
    (~2.3-3.6 s of CPU for a 3.5 M-point ecosense cube) rather than by
    matplotlib, so it scales almost linearly with ``num_workers``.
    ``skip_existing`` makes an interrupted run resumable.
    """
    from tqdm import tqdm
    cubes_dir = Path(cubes_dir)
    files = sorted(cubes_dir.glob("*.npz"))
    if litter_traps is not None:
        lts = set(litter_traps)
        files = [f for f in files if f.stem.split("_")[0] in lts]
    if dates is not None:
        ds = set(dates)
        files = [f for f in files if "_".join(f.stem.split("_")[1:]) in ds]

    jobs = []
    n_skipped = 0
    for f in files:
        out = out_dir / f"{f.stem}.png"
        if skip_existing and out.exists():
            n_skipped += 1
            continue
        jobs.append((str(f), str(out), max_points_plotted, title_suffix))
    if n_skipped:
        _log.info("cube plots: %d already present, skipped", n_skipped)

    n = 0
    if num_workers > 1 and jobs:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        from ..cli._pool import (
            _cap_worker_threads, _pop_thread_caps_from_env,
            _push_thread_caps_into_env,
        )
        prev = _push_thread_caps_into_env()
        try:
            with ProcessPoolExecutor(
                max_workers=num_workers, mp_context=mp.get_context("spawn"),
                initializer=_cap_worker_threads,
            ) as ex:
                for got in tqdm(ex.map(_plot_one, jobs, chunksize=1),
                                total=len(jobs), desc="cube plots"):
                    n += int(got)
        finally:
            _pop_thread_caps_from_env(prev)
    else:
        for job in tqdm(jobs, desc="cube plots"):
            n += _plot_one(job)
    _log.info("wrote %d cube plot(s) to %s on %d worker(s)",
              n, out_dir, num_workers)
    return n
