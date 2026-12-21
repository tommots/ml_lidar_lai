"""CLI: render multi-view diagnostic plots for the ecosense cubes.

By default plots are produced for the **cut** cubes (so the floor removal
can be visually verified). Set ``plot_cubes.source: raw`` to plot the
original (uncut) cubes instead.
"""
from __future__ import annotations

import sys
from pathlib import Path

from ..utils.io import ensure_dir
from ..utils.logging_utils import get_logger
from ..utils.resources import stage_timer
from ..validation.ecosense import samples_subdir_from_cfg
from ..validation.ground_cut import cut_subdir_name_from_cfg
from ..validation.viz import plot_directory
from ._common import base_parser, bootstrap
from ._pool import resolve_num_workers

_log = get_logger(__name__)


def _resolve_source_dir(cfg: dict) -> tuple[Path, str]:
    base = samples_subdir_from_cfg(cfg)
    out_root = Path(cfg["output_root"])
    pc = cfg.get("plot_cubes", {}) or {}
    src = str(pc.get("source", "cut")).lower()
    if src == "raw":
        return out_root / base, "raw"
    return out_root / cut_subdir_name_from_cfg(base, cfg), "cut"


def main() -> int:
    args = base_parser("Plot multi-view diagnostics of the ecosense cubes.").parse_args()
    cfg = bootstrap(args)
    pc = cfg.get("plot_cubes", {}) or {}

    src_dir, src_name = _resolve_source_dir(cfg)
    cubes_dir = src_dir / "cubes"
    if not cubes_dir.is_dir():
        _log.error("cubes directory not found: %s "
                   "(run the corresponding make-samples / cut-ground stage first)",
                   cubes_dir)
        return 2

    out_dir = ensure_dir(src_dir / pc.get("output_subdir", "plots_cubes"))
    lts = pc.get("litter_traps") or (cfg.get("ecosense") or {}).get("litter_traps")
    dates = pc.get("dates") or None
    title = f"  [{src_name}]"
    n_cubes = len(list(cubes_dir.glob("*.npz")))
    n_workers = resolve_num_workers(pc.get("num_workers", "auto"), max(1, n_cubes))
    _log.info("plotting %d cube(s) with %d worker(s) -> %s",
              n_cubes, n_workers, out_dir)
    with stage_timer("ecosense_plot_cubes"):
        plot_directory(
            cubes_dir, out_dir,
            max_points_plotted=int(pc.get("max_points_plotted", 50_000)),
            title_suffix=title,
            litter_traps=lts, dates=dates,
            num_workers=n_workers,
            skip_existing=bool(pc.get("skip_existing", False)),
        )
    _log.info("cube plots written under %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
