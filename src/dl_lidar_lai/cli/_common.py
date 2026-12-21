"""Shared argument parsing + bootstrap helpers for the CLI scripts."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..utils.config import load_config
from ..utils.logging_utils import setup_logging
from ..utils.resources import cap_thread_pools
from ..utils.seed import seed_all

# Repository root (src/dl_lidar_lai/cli/_common.py -> parents[3]); the default log folder is REPO/logs/<command>/,
# outside data/ (the data folders are read-only records, never a log target).
REPO = Path(__file__).resolve().parents[3]


def command_name(argv0: str | None = None) -> str:
    """The CLI's short name: 'dl-lidar-lai-pack-zarr' or '.../cli/pack_zarr.py' -> 'pack-zarr'."""
    name = Path(argv0 if argv0 is not None else (sys.argv[0] if sys.argv else "")).name
    for suffix in (".py",):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    for prefix in ("dl-lidar-lai-", "dl_lidar_lai_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    name = name.replace("_", "-").strip("-")
    return name if name and name != "-main-" and name != "main" else "cli"


def default_log_dir(argv0: str | None = None) -> Path:
    """REPO/logs/<command>/ (``--log-dir`` wins)."""
    return REPO / "logs" / command_name(argv0)


def base_parser(description: str, *, config_required: bool = True) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", "-c", required=config_required, type=str,
                   help="Path to YAML config file.")
    p.add_argument("--log-dir", default=None, type=str,
                   help="Override directory for run.log. Default: <repo>/logs/<command>/ (never inside data/).")
    p.add_argument("--cpu-limit", type=int, default=None,
                   help="Cap BLAS / OMP thread pools.")
    return p


def bootstrap(args: argparse.Namespace, cfg: dict | None = None) -> dict:
    """Set up logging / seeding / thread caps and return the config.

    ``cfg`` may be passed pre-loaded (e.g. a run's archived
    ``config_resolved.yaml``); otherwise it is loaded from ``args.config``.
    """
    if cfg is None:
        cfg = load_config(args.config)
    if args.cpu_limit is not None:
        cap_thread_pools(args.cpu_limit)
    log_level = (cfg.get("logging") or {}).get("level", "INFO")
    log_file = (cfg.get("logging") or {}).get("log_file", "run.log")
    log_dir = Path(args.log_dir) if args.log_dir else default_log_dir()
    setup_logging(log_dir=log_dir, log_file=log_file, level=log_level)
    seed_all(int(cfg.get("seed", 1337)))
    return cfg
