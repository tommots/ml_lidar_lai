"""Reproducibility manifest for training runs.

Writes a single ``run_manifest.json`` (and a human-readable
``run_manifest.md``) into the experiment directory. The manifest collects
every piece of information required to re-run a training end-to-end:
software environment, hardware, source-tree state, resolved configuration,
input data inventory, model topology, and output artifacts. The manifest is
written once at the start of training (status ``running``) and updated when
training finishes (status ``completed`` or ``failed``) with summary metrics
and timing.
"""
from __future__ import annotations

import getpass
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

from .logging_utils import get_logger

_log = get_logger(__name__)

MANIFEST_JSON = "run_manifest.json"
MANIFEST_MD = "run_manifest.md"
RESOLVED_CONFIG = "config_resolved.yaml"


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe(fn, default=None):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        return f"<error: {exc.__class__.__name__}: {exc}>" if default is None else default


def _file_digest(path: Path, *, algo: str = "sha256", chunk: int = 1 << 20) -> str | None:
    """Hex digest of a file, or ``None`` if the file is missing/unreadable."""
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.new(algo)
    try:
        with p.open("rb") as f:
            for buf in iter(lambda: f.read(chunk), b""):
                h.update(buf)
    except OSError:
        return None
    return h.hexdigest()


def _file_summary(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "exists": False}
    st = p.stat()
    return {
        "path": str(p),
        "exists": True,
        "size_bytes": int(st.st_size),
        "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "sha256": _file_digest(p),
    }


# --------------------------------------------------------------------------- #
# Environment + git                                                           #
# --------------------------------------------------------------------------- #

def _gpu_inventory() -> list[dict[str, Any]]:
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    out: list[dict[str, Any]] = []
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        out.append({
            "index": idx,
            "name": props.name,
            "total_memory_gb": round(props.total_memory / (1024 ** 3), 2),
            "capability": f"{props.major}.{props.minor}",
            "multi_processor_count": props.multi_processor_count,
        })
    return out


def collect_environment() -> dict[str, Any]:
    """Snapshot of the software + hardware environment."""
    info: dict[str, Any] = {
        "captured_at_utc": _utc_now_iso(),
        "hostname": socket.gethostname(),
        "user": _safe(getpass.getuser, default="unknown"),
        "cwd": str(Path.cwd()),
        "python": {
            "executable": sys.executable,
            "version": sys.version.split()[0],
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
    }
    # Optional libraries
    for mod_name in ("torch", "numpy", "pandas", "zarr", "numcodecs", "h5py",
                     "yaml", "scipy", "sklearn", "psutil"):
        try:
            mod = __import__(mod_name)
            info.setdefault("packages", {})[mod_name] = getattr(mod, "__version__", "?")
        except ImportError:
            continue
    # CUDA / cuDNN
    try:
        import torch
        info["cuda"] = {
            "available": bool(torch.cuda.is_available()),
            "torch_cuda_version": getattr(torch.version, "cuda", None),
            "cudnn_version": (
                torch.backends.cudnn.version() if torch.cuda.is_available() else None
            ),
            "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            "devices": _gpu_inventory(),
        }
    except ImportError:
        info["cuda"] = {"available": False}
    return info


def _porcelain_paths(status: str) -> list[str]:
    """The paths in ``git status --porcelain`` output: one ``XY <path>`` line per entry, where the status column X
    may be a space (an unstaged change, ``" M <path>"``) and a rename reads ``<old> -> <new>``."""
    return [ln[3:] for ln in status.splitlines() if len(ln) > 3]


def git_info(repo_path: Path) -> dict[str, Any]:
    """Return git commit / branch / dirty status, or ``{"available": False}``."""
    repo = Path(repo_path)
    out: dict[str, Any] = {"available": False, "repo": str(repo)}

    def _git(*args: str, strip: bool = True) -> str:
        # Read-only: GIT_OPTIONAL_LOCKS=0 stops `git status` from refreshing (writing) the index.
        text = subprocess.check_output(
            ["git", *args], cwd=str(repo), stderr=subprocess.DEVNULL,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        ).decode("utf-8", "replace")
        return text.strip() if strip else text

    try:
        out["commit"] = _git("rev-parse", "HEAD")
        out["commit_short"] = _git("rev-parse", "--short", "HEAD")
        out["branch"] = _safe(lambda: _git("rev-parse", "--abbrev-ref", "HEAD"), "")
        # Unstripped: the first porcelain line can start with a space (its status column).
        dirty = _porcelain_paths(_safe(lambda: _git("status", "--porcelain", strip=False), ""))
        out["dirty"] = bool(dirty)
        if dirty:
            out["dirty_files"] = dirty[:50]
        out["last_commit_subject"] = _safe(lambda: _git("log", "-1", "--pretty=%s"), "")
        out["last_commit_date_utc"] = _safe(
            lambda: _git("log", "-1", "--date=iso-strict", "--pretty=%cd"), ""
        )
        out["available"] = True
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return out


def ddp_info() -> dict[str, Any]:
    return {
        "world_size": int(os.environ.get("WORLD_SIZE", 1)),
        "rank": int(os.environ.get("RANK", 0)),
        "local_rank": int(os.environ.get("LOCAL_RANK", 0)),
        "master_addr": os.environ.get("MASTER_ADDR"),
        "master_port": os.environ.get("MASTER_PORT"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torchrun_active": "RANK" in os.environ and "WORLD_SIZE" in os.environ,
    }


# --------------------------------------------------------------------------- #
# Data inventory                                                              #
# --------------------------------------------------------------------------- #

def _default_splits_path(cfg: Mapping[str, Any]) -> Path:
    """The list file of a config through the dataset resolver; the literal output_root join for anything else."""
    try:
        from ..data.layout import splits_file_from_cfg
        return Path(splits_file_from_cfg(cfg))
    except Exception:  # noqa: BLE001 - provenance only (configs without output_root or dataset)
        samples_cfg = cfg.get("samples", {})
        return Path(cfg.get("output_root", ".")) / samples_cfg.get("output_subdir", "samples") / cfg.get(
            "splits", {}
        ).get("output_file", "splits.json")


def _splits_inventory(cfg: Mapping[str, Any], splits: Mapping[str, Any],
                      splits_path: Path | None = None) -> dict[str, Any]:
    splits_path = Path(splits_path) if splits_path is not None else _default_splits_path(cfg)
    files_block = splits.get("files", {})
    inv: dict[str, Any] = {
        "splits_file": _file_summary(splits_path),
        "n_stands": int(splits.get("n_stands", 0)),
        "stands_per_split": {k: len(v) for k, v in splits.get("stands", {}).items()},
        "n_files_per_split": {k: len(v) for k, v in files_block.items()},
        "ratios": dict(splits.get("ratios", {})),
        "seed": splits.get("seed"),
    }
    # Don't dump the full file list (can be tens of thousands); keep first few
    # per split as a sanity reference.
    inv["first_files_per_split"] = {
        k: list(v[:5]) for k, v in files_block.items()
    }
    return inv


def _zarr_inventory(cfg: Mapping[str, Any],
                    zarr_stores: Mapping[str, Path] | None = None) -> dict[str, Any] | None:
    if str(cfg.get("data", {}).get("storage", "npz")).lower() != "zarr":
        return None
    samples_cfg = cfg.get("samples", {})
    if zarr_stores:   # the stores the trainer opened (dataset resolver)
        stores = {k: Path(v) for k, v in zarr_stores.items()}
        zarr_root = Path(stores["train"]).parent.parent if "train" in stores else None
    else:
        zarr_root = (
            Path(cfg.get("output_root", ".")) / samples_cfg.get("output_subdir", "samples") / "zarr"
        )
        stores = {s: zarr_root / s / "store.zarr" for s in ("train", "val", "test")}
    out: dict[str, Any] = {"zarr_root": str(zarr_root), "stores": {}}
    for split_name, store_path in stores.items():
        out["stores"][split_name] = {
            "path": str(store_path),
            "exists": store_path.exists(),
        }
    return out


def _samples_inventory(cfg: Mapping[str, Any],
                       dataset: Mapping[str, Any] | None = None) -> dict[str, Any]:
    samples_cfg = cfg.get("samples", {})
    layout = bool(dataset) and bool(dataset.get("version_dir")) and bool(dataset.get("subset_dir"))
    if layout:   # data/<v>/ (base kinds) and data/<v>/subsets/<s>/ (lists, index)
        output_root = Path(dataset["version_dir"])
        samples_dir = output_root / "samples"
    else:
        output_root = Path(cfg.get("output_root", "."))
        samples_dir = output_root / samples_cfg.get("output_subdir", "samples")
    info: dict[str, Any] = {
        "output_root": str(output_root),
        "samples_dir": str(samples_dir),
        "format": samples_cfg.get("format"),
        "metadata_file": samples_cfg.get("metadata_file"),
        "geometry": {
            "context_size_xy": samples_cfg.get("context_size_xy"),
            "prediction_size_xy": samples_cfg.get("prediction_size_xy"),
            "prediction_size_z": samples_cfg.get("prediction_size_z"),
            "stride_xy": samples_cfg.get("stride_xy"),
            "max_height_m": samples_cfg.get("max_height_m"),
        },
    }
    # samples_index file (parquet or csv)
    md_name = samples_cfg.get("metadata_file")
    if layout:
        info["samples_index"] = _file_summary(Path(dataset["subset_dir"]) / "samples_index.parquet")
    elif md_name:
        info["samples_index"] = _file_summary(samples_dir / md_name)
    # Augmented variant directories declared in splits config
    variants = (cfg.get("splits") or {}).get("variant_subdirs", []) or []
    info["variant_subdirs"] = [str(output_root / v) for v in variants]
    return info


def _config_inventory(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Capture the source YAML files that make up this resolved config."""
    inv: dict[str, Any] = {}
    primary = cfg.get("_config_path")
    if primary:
        inv["primary"] = _file_summary(primary)
    for include_key in ("data_config", "preprocess_config", "samples_config"):
        if include_key in cfg and isinstance(cfg[include_key], (str, Path)):
            inv[include_key] = _file_summary(cfg[include_key])
    return inv


# --------------------------------------------------------------------------- #
# Manifest assembly                                                           #
# --------------------------------------------------------------------------- #

def build_manifest(
    cfg: Mapping[str, Any],
    *,
    exp_dir: Path,
    splits: Mapping[str, Any],
    n_z: int,
    model_info: Mapping[str, Any],
    sampling_info: Mapping[str, Any] | None,
    resume_from: str | None,
    started_at_utc: str,
    started_at_perf: float,
    repo_root: Path,
    dataset: Mapping[str, Any] | None = None,
    splits_path: Path | None = None,
    zarr_stores: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Assemble the initial (status='running') manifest payload."""
    exp = cfg.get("experiment", {})
    train_cfg = cfg.get("train", {})
    world = int(os.environ.get("WORLD_SIZE", 1))
    per_rank_bs = int(train_cfg.get("batch_size", 0))
    return {
        "schema_version": 1,
        "status": "running",
        "run": {
            "experiment_name": exp.get("name"),
            "experiment_dir": str(exp_dir),
            "output_dir_base": exp.get("output_dir"),
            "started_at_utc": started_at_utc,
            "finished_at_utc": None,
            "duration_s": None,
            "argv": list(sys.argv),
            "command": " ".join(sys.argv),
            "resume_from": resume_from,
            "seed": cfg.get("seed"),
        },
        "ddp": ddp_info(),
        "environment": collect_environment(),
        "git": git_info(repo_root),
        "config": {
            "sources": _config_inventory(cfg),
            "resolved_yaml": str(exp_dir / RESOLVED_CONFIG),
            "resolved_yaml_sha256": _file_digest(exp_dir / RESOLVED_CONFIG),
            "snapshot": dict(cfg),
        },
        "data": {
            "storage": str(cfg.get("data", {}).get("storage", "npz")).lower(),
            "n_points_per_sample": cfg.get("data", {}).get("n_points_per_sample"),
            "point_sampling_train": cfg.get("data", {}).get("point_sampling"),
            "point_sampling_eval": (cfg.get("eval") or {}).get("point_sampling"),
            "features": cfg.get("data", {}).get("features"),
            "on_the_fly_aug": cfg.get("data", {}).get("on_the_fly"),
            "splits": _splits_inventory(cfg, splits, splits_path),
            "samples": _samples_inventory(cfg, dataset),
            "zarr": _zarr_inventory(cfg, zarr_stores),
            "n_z": int(n_z),
            # The synthetic dataset: version, subset, spec hashes (same_spec / contract_sha256),
            # list sha256s and the store_info facts of the stores read (training.inputs.provenance).
            "dataset": dict(dataset) if dataset else None,
        },
        "model": dict(model_info),
        "training": {
            "epochs": train_cfg.get("epochs"),
            "batch_size_per_rank": per_rank_bs,
            "world_size": world,
            "effective_batch_size": per_rank_bs * world,
            "num_workers_per_rank": train_cfg.get("num_workers"),
            "optimizer": train_cfg.get("optimizer"),
            "scheduler": train_cfg.get("scheduler"),
            "amp": {
                "enabled": train_cfg.get("amp"),
                "dtype": train_cfg.get("amp_dtype"),
            },
            "grad_clip": train_cfg.get("grad_clip"),
            "ema": train_cfg.get("ema"),
            "compile": train_cfg.get("compile"),
            "cudnn_benchmark": train_cfg.get("cudnn_benchmark"),
            "tf32": train_cfg.get("tf32"),
            # The training sampler that ran, as the trainer records it (under DDP kind 'uniform' with the
            # configured block and the reason); the configured block when no record is passed.
            "sampling": dict(sampling_info) if sampling_info else train_cfg.get("sampling"),
        },
        "loss": cfg.get("loss"),
        "outputs": {
            "experiment_dir": str(exp_dir),
            "config_resolved": str(exp_dir / RESOLVED_CONFIG),
            "history_json": str(exp_dir / "history.json"),
            "best_ckpt": str(exp_dir / "best.pt"),
            "last_ckpt": str(exp_dir / "last.pt"),
            "manifest_json": str(exp_dir / MANIFEST_JSON),
            "manifest_md": str(exp_dir / MANIFEST_MD),
        },
        "results": None,
        "_started_at_perf": started_at_perf,
    }


# --------------------------------------------------------------------------- #
# Markdown rendering                                                          #
# --------------------------------------------------------------------------- #

def _md_table(rows: list[tuple[str, Any]]) -> str:
    lines = ["| Field | Value |", "|---|---|"]
    for k, v in rows:
        if v is None:
            v = ""
        s = str(v).replace("|", r"\|")
        lines.append(f"| `{k}` | {s} |")
    return "\n".join(lines)


def render_markdown(m: Mapping[str, Any]) -> str:
    run = m.get("run", {})
    env = m.get("environment", {})
    git = m.get("git", {})
    ddp = m.get("ddp", {})
    data = m.get("data", {})
    model = m.get("model", {})
    train = m.get("training", {})
    loss = m.get("loss") or {}
    out = m.get("outputs", {})
    res = m.get("results") or {}

    def _gpu_rows() -> str:
        gpus = (env.get("cuda") or {}).get("devices") or []
        if not gpus:
            return "_none_"
        rows = ["| idx | name | mem (GB) | cap | SM count |",
                "|---:|---|---:|---|---:|"]
        for g in gpus:
            rows.append(
                f"| {g['index']} | {g['name']} | {g['total_memory_gb']} | "
                f"{g['capability']} | {g['multi_processor_count']} |"
            )
        return "\n".join(rows)

    parts: list[str] = []
    parts.append(f"# Run manifest: `{run.get('experiment_name')}`")
    parts.append("")
    parts.append(f"**Status:** {m.get('status')}  ")
    parts.append(f"**Started (UTC):** {run.get('started_at_utc')}  ")
    if run.get("finished_at_utc"):
        parts.append(f"**Finished (UTC):** {run.get('finished_at_utc')}  ")
    if run.get("duration_s") is not None:
        parts.append(f"**Wall time:** {run['duration_s']:.1f} s")
    parts.append("")

    parts.append("## Run")
    parts.append(_md_table([
        ("experiment_name", run.get("experiment_name")),
        ("experiment_dir", run.get("experiment_dir")),
        ("seed", run.get("seed")),
        ("resume_from", run.get("resume_from")),
        ("command", run.get("command")),
    ]))
    parts.append("")

    parts.append("## Environment")
    pkgs = env.get("packages") or {}
    parts.append(_md_table([
        ("hostname", env.get("hostname")),
        ("user", env.get("user")),
        ("cwd", env.get("cwd")),
        ("python", (env.get("python") or {}).get("version")),
        ("python_executable", (env.get("python") or {}).get("executable")),
        ("platform", f"{(env.get('platform') or {}).get('system')} "
                     f"{(env.get('platform') or {}).get('release')} "
                     f"({(env.get('platform') or {}).get('machine')})"),
        ("torch", pkgs.get("torch")),
        ("numpy", pkgs.get("numpy")),
        ("zarr", pkgs.get("zarr")),
        ("cuda_available", (env.get("cuda") or {}).get("available")),
        ("torch_cuda_version", (env.get("cuda") or {}).get("torch_cuda_version")),
        ("cudnn_version", (env.get("cuda") or {}).get("cudnn_version")),
    ]))
    parts.append("")
    parts.append("### GPUs")
    parts.append(_gpu_rows())
    parts.append("")

    parts.append("## DDP")
    parts.append(_md_table([
        ("torchrun_active", ddp.get("torchrun_active")),
        ("world_size", ddp.get("world_size")),
        ("rank", ddp.get("rank")),
        ("local_rank", ddp.get("local_rank")),
        ("CUDA_VISIBLE_DEVICES", ddp.get("cuda_visible_devices")),
    ]))
    parts.append("")

    parts.append("## Git")
    parts.append(_md_table([
        ("available", git.get("available")),
        ("commit", git.get("commit")),
        ("branch", git.get("branch")),
        ("dirty", git.get("dirty")),
        ("last_commit_subject", git.get("last_commit_subject")),
        ("last_commit_date_utc", git.get("last_commit_date_utc")),
    ]))
    if git.get("dirty_files"):
        parts.append("")
        parts.append("**Dirty files (truncated):**")
        for f in git["dirty_files"]:
            parts.append(f"- `{f}`")
    parts.append("")

    parts.append("## Configuration sources")
    sources = (m.get("config") or {}).get("sources", {})
    rows = []
    for key, info in sources.items():
        rows.append((key, info.get("path")))
        rows.append((f"{key}.sha256", info.get("sha256")))
    parts.append(_md_table(rows) if rows else "_none_")
    parts.append("")
    parts.append(f"Resolved config archived at: `{(m.get('config') or {}).get('resolved_yaml')}`  ")
    parts.append(f"Resolved config sha256: `{(m.get('config') or {}).get('resolved_yaml_sha256')}`")
    parts.append("")

    parts.append("## Data")
    splits_inv = data.get("splits", {})
    n_files = splits_inv.get("n_files_per_split", {})
    n_stands = splits_inv.get("stands_per_split", {})
    parts.append(_md_table([
        ("storage", data.get("storage")),
        ("n_points_per_sample", data.get("n_points_per_sample")),
        ("point_sampling_train", data.get("point_sampling_train")),
        ("point_sampling_eval", data.get("point_sampling_eval")),
        ("n_z", data.get("n_z")),
        ("features.use_xyz", (data.get("features") or {}).get("use_xyz")),
        ("features.use_number_of_returns",
         (data.get("features") or {}).get("use_number_of_returns")),
        ("features.use_return_number",
         (data.get("features") or {}).get("use_return_number")),
        ("splits_file", (splits_inv.get("splits_file") or {}).get("path")),
        ("splits_file.sha256", (splits_inv.get("splits_file") or {}).get("sha256")),
        ("n_stands_total", splits_inv.get("n_stands")),
        ("stands_train/val/test",
         f"{n_stands.get('train',0)}/{n_stands.get('val',0)}/{n_stands.get('test',0)}"),
        ("files_train/val/test",
         f"{n_files.get('train',0)}/{n_files.get('val',0)}/{n_files.get('test',0)}"),
    ]))
    ds = data.get("dataset") or {}
    if ds.get("version"):
        vs = ds.get("version_spec") if isinstance(ds.get("version_spec"), Mapping) else {}
        ss = ds.get("subset_spec") if isinstance(ds.get("subset_spec"), Mapping) else {}
        parts.append("")
        parts.append("### Dataset")
        rows = [
            ("version", ds.get("version")),
            ("subset", ds.get("subset")),
            ("mode", ds.get("mode")),
            ("legacy_output_root", ds.get("legacy_output_root")),
            ("subset_spec_sha256", ss.get("spec_sha256")),
            ("version_spec_sha256", vs.get("spec_sha256")),
            ("contract_sha256", vs.get("contract_sha256")),
            ("same_spec (repo spec vs VERSION.json)", vs.get("same_spec")),
        ]
        for k, f in (ds.get("lists") or {}).items():
            rows.append((f"list.{k}", f"n={f.get('n')} sha256={f.get('sha256')}"))
        parts.append(_md_table(rows))
    samples = data.get("samples", {})
    parts.append("")
    parts.append("### Samples")
    parts.append(_md_table([
        ("output_root", samples.get("output_root")),
        ("samples_dir", samples.get("samples_dir")),
        ("metadata_file", samples.get("metadata_file")),
        ("geometry.context_size_xy", (samples.get("geometry") or {}).get("context_size_xy")),
        ("geometry.prediction_size_xy", (samples.get("geometry") or {}).get("prediction_size_xy")),
        ("geometry.prediction_size_z", (samples.get("geometry") or {}).get("prediction_size_z")),
        ("geometry.stride_xy", (samples.get("geometry") or {}).get("stride_xy")),
        ("geometry.max_height_m", (samples.get("geometry") or {}).get("max_height_m")),
    ]))
    if samples.get("variant_subdirs"):
        parts.append("")
        parts.append("**Variant directories used in splits:**")
        for v in samples["variant_subdirs"]:
            parts.append(f"- `{v}`")
    if data.get("zarr"):
        parts.append("")
        parts.append("### Zarr stores")
        z = data["zarr"]
        parts.append(f"Root: `{z.get('zarr_root')}`")
        for split_name, info in (z.get("stores") or {}).items():
            parts.append(f"- {split_name}: `{info['path']}` (exists={info['exists']})")
    parts.append("")

    parts.append("## Model")
    parts.append(_md_table([
        ("name", model.get("name")),
        ("in_channels", model.get("in_channels")),
        ("n_z", model.get("n_z")),
        ("n_parameters", model.get("n_parameters")),
        ("device", model.get("device")),
        ("compiled", model.get("compiled")),
    ]))
    parts.append("")

    parts.append("## Training")
    opt = train.get("optimizer") or {}
    sch = train.get("scheduler") or {}
    sampling = train.get("sampling") or {}
    sampling_rows: list[tuple[str, Any]] = [("sampling.kind", sampling.get("kind"))]
    if isinstance(sampling.get("configured"), Mapping):    # the configured sampler did not run (DDP)
        sampling_rows.append(("sampling.configured_kind", sampling["configured"].get("kind")))
    if sampling.get("reason"):
        sampling_rows.append(("sampling.reason", sampling.get("reason")))
    parts.append(_md_table([
        ("epochs", train.get("epochs")),
        ("batch_size_per_rank", train.get("batch_size_per_rank")),
        ("world_size", train.get("world_size")),
        ("effective_batch_size", train.get("effective_batch_size")),
        ("num_workers_per_rank", train.get("num_workers_per_rank")),
        ("optimizer.name", opt.get("name")),
        ("optimizer.lr", opt.get("lr")),
        ("optimizer.weight_decay", opt.get("weight_decay")),
        ("scheduler.name", sch.get("name")),
        ("scheduler.warmup_epochs", sch.get("warmup_epochs")),
        ("scheduler.min_lr_factor", sch.get("min_lr_factor")),
        ("amp.enabled", (train.get("amp") or {}).get("enabled")),
        ("amp.dtype", (train.get("amp") or {}).get("dtype")),
        ("grad_clip", train.get("grad_clip")),
        ("ema", train.get("ema")),
        ("compile", train.get("compile")),
        ("cudnn_benchmark", train.get("cudnn_benchmark")),
        ("tf32", train.get("tf32")),
        *sampling_rows,
    ]))
    parts.append("")

    parts.append("## Loss")
    parts.append(_md_table([(k, v) for k, v in loss.items() if not isinstance(v, dict)]))
    if "canopy_top_mask" in loss:
        parts.append("")
        parts.append("**canopy_top_mask:**")
        parts.append(_md_table(list((loss.get("canopy_top_mask") or {}).items())))
    parts.append("")

    parts.append("## Outputs")
    parts.append(_md_table(list(out.items())))
    parts.append("")

    if res:
        parts.append("## Results")
        parts.append(_md_table([(k, v) for k, v in res.items() if not isinstance(v, dict)]))
        if res.get("val_total"):
            parts.append("")
            parts.append("**val_total (best epoch):**")
            parts.append(_md_table(list(res["val_total"].items())))
        if res.get("val_profile_overall"):
            parts.append("")
            parts.append("**val_profile_overall (best epoch):**")
            parts.append(_md_table(list(res["val_profile_overall"].items())))
    parts.append("")
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #

def write_run_manifest(
    cfg: Mapping[str, Any],
    *,
    exp_dir: Path,
    splits: Mapping[str, Any],
    n_z: int,
    model_info: Mapping[str, Any],
    resume_from: str | None = None,
    sampling_info: Mapping[str, Any] | None = None,
    repo_root: Path | None = None,
    dataset: Mapping[str, Any] | None = None,
    splits_path: Path | None = None,
    zarr_stores: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Assemble and persist the initial run manifest. Returns the dict."""
    exp_dir = Path(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    started_at_utc = _utc_now_iso()
    started_at_perf = time.perf_counter()
    if repo_root is None:
        # Best-effort: walk up from this file looking for a .git directory.
        here = Path(__file__).resolve()
        repo_root = here
        for cand in [here, *here.parents]:
            if (cand / ".git").exists():
                repo_root = cand
                break
    manifest = build_manifest(
        cfg,
        exp_dir=exp_dir,
        splits=splits,
        n_z=n_z,
        model_info=model_info,
        sampling_info=sampling_info,
        resume_from=resume_from,
        started_at_utc=started_at_utc,
        started_at_perf=started_at_perf,
        repo_root=Path(repo_root),
        dataset=dataset,
        splits_path=splits_path,
        zarr_stores=zarr_stores,
    )
    _persist(manifest, exp_dir)
    _log.info("wrote run manifest -> %s", exp_dir / MANIFEST_JSON)
    return manifest


def update_run_manifest(
    manifest: dict[str, Any] | None,
    *,
    exp_dir: Path,
    status: str,
    results: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Update a previously written manifest with final status / results."""
    exp_dir = Path(exp_dir)
    path = exp_dir / MANIFEST_JSON
    if manifest is None:
        # Fall back to whatever is on disk so partial updates still work.
        if not path.is_file():
            _log.warning("update_run_manifest: %s missing, skipping", path)
            return
        try:
            manifest = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            _log.warning("update_run_manifest: cannot parse %s: %s", path, exc)
            return
    manifest["status"] = status
    run = manifest.setdefault("run", {})
    finished_utc = _utc_now_iso()
    run["finished_at_utc"] = finished_utc
    started_perf = manifest.pop("_started_at_perf", None)
    if started_perf is not None:
        run["duration_s"] = round(time.perf_counter() - float(started_perf), 2)
    if results is not None:
        manifest["results"] = dict(results)
    # Refresh on-disk artifact metadata now that they exist.
    out = manifest.setdefault("outputs", {})
    for key, fname in (("best_ckpt", "best.pt"),
                       ("last_ckpt", "last.pt"),
                       ("history_json", "history.json"),
                       ("config_resolved", RESOLVED_CONFIG)):
        out[f"{key}_file"] = _file_summary(exp_dir / fname)
    if extra:
        manifest.setdefault("extras", {}).update(dict(extra))
    _persist(manifest, exp_dir)


def _persist(manifest: Mapping[str, Any], exp_dir: Path) -> None:
    exp_dir = Path(exp_dir)
    json_path = exp_dir / MANIFEST_JSON
    md_path = exp_dir / MANIFEST_MD
    # Strip transient internal keys from the on-disk JSON copy.
    snapshot = {k: v for k, v in manifest.items() if not k.startswith("_")}
    json_path.write_text(json.dumps(snapshot, indent=2, default=_json_default))
    try:
        md_path.write_text(render_markdown(snapshot))
    except Exception as exc:  # noqa: BLE001
        _log.warning("manifest: markdown render failed: %s", exc)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return str(obj)
