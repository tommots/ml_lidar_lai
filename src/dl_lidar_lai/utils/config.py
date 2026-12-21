"""YAML configuration helpers with cross-file include support."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping, MutableMapping

import yaml

# Keys that, if present, are interpreted as a *path to another YAML file*
# whose contents are merged into the current document (current document wins).
#
# ``base_config`` is the general-purpose one: it lets a config inherit a whole
# sibling and override only what differs, so two variants of the same benchmark
# cannot silently drift apart in the settings they are supposed to share (e.g.
# the smoke-test ECOSENSE config written by scripts/train_exp21.sh, which takes
# everything from configs/ecosense.yaml and narrows only the evaluated traps and
# dates). It is resolved first, so the more specific includes below still win
# over it.
_INCLUDE_KEYS = ("base_config", "data_config", "preprocess_config", "samples_config")


def _deep_merge(base: MutableMapping[str, Any], override: Mapping[str, Any]) -> MutableMapping[str, Any]:
    """Recursively merge ``override`` into ``base`` (override wins). Returns a new dict."""
    out: dict[str, Any] = copy.deepcopy(dict(base))
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, Mapping):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load one YAML file (no include resolution)."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level YAML in {path} must be a mapping.")
    return data


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config and recursively resolve ``*_config`` includes.

    Resolution rules:
        * Includes are resolved *relative to the file that declares them*.
        * The current document overrides included documents on key conflict.
    """
    path = Path(path).resolve()
    raw = load_yaml(path)

    merged: dict[str, Any] = {}
    for key in _INCLUDE_KEYS:
        if key in raw:
            inc_path = (path.parent / raw[key]).resolve()
            if not inc_path.exists():
                # also try relative to CWD
                alt = Path(raw[key]).resolve()
                inc_path = alt if alt.exists() else inc_path
            inc = load_config(inc_path)
            merged = _deep_merge(merged, inc)
    merged = _deep_merge(merged, raw)
    merged.setdefault("_config_path", str(path))
    return merged


def load_run_config(checkpoint: str | Path) -> tuple[dict[str, Any], Path]:
    """Load the ``config_resolved.yaml`` archived next to a checkpoint.

    Returns ``(cfg, run_dir)``. This is the config the model was actually
    trained with — use it (instead of the current ``configs/*.yaml``) whenever
    the model architecture / feature stack must match the checkpoint.

    The archive is already resolved, so its include keys (``data_config`` and
    the like, kept in the dump) are not followed again: re-including the current
    ``configs/data.yaml`` would add keys the run never had (a ``dataset:``
    block, say, which would point an archived run at another subset).
    """
    ckpt = Path(checkpoint).resolve()
    run_dir = ckpt.parent
    cfg_path = run_dir / "config_resolved.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"could not find {cfg_path} next to the checkpoint. The eval "
            f"script needs the training config to know how to build the "
            f"model and feature stack."
        )
    cfg = load_yaml(cfg_path)
    cfg.setdefault("_config_path", str(cfg_path.resolve()))
    return cfg, run_dir


def get_nested(cfg: Mapping[str, Any], dotted_key: str, default: Any = None) -> Any:
    """``cfg["a"]["b"]["c"]`` via ``"a.b.c"`` with a default."""
    cur: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return default
        cur = cur[part]
    return cur


def resolve_n_z(cfg: Mapping[str, Any]) -> int:
    """Number of vertical bins per sample.

    ``n_z = max_height_m // prediction_size_z``. Falls back to
    ``context_size_z // prediction_size_z`` for configs without ``max_height_m``.
    """
    sm = cfg.get("samples", {}) if isinstance(cfg, Mapping) else {}
    pred_z = int(sm.get("prediction_size_z", 2))
    max_h = int(sm.get("max_height_m", 0))
    if max_h > 0:
        if max_h % pred_z != 0:
            raise ValueError(
                f"max_height_m ({max_h}) must be divisible by prediction_size_z ({pred_z})"
            )
        return max_h // pred_z
    ctx_z = int(sm.get("context_size_z", pred_z))
    return ctx_z // pred_z if pred_z > 0 else ctx_z


def dump_yaml(cfg: Mapping[str, Any], path: str | Path) -> None:
    """Persist a config to disk (used when archiving the resolved config)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(dict(cfg), f, sort_keys=False)
