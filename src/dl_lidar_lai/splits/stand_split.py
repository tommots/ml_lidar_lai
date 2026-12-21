"""Stand-level train / val / test splitting.

The split is **always at the level of an original stand id**. Augmented
variants (z-shift, thinning, rotation, and any combination) carry the
same ``stand_id`` field — we use that field to map every augmented
sample file back to the parent stand and place it in the same split.
This makes leakage impossible by construction.

Resume / incremental behavior
------------------------------
When a previous ``splits.json`` exists at ``out_path``, every stand id
already mapped there keeps its split. A stand that is new on disk is an
error by default (``allow_new_stands=False``): a shared base folder holds the stands of every subset, so
"found on disk" is not "in this dataset". With ``allow_new_stands=True``
such stands are placed via a deterministic hash of ``(seed, stand_id)``, so
the choice does not depend on the order in which stands are discovered and
never reshuffles an assigned stand.

The synthetic layout's subset lists are written by ``dl-lidar-lai-subset``
from the subset spec (pinned assignment); ``build_splits`` serves
data roots outside the layout. The list file is replaced by a new
inode (``data.build.replace_record``), never rewritten in place.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from ..utils.logging_utils import get_logger

_log = get_logger(__name__)


def discover_sample_files(roots: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            _log.warning("skipping missing variant root: %s", root)
            continue
        files.extend(sorted(root.rglob("*.npz")))
    return files


def stand_id_of(path: Path) -> str:
    """Read the ``stand_id`` field from a sample npz (cheap header read)."""
    with np.load(path, allow_pickle=False) as d:
        if "stand_id" in d.files:
            return str(d["stand_id"])
    # Fallback: derive from parent directory name.
    return path.parent.name


def split_stands(
    stand_ids: list[str],
    *,
    ratios: Mapping[str, float],
    seed: int = 1337,
) -> dict[str, list[str]]:
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1.0, got {ratios}")
    rng = random.Random(seed)
    ids = sorted(set(stand_ids))
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(n * ratios["train"]))
    n_val = int(round(n * ratios["val"]))
    n_test = n - n_train - n_val
    if n_test < 0:
        raise ValueError(f"ratios too large for n={n} stands")
    train = ids[:n_train]
    val = ids[n_train:n_train + n_val]
    test = ids[n_train + n_val:]
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test)}


def _stable_bucket(
    stand_id: str, *, seed: int, ratios: Mapping[str, float]
) -> str:
    """Deterministically place one stand into a split bucket.

    The choice depends only on ``(seed, stand_id)``, not on the set of
    other stands present, so it is stable across incremental additions.
    """
    h = hashlib.sha256(f"{seed}|{stand_id}".encode("utf-8")).digest()
    # 53-bit fraction in [0, 1) — same precision a double can hold.
    r = int.from_bytes(h[:7], "big") / float(1 << 56)
    train_p = float(ratios["train"])
    val_p = float(ratios["val"])
    if r < train_p:
        return "train"
    if r < train_p + val_p:
        return "val"
    return "test"


def _load_existing_assignment(path: Path) -> dict[str, str]:
    """Load a previous splits.json into ``{stand_id: split_name}``.

    Returns an empty mapping if the file is missing or malformed.
    """
    if not path.exists():
        return {}
    try:
        prev = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    out: dict[str, str] = {}
    for split_name, ids in (prev.get("stands") or {}).items():
        for sid in ids or []:
            out[str(sid)] = str(split_name)
    return out


def assign_files(
    files: Iterable[Path], stand_to_split: Mapping[str, str]
) -> dict[str, list[str]]:
    """Bucket sample files by the split of their parent stand."""
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    skipped = 0
    for f in files:
        sid = stand_id_of(f)
        split = stand_to_split.get(sid)
        if split is None:
            skipped += 1
            continue
        out[split].append(str(f))
    if skipped:
        _log.warning("split assignment skipped %d files with unknown stand_id", skipped)
    for k, v in out.items():
        v.sort()
    return out


def build_splits(
    *,
    sample_roots: Iterable[Path],
    ratios: Mapping[str, float],
    seed: int = 1337,
    out_path: Path | None = None,
    resume: bool = True,
    allow_new_stands: bool = False,
) -> dict:
    files = discover_sample_files(sample_roots)
    if not files:
        raise FileNotFoundError(f"No .npz samples found under {list(sample_roots)}")

    # Read stand ids only from the *original* (un-augmented) directory if present:
    # we infer that from the first root that exists.
    stand_ids = sorted({stand_id_of(f) for f in files})

    # ---- Resume / incremental assignment ------------------------------------
    # If a previous splits.json exists, keep all known stand assignments and
    # only place stands that are new on disk. New stands go through a
    # deterministic per-stand hash so the choice does not depend on the order
    # in which stands appear or on the size of the existing population.
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1.0, got {ratios}")

    existing = _load_existing_assignment(Path(out_path)) if (resume and out_path is not None) else {}
    if existing:
        stand_to_split: dict[str, str] = {sid: existing[sid] for sid in existing if sid in set(stand_ids)}
        new_ids = [sid for sid in stand_ids if sid not in stand_to_split]
        if new_ids and not allow_new_stands:
            raise ValueError(
                f"splits resume: {len(new_ids)} stand(s) on disk are not in {out_path} "
                f"(e.g. {new_ids[:3]}); a resume never adds stands found on disk "
                "(allow_new_stands=True restores the legacy hash placement)")
        if new_ids:
            for sid in new_ids:
                stand_to_split[sid] = _stable_bucket(sid, seed=seed, ratios=ratios)
            _log.info(
                "splits resume: kept %d existing stand assignments, "
                "added %d new stand(s) via deterministic hash",
                len(stand_to_split) - len(new_ids), len(new_ids),
            )
        dropped = [sid for sid in existing if sid not in set(stand_ids)]
        if dropped:
            _log.warning(
                "splits resume: %d previously-assigned stand(s) no longer have "
                "samples on disk and were dropped: %s",
                len(dropped), dropped[:5] + (["..."] if len(dropped) > 5 else []),
            )
        splits = {
            "train": sorted([s for s, sp in stand_to_split.items() if sp == "train"]),
            "val":   sorted([s for s, sp in stand_to_split.items() if sp == "val"]),
            "test":  sorted([s for s, sp in stand_to_split.items() if sp == "test"]),
        }
    else:
        # First run (or resume disabled): the seeded shuffle of split_stands,
        # so a fresh run is reproducible bit for bit.
        splits = split_stands(stand_ids, ratios=ratios, seed=seed)
        stand_to_split = {}
        for s in splits["train"]:
            stand_to_split[s] = "train"
        for s in splits["val"]:
            stand_to_split[s] = "val"
        for s in splits["test"]:
            stand_to_split[s] = "test"

    file_buckets = assign_files(files, stand_to_split)

    summary = {
        "seed": seed,
        "ratios": dict(ratios),
        "n_stands": len(stand_ids),
        "stands": splits,
        "n_files_per_split": {k: len(v) for k, v in file_buckets.items()},
        "files": file_buckets,
    }
    _log.info(
        "splits: %d stands -> train/val/test = %d/%d/%d (files = %d/%d/%d)",
        len(stand_ids),
        len(splits["train"]), len(splits["val"]), len(splits["test"]),
        summary["n_files_per_split"]["train"],
        summary["n_files_per_split"]["val"],
        summary["n_files_per_split"]["test"],
    )
    if out_path is not None:
        from ..data.build import replace_record

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        replace_record(out_path, json.dumps(summary, indent=2).encode())
    return summary


def load_splits(path: str | Path) -> dict:
    """Read a list file (splits.json or probe_files.json).

    In the synthetic layout (data/<version>/subsets/<subset>/, dl_lidar_lai.data.layout) the entries
    are version-relative; they come back as absolute paths, in list order. A legacy path (the archived run configs
    name data/new_* or data/v2_* roots) is first mapped into the layout, so a legacy root is never read. Any other
    file is returned as stored.
    """
    from ..data.layout import read_list_file

    return read_list_file(path)
