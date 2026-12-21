"""The synthetic data inputs of a training, evaluation or Random-Forest run.

``dl-lidar-lai-train``, ``dl-lidar-lai-evaluate`` and ``dl-lidar-lai-baselines`` find their lists and zarr stores
here, through the dataset resolver (``dl_lidar_lai.data.layout``), never by joining root names:

* configs name ``dataset: {version, subset[, root]}``: the list is data/<v>/subsets/<s>/splits.json (or
  probe_files.json via ``splits.output_file``), the stores data/<v>/subsets/<s>/zarr/<split>/store.zarr;
* archived run configs (runs/<exp>/config_resolved.yaml) name a legacy ``output_root``: the same files are reached
  through the read-only legacy name map (a legacy root is never read);
* any other config (a data root outside the layout) keeps its literal paths and is not checked.

For the first two (the layout), every list a run reads is checked against the list facts (n, sha256 of the ordered
version-relative entries, ``layout.list_sha256``) pinned in the subset's subset.json, and every zarr store a training
reads against its ``store_info.json`` sidecar (``specs.validate_store_info``): same version/subset/split, same list
sha256, same sample count. List order is part of the data (the per-sample RNG is seeded by the list position), so
lists are never re-sorted here.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..data import layout as L
from ..data import specs as S

# Files of an evaluation folder (training/evaluate.py, cli/baselines.py): an existing one is never overwritten
# without --overwrite.
EVAL_OUTPUTS: tuple[str, ...] = ("metrics.json", "predictions_total.csv", "predictions_profile.npz")


class InputError(RuntimeError):
    """A run input that does not match the dataset it names, or an output that would clobber a record."""


def _sha256_file(path: Path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class RunLists:
    """The list file of a run, read through the resolver (absolute paths, list order kept)."""

    path: Path                      # the list file read (after the legacy name map)
    data: dict                      # its content; data["files"][split] = absolute paths in list order
    ref: L.DatasetRef | None        # the dataset (None: a literal path outside the layout)
    mode: str                       # 'dataset' (dataset.version), 'legacy' (archived output_root), 'literal'
    legacy_output_root: str | None = None
    # the config's own pins (configs with dataset_definition.lists / subset_spec_sha256), checked against the
    # data the run resolved (a stray $DL_LIDAR_LAI_DATA_ROOT must not pass with all checks green)
    config_pins: dict | None = None
    config_spec_sha256: str | None = None
    _rel: dict = field(default_factory=dict, repr=False)

    @property
    def name(self) -> str:
        """splits.json or probe_files.json (the key of the list facts in subset.json)."""
        return self.path.name

    @property
    def is_layout(self) -> bool:
        return self.ref is not None

    def files(self, split: str) -> list[str]:
        return list(((self.data.get("files") or {}).get(split)) or [])

    def rel(self, split: str) -> list[str]:
        """Version-relative entries of a split, in list order (the input of ``layout.list_sha256``)."""
        if self.ref is None:
            raise InputError(f"{self.path}: not a list of the dataset layout (no version-relative entries)")
        if split not in self._rel:
            self._rel[split] = [self.ref.relativize(p) for p in self.files(split)]
        return self._rel[split]

    def facts(self, split: str) -> dict:
        r = self.rel(split)
        return {"n": len(r), "sha256": L.list_sha256(r)}


def load_run_lists(cfg: Mapping) -> RunLists:
    """The list file of a run config, resolved and read (see the module docstring)."""
    path = L.splits_file_from_cfg(cfg)
    if not L.is_layout_cfg(cfg):
        return RunLists(path=Path(path), data=L.read_list_file(path), ref=None, mode="literal")
    ref = L.ref_from_cfg(cfg)
    if ref.subset is None:
        raise InputError("dataset.subset is missing: a run reads the lists of one subset")
    ds = cfg.get("dataset")
    mode = "dataset" if isinstance(ds, Mapping) and ds.get("version") else "legacy"
    pins, spec_sha = None, None
    dd = cfg.get("dataset_definition")
    if mode == "dataset" and isinstance(dd, Mapping):
        for k, want in (("version", ref.version), ("subset", ref.subset)):
            if dd.get(k) is not None and dd[k] != want:
                raise InputError(f"dataset_definition.{k} {dd[k]!r} != dataset.{k} {want!r}")
        pins = dict(dd["lists"]) if isinstance(dd.get("lists"), Mapping) else None
        spec_sha = dd.get("subset_spec_sha256")
    return RunLists(path=Path(path), data=L.read_list_file(path, ref=ref), ref=ref, mode=mode,
                    legacy_output_root=str(cfg.get("output_root")) if mode == "legacy" else None,
                    config_pins=pins, config_spec_sha256=spec_sha)


# --- subset.json --------------------------------------------------------------------------------------------------
def read_subset_json(ref: L.DatasetRef) -> dict:
    """data/<v>/subsets/<s>/subset.json (the subset spec copy with its pinned list facts)."""
    p = ref.subset_json
    if not p.is_file():
        raise InputError(f"{p}: missing (the subset's record of its pinned lists; built by dl-lidar-lai-subset)")
    d = json.loads(p.read_text())
    if (d.get("version"), d.get("subset")) != (ref.version, ref.subset):
        raise InputError(f"{p}: names {d.get('version')}/{d.get('subset')}, not {ref.version}/{ref.subset}")
    if not isinstance(d.get("lists"), Mapping):
        raise InputError(f"{p}: no 'lists' (list facts)")
    return d


def check_pinned(lists: RunLists, split: str) -> dict:
    """The ``split`` list of ``lists`` against the facts subset.json pins for it; returns the facts {n, sha256}."""
    if lists.ref is None:
        raise InputError(f"{lists.path}: not a list of the dataset layout")
    sj = read_subset_json(lists.ref)
    pinned = (sj["lists"].get(lists.name) or {}).get(split)
    if not isinstance(pinned, Mapping):
        raise InputError(f"{lists.ref.subset_json}: pins no list {lists.name}[{split}]")
    got = lists.facts(split)
    if (int(pinned.get("n", -1)), pinned.get("sha256")) != (got["n"], got["sha256"]):
        raise InputError(
            f"{lists.path}: list {split!r} has n={got['n']} sha256={got['sha256'][:12]}, but "
            f"{lists.ref.subset_json} pins n={pinned.get('n')} sha256={str(pinned.get('sha256'))[:12]}: the list file "
            f"is not the subset's (never re-sorted or edited)")
    if lists.config_spec_sha256 is not None and lists.config_spec_sha256 != sj.get("spec_sha256"):
        raise InputError(
            f"the config's dataset_definition.subset_spec_sha256 {lists.config_spec_sha256[:12]} != "
            f"{lists.ref.subset_json} spec_sha256 {str(sj.get('spec_sha256'))[:12]}: the run resolved another subset "
            f"(data root {lists.ref.root}; check ${L.DATA_ROOT_ENV} and dataset.root)")
    cp = ((lists.config_pins or {}).get(lists.name) or {}).get(split)
    if isinstance(cp, Mapping) and (int(cp.get("n", -1)), cp.get("sha256")) != (got["n"], got["sha256"]):
        raise InputError(
            f"{lists.path}: list {split!r} has n={got['n']} sha256={got['sha256'][:12]}, but the config's "
            f"dataset_definition.lists pins n={cp.get('n')} sha256={str(cp.get('sha256'))[:12]}: the run resolved "
            f"other data than the config was made for (data root {lists.ref.root}; check ${L.DATA_ROOT_ENV} and "
            "dataset.root)")
    return got


# --- zarr stores --------------------------------------------------------------------------------------------------
def zarr_store_path(cfg: Mapping, lists: RunLists, split: str) -> Path:
    """The packed store of a split: the subset's zarr/<split>/store.zarr (layout), else the literal output_root path."""
    if lists.ref is not None:
        return lists.ref.zarr_store(split)
    return Path(cfg["output_root"]) / cfg["samples"]["output_subdir"] / "zarr" / split / L.STORE_NAME


def check_store_info(lists: RunLists, split: str, store: Path) -> dict:
    """A layout store against its store_info.json and the run's list; returns the validated store_info."""
    ref = lists.ref
    if ref is None:
        raise InputError(f"{store}: not a store of the dataset layout")
    p = Path(store).parent / L.STORE_INFO
    if not p.is_file():
        raise InputError(f"{p}: missing (every layout store has a store_info.json; pack with dl-lidar-lai-pack-zarr)")
    info = S.validate_store_info(json.loads(p.read_text()), where=str(p))
    if (info["version"], info["subset"], info["split"]) != (ref.version, ref.subset, split):
        raise InputError(f"{p}: describes {info['version']}/{info['subset']}/{info['split']}, "
                         f"not {ref.version}/{ref.subset}/{split}")
    want_file = f"subsets/{ref.subset}/{lists.name}"
    if info["list"]["file"] != want_file:
        raise InputError(f"{p}: was packed from {info['list']['file']}, the run reads {want_file}")
    got = lists.facts(split)
    if (info["list"]["n"], info["list"]["sha256"]) != (got["n"], got["sha256"]):
        raise InputError(
            f"{p}: packed from a list with n={info['list']['n']} sha256={info['list']['sha256'][:12]}, the run's "
            f"{split} list has n={got['n']} sha256={got['sha256'][:12]}: re-pack the subset, never train on a store "
            f"of another list")
    import zarr

    n = int(zarr.open_group(str(store), mode="r")["metadata"].attrs.get("n_samples", -1))
    if n != info["n"]:
        raise InputError(f"{store}: holds n_samples={n}, its store_info.json says n={info['n']}")
    return info


# --- outputs ------------------------------------------------------------------------------------------------------
def data_roots() -> list[str]:
    """Real paths of every data root a run output must never land in."""
    out = {os.path.realpath(L.REPO / "data"), os.path.realpath(L.data_root())}
    out.update(os.path.realpath(p) for p in L.LEGACY_DATA_PREFIXES)
    return sorted(out)


def refuse_data_dir(path: str | os.PathLike, what: str) -> None:
    """Refuse an output folder inside a data root (outputs go to runs/ or a scratch folder, never into data/)."""
    real = os.path.realpath(os.path.abspath(os.fspath(path)))
    for base in data_roots():
        if real == base or real.startswith(base.rstrip(os.sep) + os.sep):
            raise InputError(f"{what} {path}: inside the data root {base}; outputs never go into data/")


def guard_output_dir(out_dir: str | os.PathLike, *, overwrite: bool, what: str,
                     names: Iterable[str] = EVAL_OUTPUTS) -> None:
    """Refuse to overwrite an existing output folder (runs/<exp>/eval, random_forest/) unless ``overwrite``."""
    d = Path(out_dir)
    present = [n for n in names if (d / n).exists()]
    if present and not overwrite:
        raise InputError(f"{what} {d} already holds {', '.join(present)}: refusing to overwrite it (pass --overwrite, "
                         f"or --out-dir <another folder>)")


# --- provenance ---------------------------------------------------------------------------------------------------
def _safe(fn, default=None):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - provenance never fails a run
        return f"<error: {exc.__class__.__name__}: {exc}>" if default is None else default


def _version_spec_facts(ref: L.DatasetRef) -> dict:
    """The version record (VERSION.json) and the spec in git, compared with ``specs.same_spec`` (never by file hash)."""
    vj_path = ref.version_json
    out: dict[str, Any] = {"version_json": str(vj_path), "version_json_sha256": _sha256_file(vj_path)}
    vj = json.loads(vj_path.read_text()) if vj_path.is_file() else None
    if vj is not None:
        out["spec_file"] = vj.get("spec_file")
        out["spec_sha256"] = vj.get("spec_sha256")
        out["contract_sha256"] = vj.get("contract_sha256")
    repo = S.version_spec_path(ref.version)
    out["repo_spec_file"] = str(repo)
    if repo.is_file():
        spec = S.parse_version(repo.read_bytes(), where=str(repo))
        out["repo_spec_sha256"] = _sha256_file(repo)
        out["repo_contract_sha256"] = S.contract_sha256(spec)
        out["same_spec"] = bool(vj is not None and isinstance(vj.get("spec"), Mapping) and S.same_spec(spec, vj["spec"]))
    else:
        out["repo_spec_sha256"] = None
        out["same_spec"] = None
    return out


def provenance(cfg: Mapping, lists: RunLists, *, stores: Mapping[str, Path] | None = None) -> dict:
    """What a run read: version, subset, spec hashes (same_spec/contract), list sha256s and the stores it used."""
    out: dict[str, Any] = {
        "mode": lists.mode,
        "list_file": {"path": str(lists.path), "name": lists.name, "sha256": _sha256_file(lists.path)},
    }
    if lists.ref is None:
        out["output_root"] = cfg.get("output_root")
        return out
    ref = lists.ref
    out.update({
        "version": ref.version, "subset": ref.subset, "root": str(ref.root),
        "version_dir": str(ref.version_dir), "subset_dir": str(ref.subset_dir),
        "legacy_output_root": lists.legacy_output_root,
        "lists": {k: lists.facts(k) for k in (lists.data.get("files") or {})},
    })
    sj = _safe(lambda: read_subset_json(ref))
    if isinstance(sj, Mapping):
        out["subset_spec"] = {"subset_json": str(ref.subset_json), "spec_file": sj.get("spec_file"),
                              "spec_sha256": sj.get("spec_sha256"),
                              "lifecycle": (sj.get("spec") or {}).get("lifecycle"),
                              "pinned_lists": sj.get("lists", {}).get(lists.name)}
    else:
        out["subset_spec"] = sj
    out["version_spec"] = _safe(lambda: _version_spec_facts(ref))
    if stores:
        st: dict[str, Any] = {}
        for split, store in stores.items():
            ip = Path(store).parent / L.STORE_INFO
            info = _safe(lambda: json.loads(ip.read_text())) if ip.is_file() else None
            st[split] = {"path": str(store), "exists": Path(store).exists(), "store_info": str(ip),
                         "store_info_sha256": _sha256_file(ip)}
            if isinstance(info, Mapping):
                st[split].update({"n": info.get("n"), "list_sha256": (info.get("list") or {}).get("sha256"),
                                  "content_sha256": (info.get("files") or {}).get("content_sha256"),
                                  "hardlinked_with": info.get("hardlinked_with")})
        out["stores"] = st
    return out
