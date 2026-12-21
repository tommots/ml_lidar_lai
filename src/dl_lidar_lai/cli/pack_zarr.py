"""CLI: pack the per-sample NPZ files of each split into a single Zarr store.

Usage::

    dl-lidar-lai-pack-zarr --config <cfg naming dataset: {version, subset}> --out <new scratch folder> [--splits ...]

Synthetic subsets (``dataset: {version, subset}``, or an archived run config whose legacy ``output_root`` the name
map of ``data.layout`` resolves): the list of each split is data/<v>/subsets/<s>/splits.json, read in list order;
the pack parameters are the subset spec's ``pack`` block (subset.json). Each split becomes ``<target>/<split>/store.zarr`` with a
``store_info.json`` sidecar beside it (version, subset, split, n, list sha256, pack, attrs, content hash; see
``dl_lidar_lai.data.specs.validate_store_info``):

* without ``--out``, the subset's own folder data/<v>/subsets/<s>/zarr/ (``dataset.version`` required; a legacy
  ``output_root`` is read-only): the writer guards, data/<v>/.lock and the environment guard of
  ``dl_lidar_lai.data.build``, then the new store_info.json files are recorded in checks/records.sha256, the
  integrity pins and the VERSION.json append log (``build.additive_update``; the version spec of ``--specs-root``
  is updated when it exists). An existing store is refused; a frozen version is never packed in place, a frozen
  subset of a built version (the subsets of v1) only into a new store of a split without one, once every entry of
  its list exists;
* ``--out DIR`` writes a verification copy: DIR must not exist and must lie outside every data root.
  ``--subset-dir D`` reads subset.json and splits.json from D (a folder built with ``dl-lidar-lai-subset build
  --out D``), with ``--out`` only.

A store is never skipped because its sample count matches, never auto-appended, and never deleted outside the
temporary folder this run created (``pack_subset``).

A data root outside the layout (``output_root`` with ``samples.output_subdir``) uses
``<output_root>/<samples.output_subdir>/zarr/<split>/store.zarr`` and the flags ``--append``,
``--overwrite``, ``--drop-stand`` and ``--drop-augmentation``. An existing store there is an error unless one of them
is given; ``--overwrite`` removes only that store folder (never a symlink, never a store with hard-linked files).

Once packed, set ``data.storage: zarr`` in the training config; ``data.storage: npz`` reads the same lists from the
NPZ files (same order, same per-sample RNG).

Resource use:
    Streaming writer; RAM bounded by the chunk size. BLAS / OMP / blosc thread pools are capped to 1 in the parent
    so even at high ``--workers`` we stay well within the 40-core budget.
"""
from __future__ import annotations

import os
import shutil
import sys
import warnings
from pathlib import Path

from ..data import layout as L
from ..data.pack_zarr import PackError, drop_from_zarr, pack_split_to_zarr, pack_subset
from ..data.specs import SpecError
from ..splits.stand_split import load_splits
from ..utils.config import resolve_n_z
from ..utils.io import ensure_dir
from ..utils.logging_utils import get_logger
from ._common import base_parser, bootstrap
from ._pool import _push_thread_caps_into_env

_log = get_logger(__name__)

# Zarr V3 hasn't finalized the spec for fixed-length unicode strings yet, but
# zarr-python 3.x reads/writes them stably. We use them for sample/stand IDs
# (much faster than vlen-utf8 for our small strings) and silence the noisy
# per-array warning to keep overnight pack runs readable.
try:
    from zarr.errors import UnstableSpecificationWarning  # type: ignore
    warnings.filterwarnings("ignore", category=UnstableSpecificationWarning)
except Exception:  # pragma: no cover - older zarr without the warning class
    pass

_LITERAL_ONLY_FLAGS = ("append", "overwrite", "drop_stand", "drop_augmentation")


def _hardlinked_files(store_path: Path) -> list[str]:
    """Regular files below a store with more than one name (a hard-linked twin of another store)."""
    out = []
    for dp, _dns, fns in os.walk(store_path, followlinks=False):
        for n in fns:
            p = Path(dp) / n
            if os.lstat(p).st_nlink > 1:
                out.append(str(p))
                if len(out) >= 3:
                    return out
    return out


def _pack_subset(args, cfg: dict) -> int:
    """Synthetic subset: a verification copy into --out (see the module docstring)."""
    used = [f"--{f.replace('_', '-')}" for f in _LITERAL_ONLY_FLAGS if getattr(args, f)]
    if used:
        _log.error("%s: not for a dataset subset (its stores are packed whole from the subset's list, in list order)",
                   ", ".join(used))
        return 2
    ref = L.ref_from_cfg(cfg)
    n_z = resolve_n_z(cfg) if (cfg.get("samples") or {}).get("max_height_m") else None
    if args.out:
        try:
            done = pack_subset(ref, args.splits or None, out=Path(args.out), workers=args.workers,
                               chunk_samples=args.chunk_samples, n_z=n_z, allow_env_drift=args.allow_env_drift,
                               subset_dir=Path(args.subset_dir) if args.subset_dir else None, log=_log.info)
        except (PackError, L.LayoutError, SpecError, OSError) as e:
            _log.error("pack-zarr: %s: %s", type(e).__name__, e)
            return 2
        for split, r in done.items():
            _log.info("split %r packed: %s (store_info %s)", split, r["store"], r["store_info"])
        return 0
    if args.subset_dir:
        _log.error("--subset-dir needs --out (a subset folder built elsewhere is packed into a copy)")
        return 2
    return _pack_in_place(args, cfg, n_z)


def _pack_in_place(args, cfg: dict, n_z: int | None) -> int:
    """The subset's own zarr/ folder: writer guards, a build session (version lock, preflight, journal), env guard,
    then the version records. When a split fails, the splits packed before it are still recorded (the
    message names the rest, for --splits); a pack that was killed is resumed by running it again (its published
    stores are recorded once their store_info.json matches the list, its partial folders are removed)."""
    import json

    from ..data import build as B
    from ..data import specs as S

    done: dict[str, dict] = {}
    ref = None
    try:
        ref = B.ref_for_writer(cfg)          # dataset.version required; a legacy output_root is refused
        B.check_writer(ref)                  # legacy roots, smoke runs, frozen versions
        spec_path = S.version_spec_path(ref.version, args.specs_root)
        if spec_path.is_file():
            B.check_specs_root(spec_path)
            why = B.spec_disagreement(ref, B.read_version_json(ref),
                                      S.parse_version(spec_path.read_bytes(), where=str(spec_path)), spec_path)
            if why:                          # before any write
                raise B.Refused(f"{why}; nothing was written")
        else:
            _log.warning("no version spec %s: only VERSION.json gets the new integrity pins", spec_path)
        with B.build_session(ref, f"pack {ref.version}/{ref.subset}", cmd=" ".join(sys.argv)) as sess:
            vj = B.read_version_json(ref)
            env = B.check_env(vj, allow_drift=args.allow_env_drift)
            splits = list(args.splits) if args.splits else None
            if sess.resume:
                splits = _adopt_published(ref, splits, done)
            failure: BaseException | None = None
            if splits is None or splits:
                try:
                    pack_subset(ref, splits, lock_held=True, workers=args.workers, chunk_samples=args.chunk_samples,
                                n_z=n_z, allow_env_drift=True, log=_log.info, progress=done)
                except BaseException as e:   # noqa: BLE001 - the finished splits are recorded first, then re-raised
                    failure = e
            if done:
                written = {ref.relativize(r["store_info"]): "generated" for r in done.values()}
                ev = B.additive_update(
                    ref, written=written, session=sess,
                    event={"event": "subset packed", "subset": ref.subset, "by": "dl-lidar-lai-pack-zarr",
                           "what": {s: {"n": r["info"]["n"], "content_sha256": r["info"]["files"]["content_sha256"]}
                                    for s, r in done.items()},
                           **({"failed": f"{type(failure).__name__}: {failure}"} if failure is not None else {})},
                    version_spec_path=spec_path if spec_path.is_file() else None, env=env)
                _log.info("version records updated: %s", ev["integrity"])
            if failure is not None:
                raise failure
    except (B.BuildError, PackError, L.LayoutError, SpecError, OSError, json.JSONDecodeError) as e:
        _log.error("pack-zarr: %s: %s", type(e).__name__, e)
        if done and ref is not None:
            rest = [k for k in L.SPLITS if k not in done]
            _log.error("pack-zarr: the finished split(s) %s are recorded; pack the rest with --splits %s",
                       sorted(done), ",".join(rest))
        return 2
    for split, r in done.items():
        _log.info("split %r packed: %s (store_info %s)", split, r["store"], r["store_info"])
    return 0


def _adopt_published(ref, splits: list[str] | None, done: dict) -> list[str]:
    """A resumed pack: the stores its interrupted run published (store.zarr in place, so complete) go into ``done``
    once their store_info.json (written now if the run stopped before it) matches the subset's list; returns the
    splits still to pack. A store_info.json that does not match is refused."""
    import json

    from ..data import specs as S
    from ..data.pack_zarr import _subset_record, _write_noclobber, make_store_info, store_pack_params

    record = _subset_record(ref)
    lists = json.loads(ref.splits_file.read_text())["files"]
    pinned = record["lists"][L.SPLITS_FILE]
    targets = list(splits) if splits else [k for k in L.SPLITS if lists.get(k)]
    rest = []
    for split in targets:
        store, info_path = ref.zarr_store(split), ref.store_info(split)
        if not store.is_dir():
            rest.append(split)
            continue
        if info_path.is_file():
            info = S.validate_store_info(json.loads(info_path.read_text()), where=str(info_path))
        else:
            info = make_store_info(ref, split, list(lists[split]), store, spec_sha256=record["spec_sha256"],
                                   pack=store_pack_params(store))
            _write_noclobber(info_path, (json.dumps(info, indent=2) + "\n").encode())
        want = pinned.get(split) or {}
        if (info["list"]["n"], info["list"]["sha256"]) != (want.get("n"), want.get("sha256")) \
                or info["spec_sha256"] != record["spec_sha256"]:
            raise PackError(f"{info_path}: does not match the subset's {split} list; inspect it")
        done[split] = {"store": store, "store_info": info_path, "info": info}
        _log.info("resume: the interrupted run published %s (n=%d); recorded", store, info["n"])
    return rest


def _pack_literal(args, cfg: dict) -> int:
    """A data root outside the layout: ``<output_root>/<samples.output_subdir>/zarr/``, without destructive defaults."""
    if args.append and args.overwrite:
        _log.error("--append and --overwrite are mutually exclusive")
        return 2
    if args.out:
        _log.error("--out is for dataset subsets (dataset: {version, subset})")
        return 2
    output_root = Path(cfg["output_root"])
    real_out = os.path.realpath(output_root)
    for base in {os.path.realpath(L.REPO / "data"), os.path.realpath(L.data_root()),
                 *(os.path.realpath(p) for p in L.LEGACY_DATA_PREFIXES)}:
        if real_out == base or real_out.startswith(base.rstrip(os.sep) + os.sep):
            _log.error("output_root %s lies in the data root %s: synthetic data there is addressed as "
                       "dataset: {version, subset} (packed by dl-lidar-lai-subset build --pack)", output_root, base)
            return 2
    samples_root = output_root / cfg["samples"]["output_subdir"]
    splits_path = samples_root / cfg["splits"]["output_file"]
    splits = load_splits(splits_path)
    n_z = resolve_n_z(cfg)

    out_root = samples_root / "zarr"
    ensure_dir(out_root)

    target_splits = args.splits or list(splits["files"].keys())
    failures: list[tuple[str, str]] = []
    chunk_samples = int(args.chunk_samples or 256)
    for split in target_splits:
        files = splits["files"].get(split, [])
        if not files:
            _log.warning("split %r is empty; skipping", split); continue
        out_dir = out_root / split
        store_path = out_dir / "store.zarr"
        if os.path.islink(store_path) or (os.path.lexists(store_path)
                                           and os.path.realpath(store_path) != os.path.abspath(store_path)):
            _log.error("split %r: %s is (or lies under) a symlink; a store is never written through a link",
                       split, store_path)
            failures.append((split, "symlinked store")); continue
        existed = store_path.exists()
        if existed and not (args.append or args.overwrite or args.drop_stand or args.drop_augmentation):
            _log.error("split %r: %s exists. pack-zarr never skips a store by its sample count and never "
                       "auto-appends: pass --append (add the missing samples) or --overwrite (re-pack)",
                       split, store_path)
            failures.append((split, "store exists")); continue
        if args.overwrite and existed:
            linked = _hardlinked_files(store_path)
            if linked:
                _log.error("split %r: %s holds hard-linked files (%s ...); refusing to remove it",
                           split, store_path, linked[0])
                failures.append((split, "hard-linked store")); continue
            _log.info("removing existing store %s (--overwrite)", store_path)
            shutil.rmtree(store_path)
            existed = False

        # Optional drop pass before any new appends.
        if (args.drop_stand or args.drop_augmentation) and existed:
            _log.info("split %r: dropping stands=%s augmentations=%s from %s",
                      split, args.drop_stand, args.drop_augmentation, store_path)
            try:
                _, n_drop = drop_from_zarr(
                    store_path,
                    drop_stand_ids=args.drop_stand,
                    drop_augmentations=args.drop_augmentation,
                    chunk_samples=chunk_samples,
                )
                _log.info("split %r: dropped %d samples", split, n_drop)
            except Exception as e:  # noqa: BLE001
                _log.exception("split %r: drop failed: %s", split, e)
                failures.append((split, f"drop: {type(e).__name__}: {e}"))
                continue

        do_append = existed and bool(args.append or args.drop_stand or args.drop_augmentation)
        _log.info("packing split %r: %d samples -> %s (chunk=%d, workers=%d, append=%s)",
                  split, len(files), out_dir, chunk_samples, args.workers, do_append)
        try:
            store = pack_split_to_zarr(
                files, out_dir, n_z=n_z,
                chunk_samples=chunk_samples,
                num_workers=args.workers,
                append=do_append,
            )
            _log.info("split %r packed: %s", split, store)
        except Exception as e:  # noqa: BLE001
            _log.exception("split %r failed: %s", split, e)
            failures.append((split, f"{type(e).__name__}: {e}"))
            if not existed and store_path.exists():
                # Only a store this run created from nothing; an appended-to store is kept for inspection.
                _log.info("cleaning up partial store %s", store_path)
                shutil.rmtree(store_path, ignore_errors=True)

    if failures:
        _log.error("pack-zarr finished with %d failure(s): %s", len(failures), failures)
        return 1
    return 0


def main() -> int:
    parser = base_parser("Pack the per-sample NPZ files of each split into a single Zarr store.")
    parser.add_argument("--splits", nargs="*", default=None,
                        help="Subset of split names to pack (default: every non-empty split of the list file).")
    parser.add_argument("--out", default=None, metavar="DIR",
                        help="Dataset subsets: write a verification copy DIR/<split>/store.zarr + store_info.json. "
                             "DIR must not exist and must lie outside every data root.")
    parser.add_argument("--subset-dir", default=None, metavar="DIR",
                        help="With --out: read subset.json and splits.json from DIR (a subset folder built with "
                             "dl-lidar-lai-subset build --out DIR); entries resolve against data/<version>/.")
    parser.add_argument("--specs-root", default=None, metavar="DIR",
                        help="Packing in place: the dataset specs root whose <version>.yaml gets the new integrity "
                             "pins (default configs/datasets).")
    parser.add_argument("--chunk-samples", type=int, default=None,
                        help="Samples per Zarr chunk (and per RAM batch). Dataset subsets: must equal the subset's "
                             "pack.chunk_samples (the default). Other roots: default 256.")
    parser.add_argument("--workers", type=int, default=8,
                        help="Threads used to read NPZ samples in parallel within each chunk (max 16).")
    parser.add_argument("--allow-env-drift", action="store_true",
                        help="Dataset subsets: pack although numpy/zlib/zarr/numcodecs differ from the version's pins "
                             "(reported in the log; a --out copy only reports the drift).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Other roots only: re-pack a split whose store exists (removes that store folder; "
                             "refused for a symlink or a store with hard-linked files). Mutually exclusive with --append.")
    parser.add_argument("--append", action="store_true",
                        help="Other roots only: if a store already exists, append only NPZs whose "
                             "(stand_id, sample_id) is not yet in the store.")
    parser.add_argument("--drop-stand", action="append", default=[], metavar="STAND_ID",
                        help="Other roots only: before packing, drop all rows of this stand from the store. "
                             "Triggers a one-time rewrite. Can be repeated.")
    parser.add_argument("--drop-augmentation", action="append", default=[], metavar="AUG_TAG",
                        help="Other roots only: before packing, drop all rows whose 'augmentation' field "
                             "matches this tag. Triggers a one-time rewrite. Can be repeated.")
    args = parser.parse_args()
    cfg = bootstrap(args)

    # Cap BLAS / blosc / numexpr / OMP in this single-process writer so the
    # overnight run cannot quietly grab all 128 cores via library defaults.
    _push_thread_caps_into_env()
    os.environ["BLOSC_NTHREADS"] = "1"

    if L.is_layout_cfg(cfg):
        return _pack_subset(args, cfg)
    return _pack_literal(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
