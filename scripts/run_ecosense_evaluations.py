#!/usr/bin/env python
"""Evaluate checkpoints and baselines on the ecosense benchmark, one after another.

Runs each evaluation as its own subprocess on one dedicated GPU, so the models
never compete for GPU memory and a crash in one cannot take the batch down.
Prints a per-job timing table at the end and writes it as CSV.

    # what would run, and what is already done (no work, no GPU)
    python scripts/run_ecosense_evaluations.py --dry-run \\
        --runs v2_foliage_max75_zshift_exp21d_feature_mlp \\
        --rf-configs configs/generated/exp21/v2_foliage_max75_zshift_exp21b_baselines.yaml

    # the real thing, in a tmux session
    python scripts/run_ecosense_evaluations.py --gpu 0 --runs <run> ... \\
        --rf-configs <baselines config> ... 2>&1 | tee eval.log

Jobs, in order, all on the ECOSENSE data of --config (default configs/ecosense.yaml):
    1. the checkpoints runs/<run>/best.pt of --runs, in the given order
    2. the Random Forests of the baselines configs of --rf-configs (none by default)
    3. Beer-Lambert (left out with --skip-beer-lambert)

--runs is required. Given without names, it evaluates no checkpoint, so a call
can score Random Forests alone. Runs that do not exist yet, and baselines
configs that cannot be loaded (the file or one of its includes is missing), are
reported as MISSING and skipped, so this script can be run repeatedly as
training finishes. Evaluations whose `summary.json` already exists are reported
as DONE and skipped unless `--force` is given.

Two optional pass-throughs to the evaluation CLI (both off by default):
    --cli-log-dir DIR   each job's CLI log goes to DIR/<label>/ instead of the
                        CLI's default folder, <repo>/logs/ecosense-evaluate/
    --rf-cpu-limit N    --cpu-limit N for the Random-Forest jobs (n_jobs of the forests;
                        1 is ~3x faster for one-sample predictions, identical results,
                        see scripts/run_ecosense_mixed_conifer_inference.py)
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PYBIN = sys.executable  # the evaluations run in the interpreter of this script
EVAL_CLI = "ml_lidar_lai.cli.ecosense_evaluate"


def training_state(run_dir: Path) -> tuple[str, str]:
    """Return ``(state, detail)`` for a training run directory.

    ``state`` is ``'completed'``, ``'incomplete'`` or ``'absent'``.

    A ``best.pt`` appears as soon as the first epoch improves, so its mere
    existence says nothing about whether training finished — evaluating on it
    would silently score a half-trained model. ``run_manifest.json`` carries an
    explicit ``status`` ('running' / 'completed'), which is the real signal.
    """
    import json
    if not (run_dir / "best.pt").exists():
        return "absent", f"no best.pt in {run_dir}"
    manifest = run_dir / "run_manifest.json"
    if not manifest.exists():
        return "incomplete", "no run_manifest.json (cannot confirm training finished)"
    try:
        status = str(json.loads(manifest.read_text()).get("status", "")).lower()
    except Exception as e:  # noqa: BLE001
        return "incomplete", f"unreadable run_manifest.json ({e})"
    if status == "completed":
        return "completed", ""
    # Add the epoch count when we can, so the message is actionable.
    epochs = ""
    try:
        hist = json.loads((run_dir / "history.json").read_text())
        n = len(hist) if isinstance(hist, list) else len(next(iter(hist.values())))
        import yaml
        cfg = yaml.safe_load((run_dir / "config_resolved.yaml").read_text())
        epochs = f", epoch {n}/{(cfg.get('train') or {}).get('epochs', '?')}"
    except Exception:  # noqa: BLE001
        pass
    return "incomplete", f"training status={status!r}{epochs}"


def policy_mismatch(summary_path: Path, cfg: dict) -> str:
    """Return a description of how an existing result's ground-truth policy
    differs from the current config, or "" when it matches.

    An existing `summary.json` only proves that some evaluation ran — not that
    it used today's settings. Mixing results produced under different
    ground-truth policies into one comparison table is silently wrong, so a
    stale result is re-run rather than skipped.
    """
    import json
    try:
        s = json.loads(summary_path.read_text())
    except Exception:  # noqa: BLE001
        return "unreadable summary.json"
    ev = cfg.get("eval") or {}
    lt_cfg = ev.get("longterm_dhp") or {}
    gi_s = ev.get("ground_truth_interpolation") or {}
    lt_s = s.get("longterm_dhp") or {}
    gi_l = lt_cfg.get("ground_truth_interpolation") or {}

    def _d(v):
        return None if v is None else str(v)

    checks = [
        ("longterm.series_end", _d(lt_s.get("series_end")), _d(lt_cfg.get("series_end"))),
        ("longterm.incomplete_period_baseline",
         str(lt_s.get("incomplete_period_baseline", "own")),
         str(lt_cfg.get("incomplete_period_baseline", "own"))),
        ("longterm.extrapolate",
         _d(lt_s.get("ground_truth_extrapolation")),
         _d(bool(gi_l.get("extrapolate", False)))),
        ("longterm.max_gap_days",
         _d(lt_s.get("ground_truth_max_gap_days")), _d(gi_l.get("max_gap_days"))),
        ("buffer_radius_m",
         _d((s.get("aggregation") or {}).get("buffer_radius_m")),
         _d(ev.get("buffer_radius_m"))),
        ("date_range",
         _d((s.get("date_range") or {})), _d({k: str(v) for k, v in (ev.get("date_range") or {}).items()})),
    ]
    diffs = [f"{name}: result={was!r} != config={now!r}"
             for name, was, now in checks if was != now]
    return "; ".join(diffs)


def _load(cfg_path: str):
    from ml_lidar_lai.utils.config import load_config
    return load_config(str(REPO / cfg_path) if not Path(cfg_path).is_absolute() else cfg_path)


def _out_subdir(cfg: dict, source_label: str) -> str:
    from ml_lidar_lai.cli.ecosense_evaluate import _build_out_subdir_name
    eco_eval = cfg.get("eval") or {}
    return str(eco_eval.get("out_subdir") or _build_out_subdir_name(cfg, source_label))


def build_jobs(cfg_path: str, *, runs: list[str],
               rf_configs: list[str] | None = None,
               skip_beer_lambert: bool = False,
               device: str = "cuda:0",
               cli_log_dir: str | None = None,
               rf_cpu_limit: int | None = None):
    """Return the ordered job list, one dict per job (label, kind, requires, argv, out).

    ``runs`` names the run folders under runs/ (or absolute run paths) whose
    ``best.pt`` is evaluated; ``rf_configs`` lists the baselines configs of the
    Random Forests. Either may be empty. A baselines config that cannot be loaded
    becomes a job with a ``missing`` reason, which main() reports as MISSING.
    """
    cfg = _load(cfg_path)
    jobs = []

    def _log_args(label: str) -> list[str]:
        # --cli-log-dir: one CLI log folder per job (absent by default).
        if not cli_log_dir:
            return []
        return ["--log-dir", str(Path(cli_log_dir) / label.replace("/", "_"))]

    # ---- 1. deep checkpoints ----------------------------------------------
    sub_cut = _out_subdir(cfg, "cut")
    for run in runs:
        run_dir = REPO / "runs" / run
        jobs.append({
            "label": run,
            "kind": "checkpoint",
            "requires": run_dir / "best.pt",
            "run_dir": run_dir,
            # Each job runs with CUDA_VISIBLE_DEVICES=<--gpu>, so exactly one
            # device is visible and it is always renumbered to index 0. The
            # config's hardware.devices is a physical id (configs/ecosense.yaml
            # says [2]), which under that mask resolves to an invalid ordinal.
            # Passing --device explicitly bypasses the config lookup in
            # validation.eval.run_inference and keeps the two consistent.
            "argv": ["--config", cfg_path, "--checkpoint", str(run_dir / "best.pt"),
                     "--device", device, *_log_args(run)],
            "out": run_dir / sub_cut,
        })

    # ---- 2. Random Forest -------------------------------------------------
    for bcfg in rf_configs or []:
        try:
            b = _load(bcfg)
        except FileNotFoundError as e:
            # The config or one of its includes is missing. Includes are resolved
            # relative to the including file, then to the current folder.
            jobs.append({"label": f"random_forest[{bcfg}]", "kind": "random_forest",
                         "requires": None, "argv": [], "out": None,
                         "missing": f"cannot load {bcfg}: {e}"})
            continue
        exp = str((b.get("experiment") or {}).get("name", "?"))
        rf_dir = REPO / str((b.get("experiment") or {}).get("output_dir", "runs")) / exp / "random_forest"
        jobs.append({
            "label": f"random_forest[{exp}]",
            "kind": "random_forest",
            "requires": rf_dir / "model.joblib",
            "argv": ["--config", cfg_path, "--baseline", "random_forest",
                     "--baselines-config", bcfg, *_log_args(f"random_forest[{exp}]"),
                     *(["--cpu-limit", str(int(rf_cpu_limit))] if rf_cpu_limit else [])],
            "out": rf_dir / _out_subdir(cfg, "cut"),
        })

    # ---- 3. Beer-Lambert --------------------------------------------------
    def _bl_job(path: str, tag: str):
        c = _load(path)
        b = c.get("baselines") or {}
        out_root = (REPO / str(b.get("output_dir", "runs"))
                    / str(b.get("experiment_name", "ecosense_baselines"))
                    / "beer_lambert")
        return {
            "label": f"beer_lambert[{tag}]",
            "kind": "beer_lambert",
            "requires": None,
            "argv": ["--config", path, "--baseline", "beer_lambert",
                     *_log_args(f"beer_lambert[{tag}]")],
            "out": out_root / _out_subdir(c, "raw"),
        }

    if not skip_beer_lambert:
        jobs.append(_bl_job(cfg_path, "new-data"))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=0,
                    help="Physical GPU index to pin every job to (default 0).")
    ap.add_argument("--config", default="configs/ecosense.yaml")
    ap.add_argument("--dry-run", action="store_true",
                    help="List the jobs and their status; run nothing.")
    ap.add_argument("--force", action="store_true",
                    help="Re-run evaluations whose summary.json already exists.")
    ap.add_argument("--only", nargs="*", default=None,
                    help="Filter on the job label. A term that exactly equals a "
                         "label selects only that job; otherwise it is matched "
                         "as a substring. (Needed because e.g. "
                         "'v2_foliage_max75_zshift_exp21' is a prefix of exp21a/c/d/...)")
    ap.add_argument("--skip-beer-lambert", action="store_true",
                    help="Skip the Beer-Lambert job. It is a physics baseline on the "
                         "ecosense data and does not depend on any trained model, so "
                         "it needs re-running only if that data changes.")
    ap.add_argument("--runs", nargs="*", required=True, metavar="RUN",
                    help="Required. Run folders under runs/ (or absolute run paths) "
                         "whose best.pt to evaluate, in this order. Given without "
                         "names, no checkpoint is evaluated.")
    ap.add_argument("--rf-configs", nargs="*", default=[], metavar="CONFIG",
                    help="Baselines configs of the Random Forests to evaluate; each "
                         "forest is read from runs/<experiment.name>/random_forest/"
                         "model.joblib. Default: none.")
    ap.add_argument("--device", default="cuda:0",
                    help="torch device passed to each checkpoint job. Because every "
                         "job is masked to a single GPU via CUDA_VISIBLE_DEVICES, the "
                         "visible index is always 0 regardless of --gpu, so the "
                         "default is correct and should rarely be changed.")
    ap.add_argument("--ignore-stale", action="store_true",
                    help="Treat an existing result as DONE even when it was "
                         "produced under a different ground-truth policy than "
                         "the current config. Off by default: mixing policies "
                         "in one comparison table is silently wrong.")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="Evaluate checkpoints whose training has NOT finished "
                         "(run_manifest.json status != 'completed'). Off by "
                         "default: best.pt exists from the first improving "
                         "epoch, so this would silently score a half-trained "
                         "model.")
    ap.add_argument("--continue-on-error", action="store_true",
                    help="Keep going after a failing job (default: stop).")
    ap.add_argument("--log-dir", default=None,
                    help="Default: runs/_logs/ecosense_eval_<timestamp>")
    ap.add_argument("--cli-log-dir", default=None,
                    help="Pass --log-dir <DIR>/<label> to every evaluation CLI call "
                         "(default: off, the CLI's own log folder "
                         "<repo>/logs/ecosense-evaluate/).")
    ap.add_argument("--rf-cpu-limit", type=int, default=None,
                    help="Pass --cpu-limit N to the Random-Forest jobs (forest n_jobs; 1 is "
                         "~3x faster for one-sample predictions with identical results). "
                         "Default: off, the baselines config's hardware.cpu_limit.")
    args = ap.parse_args()

    sys.path.insert(0, str(REPO / "src"))
    jobs = build_jobs(args.config,
                      runs=args.runs, rf_configs=args.rf_configs,
                      skip_beer_lambert=args.skip_beer_lambert,
                      device=args.device,
                      cli_log_dir=args.cli_log_dir,
                      rf_cpu_limit=args.rf_cpu_limit)
    if args.only:
        labels = {j["label"] for j in jobs}
        keep = []
        for j in jobs:
            for s in args.only:
                # An exact label wins over substring matching, so a run whose
                # name is a prefix of its siblings can still be selected alone.
                if (s in labels and j["label"] == s) or (s not in labels and s in j["label"]):
                    keep.append(j)
                    break
        jobs = keep

    # Classify before running so --dry-run is a complete picture.
    for j in jobs:
        j["detail"] = ""
        if j.get("missing"):
            j["status"] = "MISSING"
            j["detail"] = j["missing"]
        elif j["requires"] is not None and not Path(j["requires"]).exists():
            j["status"] = "MISSING"
            j["detail"] = f"not found: {j['requires']}"
        elif not args.force and j["out"] is not None and (Path(j["out"]) / "summary.json").exists():
            why = policy_mismatch(Path(j["out"]) / "summary.json", _load(args.config))
            if why and not args.ignore_stale:
                j["status"] = "STALE"
                j["detail"] = why
            else:
                j["status"] = "DONE"
        elif j.get("run_dir") is not None:
            state, detail = training_state(Path(j["run_dir"]))
            if state == "completed" or args.allow_incomplete:
                j["status"] = "TODO"
                j["detail"] = detail if state != "completed" else ""
            else:
                j["status"] = "TRAINING"
                j["detail"] = detail
        else:
            j["status"] = "TODO"

    todo = [j for j in jobs if j["status"] in ("TODO", "STALE")]
    print(f"\n{'STATUS':8s} {'KIND':14s} LABEL")
    print("-" * 100)
    for j in jobs:
        print(f"{j['status']:8s} {j['kind']:14s} {j['label']}")
        if j["detail"]:
            print(f"{'':23s}  -> {j['detail']}")
    print("-" * 100)
    n = lambda s: sum(1 for j in jobs if j["status"] == s)  # noqa: E731
    print(f"{len(todo)} to run ({n('STALE')} of them stale), "
          f"{n('DONE')} already evaluated, "
          f"{n('TRAINING')} still training, {n('MISSING')} missing")
    if n("STALE"):
        print("  (STALE = a result exists but was produced under a different "
              "ground-truth policy; it is re-run so the table stays consistent. "
              "--ignore-stale keeps the old numbers.)")
    if n("TRAINING"):
        print("  (re-run this command once they finish; --allow-incomplete "
              "overrides, but scores a half-trained model)")
    print()
    if args.dry_run:
        return 0
    if not todo:
        print("nothing to do")
        return 0

    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_dir = Path(args.log_dir) if args.log_dir else REPO / "runs" / "_logs" / f"ecosense_eval_{stamp}"
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"logs -> {log_dir}\nGPU  -> {args.gpu}\n")

    env = dict(os.environ)
    # Pin to one physical GPU; the eval's own `hardware.devices: [0]` then
    # refers to this one device.
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    results, t_all = [], time.perf_counter()
    for i, j in enumerate(todo, 1):
        log_path = log_dir / f"{j['label'].replace('/', '_')}.log"
        print(f"[{i}/{len(todo)}] {j['label']} ... ", end="", flush=True)
        t0 = time.perf_counter()
        with log_path.open("w") as fh:
            proc = subprocess.run(
                [PYBIN, "-m", EVAL_CLI, *j["argv"]],
                cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT,
            )
        dt = time.perf_counter() - t0
        ok = proc.returncode == 0
        print(f"{'ok' if ok else 'FAILED (rc=%d)' % proc.returncode} in {dt/60:.1f} min")
        results.append({"label": j["label"], "kind": j["kind"], "rc": proc.returncode,
                        "minutes": round(dt / 60, 2), "log": str(log_path),
                        "out": str(j["out"] or "")})
        if not ok and not args.continue_on_error:
            print(f"\nstopping: see {log_path}")
            break

    csv_path = log_dir / "timings.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["label", "kind", "rc", "minutes", "log", "out"])
        w.writeheader(); w.writerows(results)

    total = (time.perf_counter() - t_all) / 60
    print(f"\n{'MIN':>8s}  {'RC':>3s}  LABEL")
    for r in results:
        print(f"{r['minutes']:8.1f}  {r['rc']:3d}  {r['label']}")
    print(f"{total:8.1f}       TOTAL ({len(results)} job(s))")
    print(f"\ntimings -> {csv_path}")
    return 0 if all(r["rc"] == 0 for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
