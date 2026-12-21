#!/usr/bin/env python
"""Predictions of every compared method for the 9 mixed/coniferous litter traps.

The paper's ECOSENSE bundles (runs/<exp>/ecosense_validation_*) hold the 15
deciduous traps of eval.litter_traps. This driver predicts the other 9 traps of the
24-trap network (ecosense.litter_traps minus eval.litter_traps), all 38 flights,
for the 18 methods of the comparison, and stores predictions only:

    runs/ecosense_mixed_conifer_traps/<key>/predictions_per_lt_date.csv  one LAI per (trap, date)
    runs/ecosense_mixed_conifer_traps/<key>/predictions_per_sample.csv   one row per footprint
    runs/ecosense_mixed_conifer_traps/<key>/predictions_profile.npz      mean profile per (trap, date)
    runs/ecosense_mixed_conifer_traps/<key>/ecosense_config_resolved.yaml
    runs/ecosense_mixed_conifer_traps/<key>/provenance.json              model, samples, device, timings
    runs/ecosense_mixed_conifer_traps/<key>/done.json                    written last; job complete
    runs/ecosense_mixed_conifer_traps/_logs/                             one log per job, run_log.jsonl

scripts/make_table_trap_groups.py scores them, together with the paper bundles,
against the trap-group references; the evaluation CLI cannot apply the woody-offset
rule of the mixed/coniferous traps, so no metric is computed here.

Same code path as the paper
---------------------------
configs/ecosense.yaml with only eval.litter_traps replaced, through the evaluation
CLI's own functions in the same order:

    discover_sample_files -> select_buffer_samples (10.9 m canopy cylinder, 109 footprints)
      -> _evaluate_checkpoint / _evaluate_random_forest -> aggregate_per_lt_date

and the gap-fraction baseline through scripts/run_plot_gap_baseline.py itself (no
--score). The CLI functions write into run_dir / eval.out_subdir; they are handed an
absolute out_subdir inside runs/ecosense_mixed_conifer_traps/, which pathlib resolves
to itself, so no run bundle is touched. Logging goes to _logs/ there, not to the
data/validation/ecosense/logs/ file the CLI's bootstrap would append to.

Jobs (--tiers / --only / --kinds select; CPU = no GPU needed)
--------------------------------------------------------------
    tier 1  core methods     plot_gap (CPU)  exp16b (CPU)  exp16d  exp16  exp16c
    tier 2  PointNet, fusion exp16a  exp16e  exp16f  exp16g
    tier 3  ablation and     exp17  exp17b (CPU)  exp17d  exp14  exp14b (CPU)  exp14d
            all-stands set
    tier 4  deciduous set    exp15  exp15b (CPU)  exp15d
    tier 5  further runs     exp18b (CPU)  exp18d  exp18   (z-shift + LAI cap; never
                             selected by default: --tiers 5 or --only)
                             exp20b (CPU)  exp20d  exp20   (the same without the return
                             channels; idem)
                             exp21b / exp23b / exp22b (CPU), exp21d exp21 / exp23d exp23 /
                             exp22d exp22 (the v2 data of the pulse10 re-scans,
                             scripts/train_exp21.sh; idem)

--out-root DIR moves the outputs and logs (default runs/ecosense_mixed_conifer_traps);
scripts/train_exp21.sh --smoke uses it to keep a rehearsal out of runs/.

Order: all GPU jobs first, then the CPU jobs, each part in tier order (--order tier
runs strictly by tier). A Random Forest predicts one sample at a time and runs with
--rf-threads (default 1) per prediction, which is 3x faster than the 40 of the
baselines config for one-sample predictions and gives identical results.

Every job runs in its own subprocess, writes to <key>/.part and renames it only when
complete, so a re-run skips finished jobs and redoes interrupted ones (--force redoes
finished ones; the old output is kept as <key>.bak). A queue refuses to start while
another run of this script is alive (--allow-concurrent overrides it for queues with
disjoint --kinds), and a job never removes an unfinished output that a live process
is still writing.

GPU: physical GPU 2 unless --gpu N, or a single GPU named in CUDA_VISIBLE_DEVICES.
A list such as 0,1,2,3 (an exported default of all cards) is ignored, because cuda:0
would then be GPU 0.

Run from the repo root, with the project env
--------------------------------------------
    PY=python
    S=scripts/run_ecosense_mixed_conifer_inference.py

    $PY $S --dry-run                 # plan + input checks, runs nothing
    $PY $S --smoke                   # ~1 min: Feature-MLP, LT12, one flight -> _smoke/
    $PY $S                           # all pending jobs (the .sh does this under nohup)
    $PY $S --parity-check exp16d     # re-predict the 15 deciduous traps vs the paper bundle

Afterwards: $PY scripts/make_table_trap_groups.py
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_table_trap_groups as tg                                # noqa: E402
from ml_lidar_lai.utils.config import load_config                 # noqa: E402

HERE = tg.DEFAULT_PRED                    # runs/ecosense_mixed_conifer_traps (--out-root)
LOGS = HERE / "_logs"
SMOKE_DATE = "2025-07-02"                 # a leaf-on flight date inside the HDHP span
# Matches this script however it was started (relative or absolute path).
SCRIPT_TAIL = "scripts/run_ecosense_mixed_conifer_inference.py"
log = logging.getLogger("mixed_conifer_inference")


# --------------------------------------------------------------------------- #
# helpers                                                                     #
# --------------------------------------------------------------------------- #
def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _set_out_root(root: Path) -> None:
    """--out-root: where the jobs write and log (default runs/ecosense_mixed_conifer_traps)."""
    global HERE, LOGS
    HERE = Path(root).resolve()
    LOGS = HERE / "_logs"


def _rel(p: Path) -> str:
    """Repo-relative path for messages; absolute outside the repo (--out-root)."""
    try:
        return str(Path(p).relative_to(tg.REPO))
    except ValueError:
        return str(p)


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(tg.REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:                                            # pragma: no cover
        return "unknown"


def _status(out: Path, running: set | None = None) -> str:
    if (out / "done.json").is_file():
        return "done"
    if running and out.resolve() in running:
        return "running"
    if out.with_name(f".{out.name}.part").exists():
        return "interrupted"
    return "pending"


def _running_outs() -> set:
    """Output folders that a live job process is writing right now."""
    return {Path(_arg(a, "--out")).resolve() for _, a in _live_instances()
            if _arg(a, "--job") and _arg(a, "--out")}


def _live_instances() -> list[tuple[int, list[str]]]:
    """Other live processes running this script: queues and jobs (from /proc)."""
    me, found = os.getpid(), []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            raw = Path(f"/proc/{d}/cmdline").read_bytes()
        except OSError:                                          # exited meanwhile
            continue
        argv = [a.decode(errors="replace") for a in raw.split(b"\0") if a]
        if any(a.endswith(SCRIPT_TAIL) for a in argv):
            found.append((int(d), argv))
    return found


def _arg(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) \
        else None


def _inside_out_root(p: Path) -> bool:
    try:
        p.resolve().relative_to(HERE.resolve())
        return True
    except ValueError:
        return False


def _eval_cfg(traps: list[str], out_dir: Path) -> dict:
    """configs/ecosense.yaml with only the trap list and the output folder replaced."""
    cfg = copy.deepcopy(load_config(str(tg.ECOSENSE_CFG)))
    cfg["eval"]["litter_traps"] = list(traps)
    cfg["eval"]["out_subdir"] = str(out_dir.resolve())
    return cfg


def _discover(cfg: dict, traps: list[str], dates: list[str] | None):
    """Sample files of these traps, exactly as ml-lidar-lai-ecosense-evaluate picks them."""
    from ml_lidar_lai.cli.ecosense_evaluate import (
        _as_date_str, _resolve_samples_dir, _union_end, _union_start)
    from ml_lidar_lai.validation.ecosense import select_buffer_samples, spec_from_cfg
    from ml_lidar_lai.validation.eval import discover_sample_files

    ev = cfg["eval"]
    samples_dir, src_label = _resolve_samples_dir(cfg)
    dr = ev.get("date_range") or {}
    lt_cfg = ev.get("longterm_dhp") or {}
    lt_on = bool(lt_cfg.get("enabled", False))
    lt_dr = (lt_cfg.get("date_range") or {}) if lt_on else {}
    start = _union_start(dr.get("start"), lt_dr.get("start")) if lt_on \
        else _as_date_str(dr.get("start"))
    end = _union_end(dr.get("end"), lt_dr.get("end")) if lt_on else _as_date_str(dr.get("end"))
    files = discover_sample_files(samples_dir, litter_traps=traps, date_start=start,
                                  date_end=end)
    if dates:
        keep = set(dates)
        files = [f for f in files if Path(f).stem.split("__c")[0].split("_", 1)[1] in keep]
    radius = float(ev.get("buffer_radius_m", 5.3))
    files = select_buffer_samples(files, spec=spec_from_cfg(cfg), buffer_radius_m=radius)
    return files, samples_dir, src_label, radius


# --------------------------------------------------------------------------- #
# one job (runs in a subprocess)                                              #
# --------------------------------------------------------------------------- #
def run_job(key: str, out: Path, traps: list[str], device: str | None,
            dates: list[str] | None, limit: int | None, gap_workers: int,
            rf_threads: int = 1) -> None:
    m = tg.METHOD[key]
    if not _inside_out_root(out):
        raise SystemExit(f"refusing to write outside {HERE}: {out}")
    busy = [pid for pid, argv in _live_instances()
            if _arg(argv, "--job") and _arg(argv, "--out")
            and Path(_arg(argv, "--out")).resolve() == out.resolve()]
    if busy:
        raise SystemExit(f"{key} is already running in PID {busy}; leaving its output alone")
    part = out.with_name(f".{out.name}.part")
    if part.exists():
        shutil.rmtree(part)
    part.mkdir(parents=True)
    t0 = time.time()
    prov = {"key": key, "label": m.label, "kind": m.kind, "tier": m.tier,
            "traps": traps, "dates_filter": dates, "started": _now(),
            "host": socket.gethostname(), "git_commit": _git_commit(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "device": device, "python": sys.version.split()[0]}
    if m.kind == "plot_gap":
        prov.update(_job_plot_gap(part, traps, limit, gap_workers))
    else:
        prov.update(_job_model(m, part, traps, device, dates, rf_threads))
    prov["finished"] = _now()
    prov["wall_time_s"] = round(time.time() - t0, 1)
    (part / "provenance.json").write_text(json.dumps(prov, indent=2, default=str))
    (part / "done.json").write_text(json.dumps(
        {"key": key, "finished": prov["finished"], "wall_time_s": prov["wall_time_s"]}))
    if out.exists():
        bak = out.with_name(f"{out.name}.bak")
        if bak.exists():
            shutil.rmtree(bak)
        out.rename(bak)
    part.rename(out)
    log.info("job %s complete in %.0f s -> %s", key, prov["wall_time_s"], out)


def _job_model(m: tg.Method, part: Path, traps, device, dates, rf_threads: int = 1) -> dict:
    """Deep checkpoint or Random Forest, through the evaluation CLI's own functions.

    A Random Forest predicts one sample at a time. With the baselines config's
    cpu_limit of 40, every prediction dispatches its 300 trees to 40 threads, and that
    dispatch dominates: on 100 mixed/conifer samples 1 thread ran 16.6 samples/s and
    40 threads 5.0, with bit-identical predictions. `rf_threads` is
    passed as the CLI's --cpu-limit, which sets the forests' n_jobs.
    """
    from ml_lidar_lai.cli.ecosense_evaluate import (
        _evaluate_checkpoint, _evaluate_random_forest)
    from ml_lidar_lai.utils.seed import seed_all
    from ml_lidar_lai.validation.eval import aggregate_per_lt_date

    cfg = _eval_cfg(traps, part)
    seed_all(int(cfg.get("seed", 1337)))            # what the CLI's bootstrap does
    files, samples_dir, src_label, radius = _discover(cfg, traps, dates)
    n_cubes = len({Path(f).stem.split("__c")[0] for f in files})
    log.info("%s: %d footprint samples, %d (trap, date) cubes, buffer %.1f m, %s",
             m.key, len(files), n_cubes, radius, samples_dir)
    if not files:
        raise SystemExit("no samples selected")

    if m.model_file is None or not m.model_file.is_file():
        raise SystemExit(f"model file missing: {m.model_file}")
    args = argparse.Namespace(
        checkpoint=str(m.model_file) if m.kind == "ckpt" else None,
        device=device, cpu_limit=int(rf_threads) if m.kind == "rf" else None,
        baselines_config=str(tg.REPO / m.rf_config) if m.rf_config else None)
    if m.kind == "ckpt":
        if device and device.startswith("cuda"):
            import torch
            if not torch.cuda.is_available():
                raise SystemExit("CUDA is not available; refusing to run a deep model on CPU "
                                 "(pass --device cpu explicitly to force it)")
            log.info("GPU: %s (CUDA_VISIBLE_DEVICES=%s, %s)", torch.cuda.get_device_name(0),
                     os.environ.get("CUDA_VISIBLE_DEVICES"), device)
        per_sample, out_dir, exp_name, prov = _evaluate_checkpoint(
            args, cfg, cfg["eval"], files, src_label, samples_dir)
    elif m.kind == "rf":
        per_sample, out_dir, exp_name, prov = _evaluate_random_forest(
            args, cfg, cfg["eval"], files, src_label, samples_dir)
    else:                                                        # pragma: no cover
        raise SystemExit(f"unknown kind {m.kind}")
    if Path(out_dir).resolve() != part.resolve():
        raise SystemExit(f"the evaluation wrote to {out_dir}, expected {part}")

    pld = aggregate_per_lt_date(per_sample)
    # The files validation.eval.write_outputs writes, minus the scoring.
    per_sample.drop(columns=["pred_profile"]).to_csv(part / "predictions_per_sample.csv",
                                                     index=False)
    pld.drop(columns=["model_profile"]).to_csv(part / "predictions_per_lt_date.csv",
                                               index=False)
    np.savez_compressed(part / "predictions_profile.npz", lt=np.asarray(pld["lt"].values),
                        date=np.asarray(pld["date"].values),
                        model_profile=np.stack(list(pld["model_profile"]), axis=0))
    bad = pld[pld["n_samples"] != pld["n_samples"].max()]
    if len(bad):
        raise SystemExit(f"unequal footprint counts per cube:\n{bad[['lt', 'date', 'n_samples']]}")
    return {"evaluation": prov, "exp_name": exp_name, "model_file": str(m.model_file),
            "rf_config": m.rf_config or None,
            "rf_n_jobs": int(rf_threads) if m.kind == "rf" else None,
            "buffer_radius_m": radius,
            "n_sample_files": len(files), "n_cubes": n_cubes,
            "n_footprints_per_cube": int(pld["n_samples"].max()),
            "date_span": [str(pld["date"].min()), str(pld["date"].max())]}


def _job_plot_gap(part: Path, traps, limit, workers) -> dict:
    """The gap-fraction baseline through scripts/run_plot_gap_baseline.py, unscored."""
    raw = yaml.safe_load(tg.ECOSENSE_CFG.read_text())
    raw["eval"]["litter_traps"] = list(traps)
    root = part / "_bundle_root"
    raw.setdefault("baselines", {})["output_dir"] = str(root)
    raw["baselines"]["experiment_name"] = "ecosense_baselines"
    gen = part / "ecosense_config_generated.yaml"
    gen.write_text(yaml.safe_dump(raw, sort_keys=False))
    cmd = [sys.executable, str(tg.REPO / "scripts" / "run_plot_gap_baseline.py"),
           "--config", str(gen), "--workers", str(workers)]
    if limit:
        cmd += ["--limit", str(limit)]
    log.info("running %s", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(tg.REPO))
    bundles = list((root / "ecosense_baselines" / "plot_gap").glob("*"))
    if len(bundles) != 1:
        raise SystemExit(f"expected one plot_gap bundle under {root}, found {bundles}")
    for f in bundles[0].iterdir():
        shutil.move(str(f), str(part / f.name))
    shutil.rmtree(root)
    pld = pd.read_csv(part / "predictions_per_lt_date.csv")
    got = sorted(pld["lt"].unique())
    if not limit and got != sorted(traps):
        raise SystemExit(f"plot_gap covered {got}, expected {sorted(traps)}")
    summ = json.loads((part / "summary.json").read_text())
    return {"bundle_name": bundles[0].name, "plot_gap_provenance": summ.get("provenance"),
            "n_plots": summ.get("n_plots"), "n_failed": summ.get("n_failed"),
            "script": "scripts/run_plot_gap_baseline.py (unmodified, no --score)"}


# --------------------------------------------------------------------------- #
# orchestration                                                               #
# --------------------------------------------------------------------------- #
def _physical_gpu(gpu: int | None) -> tuple[str, str]:
    """(physical GPU, why). --gpu wins; then a single device in CUDA_VISIBLE_DEVICES
    (e.g. `CUDA_VISIBLE_DEVICES=2 python ...`); otherwise GPU 2. A list such as
    0,1,2,3 (an exported default of all cards) is not a selection and is ignored,
    because cuda:0 would then be physical GPU 0."""
    if gpu is not None:
        return str(gpu), "--gpu"
    env = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if env and "," not in env:
        return env, "CUDA_VISIBLE_DEVICES"
    return "2", "default"


def _child_env(gpu: int | None) -> tuple[dict, str]:
    phys, _ = _physical_gpu(gpu)
    return dict(os.environ, PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES=phys), "cuda:0"


def _spawn(key: str, out: Path, traps, args, *, tag: str, dates=None, limit=None) -> int:
    env, device = _child_env(args.gpu)
    if args.device:
        device = args.device
    LOGS.mkdir(parents=True, exist_ok=True)
    logf = LOGS / f"{tag}.log"
    cmd = [sys.executable, str(Path(__file__).resolve()), "--job", key, "--out", str(out),
           "--device", device, "--gap-workers", str(args.gap_workers),
           "--rf-threads", str(args.rf_threads), "--traps", *traps]
    if args.out_root:                    # the job checks that it writes inside HERE
        cmd += ["--out-root", str(HERE)]
    if dates:
        cmd += ["--dates", *dates]
    if limit:
        cmd += ["--limit", str(limit)]
    t0 = time.time()
    print(f"[{_now()}] start {tag:16s} ({tg.METHOD[key].kind}) -> {_rel(logf)}",
          flush=True)
    with open(logf, "a") as fh:
        fh.write(f"\n===== {_now()}  {' '.join(cmd)}\n")
        fh.flush()
        rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT,
                            cwd=str(tg.REPO)).returncode
    dur = time.time() - t0
    state = "ok" if rc == 0 else f"FAILED (exit {rc})"
    print(f"[{_now()}] {state:7s} {tag:16s} {dur / 60:6.1f} min", flush=True)
    with open(LOGS / "run_log.jsonl", "a") as fh:
        fh.write(json.dumps({"tag": tag, "key": key, "returncode": rc, "minutes": round(dur / 60, 2),
                             "finished": _now(), "out": str(out), "log": str(logf)}) + "\n")
    if rc != 0:
        tail = logf.read_text().splitlines()[-15:]
        print("        last log lines:\n          " + "\n          ".join(tail), flush=True)
    return rc


def _select(args) -> list[tg.Method]:
    # ALL_METHODS = the paper's METHODS + tier 5; the default tiers (1-4) select exactly
    # the paper's jobs, tier 5 only when asked (--tiers 5 / --only exp18...).
    sel = [m for m in tg.ALL_METHODS if m.tier in set(args.tiers)]
    if args.only:
        unknown = set(args.only) - set(tg.METHOD)
        if unknown:
            raise SystemExit(f"unknown key(s): {sorted(unknown)}; known: {list(tg.METHOD)}")
        sel = [m for m in tg.ALL_METHODS if m.key in set(args.only)]
    if args.kinds:
        sel = [m for m in sel if m.kind in set(args.kinds)]
    if args.order == "gpu-first":
        # Stable sort: tier order is kept inside the GPU part and the CPU part.
        sel = sorted(sel, key=lambda m: m.kind != "ckpt")
    return sel


def _gpu_note(gpu: str) -> str:
    try:
        q = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=name,utilization.gpu,"
                            "memory.used,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20).stdout.strip()
        return q or "nvidia-smi gave no answer"
    except Exception as exc:                                     # pragma: no cover
        return f"nvidia-smi failed: {exc}"


def dry_run(sel: list[tg.Method], groups: dict, args) -> int:
    con = groups["mixed_conifer"]
    print(f"mixed/conifer traps ({len(con)}): {' '.join(con)}")
    print(f"output: {_rel(HERE)}/<key>/   logs: {_rel(LOGS)}/")
    gpu, why = _physical_gpu(args.gpu)
    print(f"deep models on physical GPU {gpu} ({why}): {_gpu_note(gpu)}")
    cfg = _eval_cfg(con, HERE / "_dry_run")
    t0 = time.time()
    files, samples_dir, _, radius = _discover(cfg, con, None)
    cubes = {Path(f).stem.split("__c")[0] for f in files}
    print(f"samples: {len(files)} footprints in {len(cubes)} (trap, date) cubes, buffer "
          f"{radius} m, from {samples_dir} ({time.time() - t0:.0f} s to list)")
    problems = 0
    running = _running_outs()
    print(f"\nrun order ({'all GPU jobs first, then CPU' if args.order == 'gpu-first' else 'tier'}):")
    print(f"{'#':>3} {'tier':>4} {'key':8s} {'kind':8s} {'status':12s} {'model file':10s} "
          f"{'deciduous bundle':16s} label")
    for i, m in enumerate(sel, 1):
        mf = "-" if m.model_file is None else ("ok" if m.model_file.is_file() else "MISSING")
        if m.rf_config and not (tg.REPO / m.rf_config).is_file():
            mf = "CFG MISSING"
        db = "ok" if (m.bundle / "predictions_per_lt_date.csv").is_file() else "MISSING"
        problems += (mf not in ("ok", "-")) + (db != "ok")
        print(f"{i:>3} {m.tier:>4} {m.key:8s} {m.kind:8s} "
              f"{_status(HERE / m.key, running):12s} {mf:10s} {db:16s} {m.label}")
    todo = [m for m in sel if _status(HERE / m.key, running) not in ("done", "running")]
    n_gpu = sum(m.kind == "ckpt" for m in todo)
    print(f"\n{n_gpu} GPU job(s) and {len(todo) - n_gpu} CPU job(s) to run. Each GPU job "
          f"predicts {len(files)} samples; the paper's 15-trap passes "
          f"({len(files) * 15 // len(con)} samples) took 22-81 min per deep model and "
          f"96-170 min per Random Forest.")
    others = _live_instances()
    if others:
        print(f"\nactive now ({len(others)} process(es)); the queue will not start until "
              f"they end or are stopped:")
        for pid, argv in others:
            what = f"job {_arg(argv, '--job')}" if _arg(argv, "--job") else "queue"
            print(f"  PID {pid}: {what}")
    if problems:
        print(f"{problems} problem(s) above: fix them before the real run.")
    return 1 if problems else 0


def parity_report(key: str, out: Path) -> dict:
    m = tg.METHOD[key]
    a = pd.read_csv(out / "predictions_per_lt_date.csv")
    b = pd.read_csv(m.bundle / "predictions_per_lt_date.csv")
    j = a.merge(b, on=["lt", "date"], suffixes=("_new", "_paper"), how="outer", indicator=True)
    rep = {"key": key, "rows_new": len(a), "rows_paper": len(b),
           "unmatched": int((j["_merge"] != "both").sum())}
    both = j[j["_merge"] == "both"]
    d = (both["model_LAI_new"] - both["model_LAI_paper"]).abs()
    rep.update(max_abs_diff_model_LAI=float(d.max()), mean_abs_diff_model_LAI=float(d.mean()),
               n_samples_equal=bool((both["n_samples_new"] == both["n_samples_paper"]).all()))
    rep["passed"] = bool(rep["unmatched"] == 0 and rep["n_samples_equal"]
                         and rep["max_abs_diff_model_LAI"] < 1e-4)
    (out / "parity.json").write_text(json.dumps(rep, indent=2))
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="plan and input checks only")
    ap.add_argument("--tiers", nargs="+", type=int, default=[1, 2, 3, 4],
                    help="method tiers (default 1 2 3 4; tier 5 = experimental exp18*, "
                         "exp20*)")
    ap.add_argument("--only", nargs="+", default=None, metavar="KEY")
    ap.add_argument("--kinds", nargs="+", choices=["ckpt", "rf", "plot_gap"], default=None)
    ap.add_argument("--gpu", type=int, default=None,
                    help="physical GPU index; default: a single GPU named in "
                         "CUDA_VISIBLE_DEVICES, else 2")
    ap.add_argument("--device", default=None,
                    help="override the child device string (default cuda:0 on --gpu)")
    ap.add_argument("--force", action="store_true", help="redo finished jobs")
    ap.add_argument("--stop-on-error", action="store_true",
                    help="stop at the first failed job (default: continue, report at the end)")
    ap.add_argument("--order", choices=["gpu-first", "tier"], default="gpu-first",
                    help="gpu-first (default): every GPU job, then the CPU jobs, each in "
                         "tier order; tier: strictly by tier")
    ap.add_argument("--allow-concurrent", action="store_true",
                    help="start even if another run of this script is active (only for "
                         "queues with disjoint --kinds/--only; jobs in progress are skipped)")
    ap.add_argument("--gap-workers", type=int, default=8,
                    help="processes for the gap-fraction baseline (cube reading)")
    ap.add_argument("--rf-threads", type=int, default=1,
                    help="threads per Random Forest prediction (n_jobs); default 1, which "
                         "is 3x faster than the paper's 40 for one-sample predictions and "
                         "gives identical results")
    ap.add_argument("--out-root", default=None,
                    help=f"output and log root (default {_rel(tg.DEFAULT_PRED)})")
    ap.add_argument("--smoke", nargs="?", const="exp16d", default=None, metavar="KEY",
                    help="one trap, one flight, into smoke/<KEY> (default exp16d)")
    ap.add_argument("--parity-check", nargs="?", const="exp16d", default=None, metavar="KEY",
                    help="re-predict the 15 deciduous traps and compare with the paper bundle")
    # internal: one job in this process
    ap.add_argument("--job", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--traps", nargs="+", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--dates", nargs="+", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--limit", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.out_root:
        _set_out_root(Path(args.out_root))
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    if args.job:
        # scikit-learn 1.8 warns once per tree per prediction that its global config is
        # not handed to the worker threads (~600 lines per sample, 3.5 GB of log for one
        # forest). The project never sets that config, so there is nothing to hand over;
        # the paper's own forest logs carry the same warning.
        warnings.filterwarnings("ignore", message=r".*sklearn\.utils\.parallel\.delayed")
        run_job(args.job, Path(args.out), list(args.traps), args.device, args.dates,
                args.limit, args.gap_workers, args.rf_threads)
        return 0

    groups = tg.trap_groups(load_config(str(tg.ECOSENSE_CFG)))
    con = groups["mixed_conifer"]

    if args.smoke:
        key = args.smoke
        out = HERE / "_smoke" / key
        lim = 1 if tg.METHOD[key].kind == "plot_gap" else None
        rc = _spawn(key, out, [con[0]], args, tag=f"smoke_{key}",
                    dates=None if lim else [SMOKE_DATE], limit=lim)
        if rc == 0:
            print(pd.read_csv(out / "predictions_per_lt_date.csv").to_string(index=False))
            print(f"smoke test passed -> {_rel(out)}")
        return rc

    if args.parity_check:
        key = args.parity_check
        out = HERE / "_parity" / key
        rc = _spawn(key, out, groups["deciduous"], args, tag=f"parity_{key}")
        if rc == 0:
            rep = parity_report(key, out)
            print(json.dumps(rep, indent=2))
            return 0 if rep["passed"] else 1
        return rc

    sel = _select(args)
    if args.dry_run:
        return dry_run(sel, groups, args)

    others = _live_instances()
    if others and not args.allow_concurrent:
        print("another run of this script is still active:")
        for pid, argv in others:
            what = f"job {_arg(argv, '--job')}" if _arg(argv, "--job") else "queue"
            print(f"  PID {pid}: {what}")
        print(f"stop it first (kill {' '.join(str(p) for p, _ in others)}), then start again; "
              f"finished jobs are skipped and interrupted ones redone.")
        return 2

    gpu, why = _physical_gpu(args.gpu)
    print(f"{len(sel)} job(s), {args.order} order: {' '.join(m.key for m in sel)}  | physical "
          f"GPU {gpu} ({why}) | traps {' '.join(con)}", flush=True)
    failed = []
    for m in sel:
        out = HERE / m.key
        if _status(out) == "done" and not args.force:
            print(f"[{_now()}] skip    {m.key:16s} already done", flush=True)
            continue
        if out.resolve() in _running_outs():
            print(f"[{_now()}] skip    {m.key:16s} running in another process", flush=True)
            continue
        rc = _spawn(m.key, out, con, args, tag=m.key)
        if rc != 0:
            failed.append(m.key)
            if args.stop_on_error:
                break
    done = [m.key for m in sel if _status(HERE / m.key) == "done"]
    print(f"\n{len(done)}/{len(sel)} done" + (f"; FAILED: {' '.join(failed)}" if failed else ""))
    if len(done) == len(sel):
        print("next: python scripts/make_table_trap_groups.py")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
