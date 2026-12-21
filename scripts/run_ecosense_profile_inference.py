#!/usr/bin/env python
"""Per-sample vertical LAI profiles of every learned model at all 24 ECOSENSE traps.

Stage A of the view-cone pipeline. The paper evaluates a learned model at a litter
trap as the mean of the 109 column totals of the 10.9 m canopy cylinder; evaluating
it inside the hemispherical photo's 20 deg view cone instead needs every column's
25-bin vertical profile. The evaluation CLI computes that profile for each sample but
keeps it in memory only: the paper bundles (15 deciduous traps) and
runs/ecosense_mixed_conifer_traps/ (9 mixed/coniferous traps) store per-sample
totals and one mean profile per (trap, date). This driver predicts every footprint
of all 24 traps and 38 flights again and stores the per-sample profiles.

Inputs -> outputs
-----------------
    inputs   the checkpoints (runs/<run>/best.pt) and Random Forests
             (runs/<run>/random_forest/model.joblib) of the method registry in
             scripts/make_table_trap_groups.py; the ECOSENSE cut samples of
             configs/ecosense.yaml (10.9 m cylinder, 109 footprints per trap and
             flight); for verification the stored per-sample totals
             <paper bundle>/predictions_per_sample.csv (15 deciduous traps) and
             runs/ecosense_mixed_conifer_traps/<key>/predictions_per_sample.csv (9
             mixed/coniferous traps), and the stored mean profiles
             predictions_profile.npz next to them
    outputs  runs/ecosense_profiles/<key>/
                 profiles_deciduous.npz      15 traps x 38 flights x 109 = 62,130 samples
                 profiles_mixed_conifer.npz   9 traps x 38 flights x 109 = 37,278 samples
                     sample_id, lt, date ('YYYY-MM-DD')  str
                     pred_total                          float64 [N]
                     profile                             float32 [N, 25]; bin k spans
                                                         [2k, 2k+2) m above the sample's
                                                         ground, index 0 lowest
                 verify.json        per pass: n_samples, sample_ids_equal, max_abs_dev,
                                    max_rel_dev of pred_total vs the stored totals, the
                                    stored file, trap-date mean and mean-profile deviation
                 provenance.json    model file (sha256), device, GPU, workers, timings
                                    per pass, peak memory, git commit, versions
                 deciduous/, mixed_conifer/   ecosense_config_resolved.yaml per pass
                 done.json          written last: the job is complete
             runs/ecosense_profiles/_logs/   <key>.log (one per job), run_log.jsonl
                                             (one JSON line per finished job: key, lane,
                                             returncode, minutes, finished), run_<time>.log
                                             (the queue's overview, from the .sh),
                                             queue.pid (while a queue runs)
             runs/ecosense_profiles/_smoke/  --smoke output and its _logs/

The cone stage (B) reads the profiles; the gap-fraction baseline has no vertical
profile, keeps its cylinder values and is not a job here.

Same code path as the paper
---------------------------
One model = one job = one subprocess (--job KEY --out DIR) with two passes, each
exactly like the run whose stored predictions it reproduces: configs/ecosense.yaml
with only eval.litter_traps and an absolute eval.out_subdir replaced
(run_ecosense_mixed_conifer_inference._eval_cfg), the evaluation CLI's sample list
(._discover), seed_all(seed), then the CLI's own _evaluate_checkpoint /
_evaluate_random_forest. Pass 'deciduous' runs the 15 traps of eval.litter_traps,
pass 'mixed_conifer' the other 9. A sample's 16,384-point subsample is seeded by its
index in the pass's file list, so keeping each trap set's original list reproduces
the stored predictions; the Random Forest does not subsample.

Verification. Every sample's pred_total is compared with the stored total. The job
fails if the sample sets or counts differ (checked once before the inference and
again after it), never for numeric deviations, which are recorded. On the GPU expect
near-exact agreement. CPU smoke tests (one flight, all 24 traps) against
the stored GPU predictions: Random Forest exp16b bit-identical (float32) for all 2,616
footprints; Feature-MLP exp16d footprints <= 0.0044 LAI, trap-date means <= 0.0012;
PointNet++ exp16 footprints <= 0.085 LAI, trap-date means <= 0.0021, mean profiles
<= 0.0015. A trap-date mean beyond 0.01 LAI is flagged (within_tolerance false) and
reported by the queue.
Random Forest: separate total and profile forests, so its pred_total is not the sum
of its profile (stored bundles: trap-date means of the profile sum minus model_LAI
-5.9 to +11.3 LAI over the four forests; single footprints up to 27.6 LAI apart on
2025-07-02); both are stored and the cone stage rescales. For the neural models the
two agree to ~1e-6 by construction.

Jobs (tiers of the method registry; --tiers / --only / --kinds select)
----------------------------------------------------------------------
    tier 1  core models  exp16d exp16 exp16c                   exp16b (Random Forest)
    tier 2  PointNet,    exp16a exp16e exp16f exp16g
            fusion
    tier 3  ablation,    exp17 exp17d exp14 exp14d             exp17b exp14b
            all stands
    tier 4  deciduous    exp15 exp15d                          exp15b
            stands
    tier 5  further runs exp18d exp18                          exp18b   (z-shift + LAI cap)
                         exp20d exp20                          exp20b   (the same without
                                                               the return channels)
                         exp21d exp21 / exp23d exp23 / exp22d exp22, exp21b / exp23b / exp22b
                                                               (the v2 data of the pulse10
                                                               re-scans; scripts/train_exp21.sh)
Default: tiers 1-3 (14 learned models); tier 5 only with --tiers 5 or --only.

Smoke rehearsals outside runs/ (scripts/train_exp21.sh --smoke): --out-root moves the
outputs, --pred-root names the stored mixed/coniferous predictions to verify against
(default runs/ecosense_mixed_conifer_traps), and --traps restricts both passes to some
traps (each sample keeps its index in the full list, as with --dates); --traps is
refused for a queue into the default output root, which must hold complete models.

Lanes, order, GPUs
------------------
GPU lanes and CPU lanes run at the same time. Deep models (ckpt) run one at a time
per GPU of --gpus (physical ids; the child gets CUDA_VISIBLE_DEVICES=<id> and device
cuda:0; default: a single GPU named in CUDA_VISIBLE_DEVICES, else GPU 2; a list such
as 0,1,2,3, an exported default of all cards, is ignored). Random Forests run on --rf-lanes
CPU lanes (default 3) with --rf-threads each (default 1: for one-sample predictions
3x faster than 40 threads and bit-identical); CPU jobs see no GPU at all. Within each
lane type the longest job starts first, by the durations of the 9-trap run
(scripts/run_ecosense_mixed_conifer_inference.py) x 2.667, so the lanes finish close
together.

Resume. A job writes into runs/ecosense_profiles/.<key>.part and renames it to
<key>/ when complete (done.json last). A rerun skips finished models (--force redoes
them; the old folder is kept as <key>.bak_<time>), redoes interrupted ones, and skips
models that a live job is writing; such a .part is never removed. A queue refuses to
start while another queue of this script is alive. A failed job continues the queue
(--stop-on-error stops it) and is listed in the summary. A lane whose jobs fail twice in
a row (a busy or broken GPU) takes no further job while another lane of its kind is in
service, so one bad GPU of --gpus 2 3 cannot fail the whole queue; rerun for the failed.

Run from the repo root, with the project env
--------------------------------------------
    PY=python
    S=scripts/run_ecosense_profile_inference.py

    $PY $S --dry-run                          # plan per lane, input checks, estimate
    $PY $S --smoke --device cpu               # Feature-MLP, 24 traps, one flight (15 s)
    $PY $S --smoke --kinds rf --device cpu    # the same for a Random Forest (exp16b, 2 min)
    $PY $S --smoke exp16 --gpus 2             # a point network on GPU 2 (~1 min; on the
                                              # CPU ~25 min)
    bash scripts/run_ecosense_profile_inference.sh            # full run, nohup, GPU 2
    GPUS="2 3" bash scripts/run_ecosense_profile_inference.sh # two GPU lanes
    bash scripts/run_ecosense_profile_inference.sh --tiers 1 2 3 4   # + tier 4

    # or without the wrapper:
    mkdir -p runs/ecosense_profiles/_logs && nohup $PY $S --gpus 2 \
        > runs/ecosense_profiles/_logs/run_$(date +%Y%m%d_%H%M%S).log 2>&1 &

Watch:  tail -f runs/ecosense_profiles/_logs/run_<time>.log  (start / ok / FAILED, and
        a heartbeat every 15 min); tail -f runs/ecosense_profiles/_logs/<key>.log
        (one model; progress about every 30 s); cat .../_logs/run_log.jsonl (finished
        jobs); $PY $S --dry-run (status of every model: done / running / interrupted /
        failed / pending, and the live processes); nvidia-smi -i 2.
Stop:   kill $(cat runs/ecosense_profiles/_logs/queue.pid)  stops the queue and its
        running jobs (SIGTERM to each job's process group, SIGKILL after 30 s); the
        next start redoes them. If the queue itself is gone (kill -9), stop orphaned
        jobs with  pkill -f "python.*run_ecosense_profile_inference.py --job".

Time and resources (estimate; --dry-run prints it for the current selection)
---------------------------------------------------------------------------
Measured in the 9-trap run for its 37,278 samples (one RTX A6000, 24 dataloader
workers; Random Forests 1 thread), x 2.667 for all 24 traps (99,408):
    point networks (exp16 exp16c exp16e exp16f exp16g exp17 exp14)  39-40 min each
    PointNet (exp16a) 5 min; Feature-MLPs (exp16d exp17d exp14d) 2-3 min each
    Random Forests (exp17b exp16b exp14b) 110 / ~120 / 132 min (exp16b was measured
    with 40 threads, 160 min; ~45 min x 2.667 is the 1-thread estimate)
    tiers 1-3 (default), GPU 2 + 3 RF lanes: GPU lane 4 h 47 min, RF lanes 1 h 50 -
        2 h 12 min -> about 4 h 50 min wall time
    --gpus 2 3: the 7 point networks split 4 + 3 -> about 2 h 40 min wall time
    --tiers 1 2 3 4 adds exp15 (39 min), exp15d (3 min) and exp15b (126 min): one GPU
        ~5 h 30 min; with --gpus 2 3 the 4th forest waiting for an RF lane sets the
        wall time (~3 h 50 min) unless --rf-lanes 4 (then ~2 h 45 min)
    The Random Forest figures are conservative: the one-flight smoke of exp16b
    predicted 31 samples/s on 1 thread (~55 min for 99,408) against the 13-17
    samples/s of the 9-trap run, in which a 40-thread forest ran beside it.
CPU: a GPU lane uses 24 dataloader worker processes + 1 main process (~25 cores), an
     RF lane 1 core: 28 of the 128 logical CPUs by default.
RAM: an RF job 2.0-2.6 GB RSS (measured in the 9-trap run and in the smoke;
     forests 1.06-1.40 GB on disk). A deep job: a dataloader worker holds ~0.4 GiB
     RSS (measured in a CPU smoke, shared pages counted), the main
     process a few GB on the GPU, so <= ~15 GB per GPU lane with 24 workers (on the
     CPU, where the activations live in RAM, the PointNet++ smoke peaked at 15.7 GiB
     for the main process, 19.4 GiB with 8 workers). 755 GB installed.
GPU: one model at batch 32 x 16,384 points without gradients; not measured, estimated
     a few GB (the same models trained at batch 32 with gradients on these 48 GB A6000s).
Disk: profiles_*.npz ~5-10 MB per model (smoke: 0.26 MiB per 2,616 samples for the
     Feature-MLP); ~0.1-0.2 GB for 14 models.
I/O: every job (deep model and Random Forest alike) reads the 99,408 selected sample
     files once: 193 GiB of the 214 GiB samples folder; most of it sits in the page
     cache of this machine.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import gc
import hashlib
import json
import logging
import os
import resource
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import warnings
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_table_trap_groups as tg                                # noqa: E402
import run_ecosense_mixed_conifer_inference as drv                 # noqa: E402
from dl_lidar_lai.utils.config import load_config                 # noqa: E402

DEFAULT_ROOT = tg.REPO / "runs" / "ecosense_profiles"
ROOT = DEFAULT_ROOT                      # set by --out-root (main)
PRED_ROOT = tg.DEFAULT_PRED              # stored mixed/coniferous predictions (--pred-root)
LOGS = ROOT / "_logs"
SMOKE_ROOT = ROOT / "_smoke"
SCRIPT = Path(__file__).resolve()
# Matches this script however it was started (relative or absolute path).
SCRIPT_TAIL = "scripts/run_ecosense_profile_inference.py"
SMOKE_DATE = drv.SMOKE_DATE              # 2025-07-02, a leaf-on flight in the HDHP span
PASSES = ("deciduous", "mixed_conifer")
N_BINS = 25                              # 50 m / 2 m
FOOTPRINTS = 109                         # 2 m footprints touched by the 10.9 m disk
EXPECTED = {"deciduous": 62_130, "mixed_conifer": 37_278}     # traps x 38 flights x 109
DEFAULT_GPU = "2"
TOL_LT_DATE = 0.01                       # LAI; trap-date means beyond it are flagged
LANE_MAX_FAILS = 2                       # failed jobs in a row that retire a lane (run_queue)
# Minutes per model for the 37,278 samples of the 9 mixed/coniferous traps
# (runs/ecosense_mixed_conifer_traps/_logs/run_log.jsonl): one GPU, 24
# dataloader workers; Random Forests with 1 thread. exp16b ran with 40 threads there
# (159.72 min); 45 is its 1-thread estimate.
MEASURED_MIN_9TRAPS = {
    "exp16": 14.53, "exp16c": 14.79, "exp16a": 1.93, "exp16e": 14.93, "exp16f": 15.03,
    "exp16g": 14.89, "exp17": 14.54, "exp14": 14.49, "exp15": 14.53, "exp16d": 0.61,
    "exp17d": 0.93, "exp14d": 0.97, "exp15d": 1.07, "exp17b": 41.24, "exp14b": 49.45,
    "exp15b": 47.19, "exp16b": 45.0,
}
# Tier 5 (exp18*, exp20*) has no timing of its own: its exp16 / exp17 sibling (same
# architecture and input channels, same samples) stands in for the estimate; likewise
# the v2 models (scripts/train_exp21.sh): exp21* <- exp16*, exp23* <- exp17*, exp22* <- exp14*.
ESTIMATE_AS = {"exp18": "exp16", "exp18b": "exp16b", "exp18d": "exp16d",
               "exp20": "exp17", "exp20b": "exp17b", "exp20d": "exp17d",
               "exp21": "exp16", "exp21b": "exp16b", "exp21d": "exp16d",
               "exp23": "exp17", "exp23b": "exp17b", "exp23d": "exp17d",
               "exp22": "exp14", "exp22b": "exp14b", "exp22d": "exp14d",
               "exp21a": "exp16a", "exp21c": "exp16c", "exp21e": "exp16e", "exp21f": "exp16f",
               "exp21g": "exp16g"}
SCALE = sum(EXPECTED.values()) / EXPECTED["mixed_conifer"]     # 99,408 / 37,278 = 2.667
RF_RSS_GB = (2.0, 2.6)                   # one RF job: 9-trap logs and smoke
DEEP_RSS_GB = 15.0                       # one GPU lane, 24 workers x ~0.4 GiB + main
log = logging.getLogger("profile_inference")


def _set_root(root: Path) -> None:
    global ROOT, LOGS, SMOKE_ROOT
    ROOT = root.resolve()
    LOGS = ROOT / "_logs"
    SMOKE_ROOT = ROOT / "_smoke"


# --------------------------------------------------------------------------- #
# helpers                                                                     #
# --------------------------------------------------------------------------- #
def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _say(msg: str = "") -> None:
    print(msg, flush=True)


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(tg.REPO))
    except ValueError:
        return str(p)


def _hm(minutes: float) -> str:
    h, m = divmod(int(round(minutes)), 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def _part(out: Path) -> Path:
    return out.with_name(f".{out.name}.part")


def _arg(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) \
        else None


def _live_instances() -> list[tuple[int, list[str]]]:
    """Other live python processes running this script (queues, jobs and their
    forked dataloader workers), from /proc. An editor or `less` on the file does
    not count: the interpreter must be python."""
    me, found = os.getpid(), []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            raw = Path(f"/proc/{d}/cmdline").read_bytes()
        except OSError:                                          # exited meanwhile
            continue
        argv = [a.decode(errors="replace") for a in raw.split(b"\0") if a]
        if len(argv) >= 2 and "python" in Path(argv[0]).name \
                and any(a.endswith(SCRIPT_TAIL) for a in argv[1:4]):
            found.append((int(d), argv))
    return found


def _has(argv: list[str], *flags: str) -> bool:
    return any(a == f or a.startswith(f + "=") for a in argv for f in flags)


def _role(argv: list[str]) -> str:
    """job | dry-run | smoke | queue (the parser takes no abbreviations, so the flag
    names are exact)."""
    if _has(argv, "--job"):
        return "job"
    if _has(argv, "--dry-run", "-h", "--help"):
        return "dry-run"
    if _has(argv, "--smoke"):
        return "smoke"
    return "queue"


def _describe(instances: list[tuple[int, list[str]]]) -> list[str]:
    """One line per queue / job; a job's forked dataloader workers share its argv."""
    groups: dict[tuple, list[int]] = {}
    for pid, argv in instances:
        groups.setdefault((_role(argv), _arg(argv, "--job") or "", _arg(argv, "--out") or ""),
                          []).append(pid)
    return [f"PID {min(p)}: {role} {key}".rstrip()
            + (f" (+{len(p) - 1} worker processes)" if role == "job" and len(p) > 1 else
               f" (+ PIDs {' '.join(map(str, sorted(p)[1:]))})" if len(p) > 1 else "")
            for (role, key, _), p in sorted(groups.items(), key=lambda kv: min(kv[1]))]


def _running_outs() -> set[Path]:
    """Output folders that a live job process is writing right now."""
    return {Path(_arg(a, "--out")).resolve() for _, a in _live_instances()
            if _role(a) == "job" and _arg(a, "--out")}


def _status(out: Path, running: set[Path] | None = None) -> str:
    if running is not None and out.resolve() in running:
        return "running"
    if (out / "done.json").is_file():
        return "done"
    if (_part(out) / "failed.json").is_file():
        return "failed"
    if _part(out).exists():
        return "interrupted"
    return "pending"


def _inside_root(p: Path) -> bool:
    try:
        p.resolve().relative_to(ROOT)
        return True
    except ValueError:
        return False


def _stored_files(m: tg.Method, pass_name: str) -> tuple[Path, Path]:
    """(per-sample totals, mean profile per trap and date) of the stored predictions."""
    base = m.bundle if pass_name == "deciduous" else PRED_ROOT / m.key
    return base / "predictions_per_sample.csv", base / "predictions_profile.npz"


def _est_min(key: str) -> float:
    return MEASURED_MIN_9TRAPS[ESTIMATE_AS.get(key, key)] * SCALE


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _date_of(stem: str) -> str:
    """'LT12_2025-07-02__c003_004' -> '2025-07-02'."""
    return stem.split("__c")[0].split("_", 1)[1]


class _PeakRSS:
    """Peak resident memory of this process and of the whole process tree (the
    dataloader workers are forked children; their RSS shares pages with the main
    process, so the tree sum is an upper bound)."""

    def __init__(self, every_s: float = 2.0):
        self.every_s, self.peak_self, self.peak_tree = every_s, 0, 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        import psutil
        me = psutil.Process()
        own = me.memory_info().rss
        kids = 0
        for c in me.children(recursive=True):
            with contextlib.suppress(psutil.Error):
                kids += c.memory_info().rss
        self.peak_self = max(self.peak_self, own)
        self.peak_tree = max(self.peak_tree, own + kids)

    def _run(self) -> None:
        while not self._stop.wait(self.every_s):
            with contextlib.suppress(Exception):
                self._sample()

    def start(self) -> "_PeakRSS":
        self._t.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        self._t.join(timeout=10)
        with contextlib.suppress(Exception):
            self._sample()
        return {"peak_rss_self_gb": round(max(self.peak_self, resource.getrusage(
                    resource.RUSAGE_SELF).ru_maxrss * 1024) / 2**30, 2),
                "peak_rss_tree_gb_upper_bound": round(self.peak_tree / 2**30, 2)}


# --------------------------------------------------------------------------- #
# one job (runs in a subprocess)                                              #
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def _keep_indices(keep: list[int]):
    """Run the CLI's checkpoint path on part of its file list while every sample
    keeps its index in the full list, which seeds its point subsample (--dates)."""
    import dl_lidar_lai.data.dataset as dsmod
    from torch.utils.data import DataLoader, Subset

    orig = dsmod.make_loader

    def subset_loader(files, **kw):
        ds = orig(files, **{**kw, "num_workers": 0}).dataset
        nw = int(kw.get("num_workers", 0))
        extra = {"prefetch_factor": int(kw["prefetch_factor"])} \
            if nw > 0 and kw.get("prefetch_factor") else {}
        return DataLoader(Subset(ds, keep), batch_size=kw["batch_size"], shuffle=False,
                          num_workers=nw, pin_memory=bool(kw.get("pin_memory", True)),
                          drop_last=False, persistent_workers=nw > 0,
                          collate_fn=dsmod._collate, **extra)

    dsmod.make_loader = subset_loader
    try:
        yield
    finally:
        dsmod.make_loader = orig


def _fail(part: Path, reason: str, verify: dict | None = None) -> None:
    """Leave the unfinished output for inspection, marked as failed, and stop."""
    (part / "failed.json").write_text(json.dumps(
        {"finished": _now(), "reason": reason, "verify": verify}, indent=2, default=str))
    raise SystemExit(f"FAILED: {reason}")


def _verify(new: pd.DataFrame, profile: np.ndarray, stored: pd.DataFrame,
            stored_file: Path, stored_profile: Path, n_expected: int | None) -> dict:
    """Per-sample totals (and mean profiles per trap and date) vs the stored ones."""
    dup_new = int(new["sample_id"].duplicated().sum())
    dup_old = int(stored["sample_id"].duplicated().sum())
    ids_equal = dup_new == 0 and dup_old == 0 and \
        set(new["sample_id"]) == set(stored["sample_id"])
    j = new.merge(stored, on="sample_id", how="inner", suffixes=("", "_stored"))
    d = j["pred_total"].to_numpy(np.float64) - j["pred_total_stored"].to_numpy(np.float64)
    ref = j["pred_total_stored"].to_numpy(np.float64)
    cubes = new.groupby(["lt", "date"]).size()
    counts_ok = (len(new) == len(stored) and len(j) == len(new)
                 and (n_expected is None or len(new) == n_expected)
                 and bool((cubes == FOOTPRINTS).all()))
    lt_date_match = bool(((j["lt"] == j["lt_stored"]) & (j["date"] == j["date_stored"])).all())
    cm = j.groupby(["lt", "date"])[["pred_total", "pred_total_stored"]].mean()
    rep = {
        "stored_file": str(stored_file),
        "n_samples": int(len(new)), "n_stored": int(len(stored)), "n_expected": n_expected,
        "sample_ids_equal": bool(ids_equal), "same_order": bool(
            new["sample_id"].tolist() == stored["sample_id"].tolist()),
        "lt_date_match": lt_date_match, "n_cubes": int(cubes.size),
        "footprints_per_cube": sorted({int(v) for v in cubes}), "counts_ok": bool(counts_ok),
        "max_abs_dev": float(np.abs(d).max()) if len(d) else None,
        "mean_abs_dev": float(np.abs(d).mean()) if len(d) else None,
        "max_rel_dev": float((np.abs(d) / np.clip(np.abs(ref), 1e-6, None)).max())
        if len(d) else None,
        "n_exact_float32": int((j["pred_total"].to_numpy(np.float32)
                                == j["pred_total_stored"].to_numpy(np.float32)).sum()),
        "max_abs_dev_lt_date_mean": float((cm["pred_total"] - cm["pred_total_stored"])
                                          .abs().max()) if len(cm) else None,
        "n_points_raw_equal": bool((j["n_points_raw"] == j["n_points_raw_stored"]).all()),
        "max_abs_profile_sum_minus_total": float(np.abs(
            profile.sum(axis=1, dtype=np.float64) - new["pred_total"].to_numpy(np.float64))
            .max()) if len(new) else None,
    }
    # The stored mean profile per (trap, date) checks the profile arrays themselves.
    if stored_profile.is_file():
        z = np.load(stored_profile, allow_pickle=True)    # lt/date are object arrays
        old = {(str(a), str(b)): np.asarray(p, np.float64)
               for a, b, p in zip(z["lt"], z["date"], z["model_profile"])}
        pm = pd.DataFrame(profile.astype(np.float64)).groupby(
            [new["lt"].to_numpy(dtype=str), new["date"].to_numpy(dtype=str)]).mean()
        devs = [float(np.abs(row - old[(str(k[0]), str(k[1]))]).max())
                for k, row in zip(pm.index, pm.to_numpy())
                if (str(k[0]), str(k[1])) in old]
        rep["stored_profile_file"] = str(stored_profile)
        rep["n_cubes_profile_compared"] = len(devs)
        rep["max_abs_dev_mean_profile"] = max(devs) if devs else None
    rep["ok"] = bool(ids_equal and counts_ok and lt_date_match)
    rep["within_tolerance"] = bool(rep["max_abs_dev_lt_date_mean"] is not None
                                   and rep["max_abs_dev_lt_date_mean"] <= TOL_LT_DATE)
    rep["tolerance_lt_date_mean"] = TOL_LT_DATE
    return rep


def _run_pass(m: tg.Method, pass_name: str, traps: list[str], part: Path, device: str,
              dates: list[str] | None, rf_threads: int, workers: int | None,
              only_traps: set[str] | None = None) -> dict:
    from dl_lidar_lai.cli.ecosense_evaluate import (
        _evaluate_checkpoint, _evaluate_random_forest)
    from dl_lidar_lai.utils.seed import seed_all

    t0 = time.time()
    pdir = part / pass_name
    cfg = drv._eval_cfg(traps, pdir)
    if workers is not None:
        cfg["eval"]["num_workers"] = int(workers)
    seed_all(int(cfg.get("seed", 1337)))            # what the CLI's bootstrap does
    files, samples_dir, src_label, radius = drv._discover(cfg, traps, None)
    stems = [Path(f).stem for f in files]
    subset = bool(dates or only_traps)   # --dates / --traps: part of the list, indices kept
    keep = list(range(len(files))) if not subset else \
        [i for i, s in enumerate(stems)
         if (not dates or _date_of(s) in set(dates))
         and (not only_traps or s.split("_", 1)[0] in only_traps)]
    stored_file, stored_profile = _stored_files(m, pass_name)
    stored = pd.read_csv(stored_file, usecols=["sample_id", "n_points_raw", "pred_total",
                                                "lt", "date"])
    if dates:
        stored = stored[stored["date"].isin(dates)].reset_index(drop=True)
    if only_traps:
        stored = stored[stored["lt"].isin(only_traps)].reset_index(drop=True)
    want = [stems[i] for i in keep]
    log.info("%s pass %s: %d of %d samples (%d traps%s), buffer %.1f m, %s", m.key,
             pass_name, len(keep), len(files), len(traps),
             (f", dates {' '.join(dates)}" if dates else "")
             + (f", traps {' '.join(sorted(only_traps))}" if only_traps else "")
             + ("; list indices kept" if m.kind == "ckpt" else "") if subset else "", radius,
             samples_dir)
    # The sample set must be the stored one before an hour of inference is spent.
    if not dates and len(files) != EXPECTED[pass_name]:
        _fail(part, f"pass {pass_name}: {len(files)} samples discovered, expected "
                    f"{EXPECTED[pass_name]}")
    if not keep or len(want) != len(stored) or set(want) != set(stored["sample_id"]):
        _fail(part, f"pass {pass_name}: the discovered samples ({len(want)}) are not the "
                    f"stored set ({len(stored)}, {stored_file})")

    args = argparse.Namespace(
        checkpoint=str(m.model_file) if m.kind == "ckpt" else None, device=device,
        cpu_limit=int(rf_threads) if m.kind == "rf" else None,
        baselines_config=str(tg.REPO / m.rf_config) if m.rf_config else None)
    t1 = time.time()
    if m.kind == "ckpt":
        ctx = _keep_indices(keep) if subset else contextlib.nullcontext()
        with ctx:
            per, out_dir, exp_name, prov = _evaluate_checkpoint(
                args, cfg, cfg["eval"], files, src_label, samples_dir)
    else:
        per, out_dir, exp_name, prov = _evaluate_random_forest(
            args, cfg, cfg["eval"], [files[i] for i in keep], src_label, samples_dir)
    t2 = time.time()
    if Path(out_dir).resolve() != pdir.resolve():
        _fail(part, f"the evaluation wrote to {out_dir}, expected {pdir}")
    # The CLI finds the forest through the baselines config (relative to the repo).
    used = Path(prov.get("model_path") or prov.get("checkpoint") or "")
    if (tg.REPO / used).resolve() != m.model_file.resolve():
        _fail(part, f"the evaluation loaded {used}, expected {m.model_file}")

    profile = np.stack(list(per["pred_profile"]), axis=0).astype(np.float32)
    new = pd.DataFrame({"sample_id": per["sample_id"].astype(str).to_numpy(),
                        "lt": per["lt"].astype(str).to_numpy(),
                        "date": per["date"].astype(str).to_numpy(),
                        "pred_total": per["pred_total"].to_numpy(np.float64),
                        "n_points_raw": per["n_points_raw"].to_numpy(np.int64)})
    if profile.shape != (len(new), N_BINS):
        _fail(part, f"pass {pass_name}: profile shape {profile.shape}, expected "
                    f"({len(new)}, {N_BINS})")
    rep = _verify(new, profile, stored, stored_file, stored_profile,
                  None if subset else EXPECTED[pass_name])
    rep["dates_filter"] = dates
    if only_traps:                       # only when used: default outputs keep their keys
        rep["traps_filter"] = sorted(only_traps)
    if not rep["ok"]:
        _fail(part, f"pass {pass_name}: predicted samples differ from the stored set", rep)
    np.savez_compressed(part / f"profiles_{pass_name}.npz",
                        sample_id=new["sample_id"].to_numpy(dtype=str),
                        lt=new["lt"].to_numpy(dtype=str), date=new["date"].to_numpy(dtype=str),
                        pred_total=new["pred_total"].to_numpy(np.float64), profile=profile)
    log.info("%s pass %s: %d samples in %.1f min; vs stored: ids equal %s, max |dev| %.3g "
             "(rel %.3g), trap-date mean max |dev| %.3g, mean-profile max |dev| %s%s",
             m.key, pass_name, len(new), (t2 - t1) / 60, rep["sample_ids_equal"],
             rep["max_abs_dev"], rep["max_rel_dev"], rep["max_abs_dev_lt_date_mean"],
             f"{rep.get('max_abs_dev_mean_profile'):.3g}"
             if rep.get("max_abs_dev_mean_profile") is not None else "-",
             "" if rep["within_tolerance"] else
             f"  WARNING: trap-date means beyond {TOL_LT_DATE} LAI")
    pv = {"traps": traps, "n_samples": int(len(new)), "n_discovered": len(files),
          "n_cubes": rep["n_cubes"], "samples_dir": str(samples_dir), "source": src_label,
          "buffer_radius_m": radius, "dataloader_workers": cfg["eval"].get("num_workers"),
          "dates_filter": dates, "list_indices_kept": bool(subset and m.kind == "ckpt"),
          "seconds_setup": round(t1 - t0, 1), "seconds_inference": round(t2 - t1, 1),
          "seconds_total": round(time.time() - t0, 1), "exp_name": exp_name,
          "evaluation": prov, "config": str(pdir / "ecosense_config_resolved.yaml")}
    if only_traps:
        pv["traps_filter"] = sorted(only_traps)
    del per, profile, new
    gc.collect()
    return {"verify": rep, "provenance": pv}


def run_job(key: str, out: Path, device: str, dates: list[str] | None, rf_threads: int,
            workers: int | None, torch_threads: int | None,
            only_traps: set[str] | None = None) -> None:
    m = tg.METHOD[key]
    if m.kind not in ("ckpt", "rf"):
        raise SystemExit(f"{key}: kind {m.kind} has no vertical profile")
    if not _inside_root(out):
        raise SystemExit(f"refusing to write outside {ROOT}: {out}")
    os.chdir(tg.REPO)                    # the baselines configs name runs/ relatively
    busy = [pid for pid, argv in _live_instances() if _role(argv) == "job"
            and _arg(argv, "--out") and Path(_arg(argv, "--out")).resolve() == out.resolve()]
    if busy:
        raise SystemExit(f"{key} is already running in PID {busy}; leaving its output alone")
    if m.model_file is None or not m.model_file.is_file():
        raise SystemExit(f"model file missing: {m.model_file}")
    part = _part(out)
    if part.exists():                     # interrupted or failed before; nobody writes it
        shutil.rmtree(part)
    part.mkdir(parents=True)
    t0 = time.time()
    gpu_name, n_threads = None, None
    versions = {"python": sys.version.split()[0], "numpy": np.__version__,
                "pandas": pd.__version__}
    if m.kind == "ckpt":
        import torch
        versions["torch"] = torch.__version__
        if device.startswith("cuda"):
            if not torch.cuda.is_available():
                _fail(part, "CUDA is not available; refusing to run a deep model on the CPU "
                            "(pass --device cpu explicitly to force it)")
            gpu_name = torch.cuda.get_device_name(0)
            log.info("GPU: %s (CUDA_VISIBLE_DEVICES=%s, %s)", gpu_name,
                     os.environ.get("CUDA_VISIBLE_DEVICES"), device)
        if torch_threads or device == "cpu":
            torch.set_num_threads(int(torch_threads or 8))
        n_threads = torch.get_num_threads()
    else:
        import sklearn
        versions["sklearn"] = sklearn.__version__
    prov = {"key": key, "label": m.label, "kind": m.kind, "tier": m.tier, "run": m.run,
            "model_file": str(m.model_file), "model_file_bytes": m.model_file.stat().st_size,
            "model_file_mtime": dt.datetime.fromtimestamp(
                m.model_file.stat().st_mtime).isoformat(timespec="seconds"),
            "model_file_sha256": _sha256(m.model_file),
            "rf_config": m.rf_config or None,
            "rf_n_jobs": int(rf_threads) if m.kind == "rf" else None,
            "device": device if m.kind == "ckpt" else "cpu", "gpu_name": gpu_name,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch_threads": n_threads,
            "dates_filter": dates, **({"traps_filter": sorted(only_traps)} if only_traps else {}),
            "started": _now(), "host": socket.gethostname(),
            "git_commit": drv._git_commit(), "script": _rel(SCRIPT), "argv": sys.argv,
            "versions": versions}
    groups = tg.trap_groups(load_config(str(tg.ECOSENSE_CFG)))
    mem = _PeakRSS().start()
    verify, passes = {}, {}
    for p in PASSES:
        r = _run_pass(m, p, groups[p], part, device, dates, rf_threads, workers, only_traps)
        verify[p], passes[p] = r["verify"], r["provenance"]
    prov["passes"] = passes
    prov["memory"] = mem.stop()
    prov["finished"] = _now()
    prov["wall_time_s"] = round(time.time() - t0, 1)
    (part / "verify.json").write_text(json.dumps(verify, indent=2, default=str))
    (part / "provenance.json").write_text(json.dumps(prov, indent=2, default=str))
    (part / "done.json").write_text(json.dumps(
        {"key": key, "finished": prov["finished"], "wall_time_s": prov["wall_time_s"],
         "n_samples": {p: verify[p]["n_samples"] for p in PASSES},
         "verify_ok": all(verify[p]["ok"] for p in PASSES),
         "within_tolerance": all(verify[p]["within_tolerance"] for p in PASSES)}, indent=2))
    if out.exists():                      # --force: keep the previous result
        out.rename(out.with_name(f"{out.name}.bak_{dt.datetime.now():%Y%m%d_%H%M%S}"))
    part.rename(out)
    log.info("job %s complete in %.1f min -> %s", key, prov["wall_time_s"] / 60, out)


# --------------------------------------------------------------------------- #
# queue                                                                       #
# --------------------------------------------------------------------------- #
@dataclass
class Job:
    key: str
    kind: str                            # ckpt | rf
    out: Path
    log: Path
    est_min: float
    dates: list[str] | None = None


@dataclass
class Lane:
    name: str                            # gpu2, deep1 (deep model on the CPU), cpu1
    kind: str                            # ckpt | rf
    gpu: str | None = None


@dataclass
class _Running:
    job: Job
    lane: Lane
    proc: subprocess.Popen
    fh: object
    t0: float
    started: str
    extra: dict = field(default_factory=dict)


class _Stop(Exception):
    pass


def _raise_stop(signum, frame):                                 # noqa: ARG001
    raise _Stop(signal.Signals(signum).name)


def _physical_gpus(gpus: list[str] | None) -> tuple[list[str], str]:
    """(physical GPU ids, why). --gpus wins; then a single device in
    CUDA_VISIBLE_DEVICES; otherwise GPU 2. A list such as 0,1,2,3, an exported default
    of all cards, is not a selection and is ignored, because cuda:0 would be GPU 0."""
    if gpus:
        seen = []
        for g in gpus:
            if not str(g).isdigit():
                raise SystemExit(f"--gpus takes physical GPU indices, got {g!r}")
            if str(g) not in seen:
                seen.append(str(g))
        return seen, "--gpus"
    env = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if env and "," not in env and env.isdigit():
        return [env], "CUDA_VISIBLE_DEVICES"
    return [DEFAULT_GPU], "default"


def _lanes(gpus: list[str], args, kinds: set[str]) -> list[Lane]:
    lanes = []
    if "ckpt" in kinds:
        if args.device == "cpu":
            lanes += [Lane(f"deep{i + 1}", "ckpt") for i in range(len(gpus))]
        else:
            lanes += [Lane(f"gpu{g}", "ckpt", g) for g in gpus]
    if "rf" in kinds:
        lanes += [Lane(f"cpu{i + 1}", "rf") for i in range(max(0, args.rf_lanes))]
    return lanes


def _job_cmd(job: Job, lane: Lane, args) -> tuple[list[str], dict]:
    device = "cpu" if lane.kind == "rf" else args.device
    cmd = [sys.executable, str(SCRIPT), "--job", job.key, "--out", str(job.out),
           "--out-root", str(ROOT), "--device", device, "--rf-threads", str(args.rf_threads)]
    if args.workers is not None:
        cmd += ["--workers", str(args.workers)]
    elif lane.kind == "ckpt" and device == "cpu":
        cmd += ["--workers", "8"]                     # the config's 24 are for a GPU lane
    if args.torch_threads is not None:
        cmd += ["--torch-threads", str(args.torch_threads)]
    if job.dates:
        cmd += ["--dates", *job.dates]
    if args.traps:
        cmd += ["--traps", *args.traps]
    if PRED_ROOT != tg.DEFAULT_PRED:
        cmd += ["--pred-root", str(PRED_ROOT)]
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    env.setdefault("TQDM_MININTERVAL", "30")          # a progress line every ~30 s
    # A deep model on a GPU lane sees exactly that GPU (as cuda:0); every other job
    # sees none, so a CPU job can never create a CUDA context.
    env["CUDA_VISIBLE_DEVICES"] = lane.gpu if (lane.gpu and device.startswith("cuda")) else ""
    return cmd, env


def _start(job: Job, lane: Lane, args) -> _Running:
    cmd, env = _job_cmd(job, lane, args)
    job.log.parent.mkdir(parents=True, exist_ok=True)
    fh = open(job.log, "a")
    fh.write(f"\n===== {_now()}  lane {lane.name}  CUDA_VISIBLE_DEVICES="
             f"{env['CUDA_VISIBLE_DEVICES']!r}\n{' '.join(cmd)}\n")
    fh.flush()
    # Own process group: a stop reaches the job and its dataloader workers at once.
    proc = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT,
                            cwd=str(tg.REPO), start_new_session=True)
    _say(f"[{_now()}] start   {job.key:8s} on {lane.name:6s} PID {proc.pid:<8d} "
         f"(estimate {job.est_min:5.1f} min) -> {_rel(job.log)}")
    return _Running(job, lane, proc, fh, time.time(), _now())


def _verify_summary(out: Path) -> dict:
    try:
        v = json.loads((out / "verify.json").read_text())
    except (OSError, ValueError):
        return {}
    return {p: {k: v[p].get(k) for k in ("n_samples", "sample_ids_equal", "max_abs_dev",
                                          "max_abs_dev_lt_date_mean", "within_tolerance")}
            for p in PASSES if p in v}


def _finish(r: _Running, rc: int, logs_dir: Path, note: str = "") -> dict:
    r.fh.close()
    minutes = (time.time() - r.t0) / 60
    rec = {"key": r.job.key, "lane": r.lane.name, "returncode": rc,
           "minutes": round(minutes, 2), "started": r.started, "finished": _now(),
           "out": str(r.job.out), "log": str(r.job.log)}
    if note:
        rec["note"] = note
    if rc == 0:
        rec["verify"] = _verify_summary(r.job.out)
    with open(logs_dir / "run_log.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    state = "ok" if rc == 0 else (note or f"FAILED (exit {rc})")
    tol = ""
    if rc == 0 and rec["verify"]:
        worst = max((v.get("max_abs_dev_lt_date_mean") or 0.0) for v in rec["verify"].values())
        ok = all(v.get("within_tolerance") for v in rec["verify"].values())
        tol = f"  trap-date mean max |dev| {worst:.2g}" + ("" if ok else "  WARNING: beyond "
                                                            f"{TOL_LT_DATE} LAI")
    _say(f"[{_now()}] {state:7s} {r.job.key:8s} on {r.lane.name:6s} {minutes:6.1f} min{tol}")
    if rc != 0 and not note:
        try:
            tail = r.job.log.read_text(errors="replace").splitlines()[-15:]
        except OSError:
            tail = []
        _say("        last log lines:\n          " + "\n          ".join(tail))
    return rec


def run_queue(jobs: list[Job], lanes: list[Lane], args, logs_dir: Path, *,
              force: bool) -> tuple[list[dict], list[str]]:
    """Run the jobs on their lanes, longest first per lane type, until all ended."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    order = {m.key: i for i, m in enumerate(tg.ALL_METHODS)}
    todo, skipped = _todo(jobs, _running_outs(), force)
    for s in skipped:
        _say(f"[{_now()}] skip    {s}")
    pending = {kind: deque(sorted([j for j in todo if j.kind == kind],
                                  key=lambda j: (-j.est_min, order[j.key])))
               for kind in ("ckpt", "rf")}
    for kind, q in pending.items():
        if q and not any(lane.kind == kind for lane in lanes):
            raise SystemExit(f"{len(q)} {kind} job(s) but no lane for them")
    running: dict[str, _Running] = {}
    results = []
    stop_new = False
    # A lane on a busy or broken GPU fails each job within a minute and would pull and
    # fail the whole queue of its kind. After LANE_MAX_FAILS failures in a row it takes
    # no new job while another lane of its kind is in service; the last one never retires.
    fails: dict[str, int] = {}
    retired: set[str] = set()
    hb_every, last_hb = max(1.0, args.heartbeat * 60), time.time()
    t_start = time.time()
    old = {s: signal.signal(s, _raise_stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        while True:
            for lane in lanes:
                if lane.name in running or lane.name in retired or stop_new:
                    continue
                q = pending[lane.kind]
                while q:
                    job = q.popleft()
                    # Checked again at launch: another process may have taken it meanwhile.
                    st = _status(job.out, _running_outs())
                    if st == "running" or (st == "done" and not force):
                        _say(f"[{_now()}] skip    {job.key} ({st} meanwhile)")
                        skipped.append(f"{job.key} ({st} meanwhile)")
                        continue
                    running[lane.name] = _start(job, lane, args)
                    break
            if not running and (stop_new or not any(pending.values())):
                break
            time.sleep(args.poll)
            for name, r in list(running.items()):
                rc = r.proc.poll()
                if rc is None:
                    continue
                results.append(_finish(r, rc, logs_dir))
                del running[name]
                fails[name] = fails.get(name, 0) + 1 if rc != 0 else 0
                if fails[name] >= LANE_MAX_FAILS and any(
                        ln.kind == r.lane.kind and ln.name != name and ln.name not in retired
                        for ln in lanes):
                    retired.add(name)
                    _say(f"[{_now()}] retire  lane {name} after {fails[name]} failed jobs in a "
                         f"row (busy or broken GPU?); the queued {r.lane.kind} jobs go to "
                         f"the other lane(s)")
                if rc != 0 and args.stop_on_error and not stop_new:
                    stop_new = True
                    _say(f"[{_now()}] --stop-on-error: no new jobs; waiting for "
                         f"{len(running)} running job(s)")
            if time.time() - last_hb >= hb_every and running:
                last_hb = time.time()
                now = ", ".join(f"{r.job.key} on {r.lane.name} {(time.time() - r.t0) / 60:.0f}/"
                                f"{r.job.est_min:.0f} min" for r in running.values())
                left = sum(len(q) for q in pending.values())
                _say(f"[{_now()}] status  {_hm((time.time() - t_start) / 60)} elapsed | "
                     f"running: {now} | finished {len(results)}, queued {left}")
    except _Stop as exc:
        _say(f"[{_now()}] received {exc}: stopping {len(running)} running job(s)")
        for r in running.values():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(r.proc.pid, signal.SIGTERM)
        deadline = time.time() + 30
        for r in running.values():
            try:
                r.proc.wait(timeout=max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(r.proc.pid, signal.SIGKILL)
                r.proc.wait()
            rc = r.proc.returncode            # a job may have finished just before the stop
            results.append(_finish(r, rc, logs_dir, note="" if rc == 0 else "interrupted"))
        running.clear()
        raise
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    return results, skipped


def _plan(jobs: list[Job], lanes: list[Lane]) -> dict[str, list[tuple[Job, float, float]]]:
    """The queue's assignment, simulated: longest job first to the lane free first."""
    order = {m.key: i for i, m in enumerate(tg.ALL_METHODS)}
    plan = {lane.name: [] for lane in lanes}
    free = {lane.name: 0.0 for lane in lanes}
    for kind in ("ckpt", "rf"):
        ls = [lane for lane in lanes if lane.kind == kind]
        for j in sorted([j for j in jobs if j.kind == kind],
                        key=lambda j: (-j.est_min, order[j.key])):
            if not ls:
                continue
            lane = min(ls, key=lambda x: free[x.name])
            plan[lane.name].append((j, free[lane.name], free[lane.name] + j.est_min))
            free[lane.name] += j.est_min
    return plan


def _select(args) -> list[tg.Method]:
    # ALL_METHODS = the paper's METHODS + tier 5; the default tiers (1-3) select exactly
    # the paper's models, tier 5 only when asked (--tiers 5 / --only exp18...).
    learned = [m for m in tg.ALL_METHODS if m.kind in ("ckpt", "rf")]
    if args.only:
        known = {m.key for m in tg.ALL_METHODS}
        unknown = set(args.only) - known
        if unknown:
            raise SystemExit(f"unknown key(s): {sorted(unknown)}; known: "
                             f"{[m.key for m in learned]}")
        if set(args.only) - {m.key for m in learned}:
            raise SystemExit("plot_gap has no vertical profile: it keeps its cylinder values "
                             "in every view-cone variant and is not a job here")
        sel = [m for m in learned if m.key in set(args.only)]
    else:
        sel = [m for m in learned if m.tier in set(args.tiers)]
    if args.kinds:
        sel = [m for m in sel if m.kind in set(args.kinds)]
    if not sel:
        raise SystemExit("no model selected")
    return sel


def _jobs(sel: list[tg.Method]) -> list[Job]:
    return [Job(m.key, m.kind, ROOT / m.key, LOGS / f"{m.key}.log", _est_min(m.key))
            for m in sel]


def _todo(jobs: list[Job], running: set[Path], force: bool) -> tuple[list[Job], list[str]]:
    """(jobs a queue started now would run, 'key (status)' of the others)."""
    todo, skip = [], []
    for j in jobs:
        st = _status(j.out, running)
        if st == "running" or (st == "done" and not force):
            skip.append(f"{j.key} ({st})")
        else:
            todo.append(j)
    return todo, skip


def _gpu_status(gpu: str) -> str:
    note = drv._gpu_note(gpu)
    try:
        uuid = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=uuid",
                               "--format=csv,noheader"], capture_output=True, text=True,
                              timeout=20).stdout.strip()
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                               "--format=csv,noheader"], capture_output=True, text=True,
                              timeout=20).stdout.strip().splitlines()
        mine = [a for a in apps if uuid and a.startswith(uuid)]
        note += f"; {len(mine)} compute process(es)" + (
            ": " + "; ".join(a.split(",", 1)[1].strip() for a in mine) if mine else "")
    except Exception as exc:                                     # pragma: no cover
        note += f" (process query failed: {exc})"
    return note


def _resources(plan: dict, lanes: list[Lane], args) -> list[str]:
    n_deep = sum(1 for lane in lanes if lane.kind == "ckpt" and plan[lane.name])
    n_rf = sum(1 for lane in lanes if lane.kind == "rf" and plan[lane.name])
    w = args.workers if args.workers is not None else 8 if args.device == "cpu" else int(
        load_config(str(tg.ECOSENSE_CFG))["eval"].get("num_workers", 24))
    cores = n_deep * (w + 1) + n_rf * args.rf_threads
    ncpu = os.cpu_count() or 0
    load1 = os.getloadavg()[0]
    vm = None
    with contextlib.suppress(Exception):
        import psutil
        vm = psutil.virtual_memory()
    du = shutil.disk_usage(tg.REPO / "runs")
    ram = n_deep * DEEP_RSS_GB + n_rf * RF_RSS_GB[1]
    n_jobs = sum(len(v) for v in plan.values())
    lines = [
        f"CPU   {n_deep} deep lane(s) x ({w} dataloader workers + 1) + {n_rf} RF lane(s) x "
        f"{args.rf_threads} thread(s) = ~{cores} cores of {ncpu} logical CPUs "
        f"(1-min load now {load1:.1f})" + ("  WARNING: more than the idle CPUs"
                                          if cores + load1 > ncpu else ""),
        f"RAM   RF job {RF_RSS_GB[0]:.1f}-{RF_RSS_GB[1]:.1f} GB RSS (measured; forests "
        f"1.06-1.40 GB on disk); deep job <= ~{DEEP_RSS_GB:.0f} GB with 24 workers (~0.4 GiB "
        f"per worker measured, main process estimated) -> ~{ram:.0f} GB for this plan"
        + (f"; available now {vm.available / 2**30:.0f} of {vm.total / 2**30:.0f} GB"
           if vm else ""),
        "GPU   one model at batch 32 x 16,384 points without gradients: not measured, "
        "estimated a few GB per lane (the same models trained at batch 32 with gradients "
        "on these 48 GB A6000s)",
        f"disk  ~5-10 MB of profiles per model ({n_jobs} job(s) ~{0.01 * n_jobs:.2f} GB); "
        f"free on the runs/ volume: {du.free / 2**40:.1f} TiB",
        "I/O   every job, deep model and Random Forest alike, reads the 99,408 selected "
        "sample files once: 193 GiB of the 214 GiB samples folder (mostly page cache here)",
    ]
    return lines


def _print_plan(plan: dict, lanes: list[Lane], args, running: set[Path]) -> float:
    w = args.workers if args.workers is not None else \
        "8" if args.device == "cpu" else "24 (config)"
    totals = {}
    for lane in lanes:
        rows = plan[lane.name]
        if not rows:
            continue
        what = (f"physical GPU {lane.gpu}, cuda:0, {w} dataloader workers" if lane.gpu else
                f"deep model on the CPU, {w} dataloader workers" if lane.kind == "ckpt" else
                f"Random Forest, {args.rf_threads} thread(s)")
        totals[lane.name] = rows[-1][2]
        _say(f"  lane {lane.name:6s} ({what})   total {_hm(rows[-1][2])}")
        for j, a, b in rows:
            m = tg.METHOD[j.key]
            st = _status(j.out, running)
            _say(f"      {_hm(a):>12s} -> {_hm(b):>12s}  {j.key:8s} {j.kind:5s} t{m.tier} "
                 f"{'redo' if st == 'done' else st:11s} {j.est_min:6.1f} min  {m.label}")
    if totals:
        lane, t = max(totals.items(), key=lambda kv: kv[1])
        _say(f"  wall time ~{_hm(t)} (longest lane: {lane}); job durations measured in "
             f"the 9-trap run for 37,278 samples x {SCALE:.3f}, +-20 % with concurrent lanes")
        if args.device == "cpu" and any(ln.kind == "ckpt" and plan[ln.name] for ln in lanes):
            _say("  (--device cpu: the deep-model durations above are GPU durations; on the CPU "
                 "a point network ran ~25x slower in the smoke test)")
        return t
    _say("  nothing to run")
    return 0.0


def dry_run(sel: list[tg.Method], gpus: list[str], why: str, args) -> int:
    problems = []
    groups = tg.trap_groups(load_config(str(tg.ECOSENSE_CFG)))
    _say(f"output root: {_rel(ROOT)}/<key>/   logs: {_rel(LOGS)}/")
    # 1. samples, exactly as the jobs discover them
    discovered = {}
    for p in PASSES:
        t0 = time.time()
        cfg = drv._eval_cfg(groups[p], ROOT / "_dry_run")       # no folder is created
        files, samples_dir, _, radius = drv._discover(cfg, groups[p], None)
        stems = [Path(f).stem for f in files]
        cubes = pd.Series([s.split("__c")[0] for s in stems]).value_counts()
        dates = {_date_of(s) for s in stems}
        gib = sum(os.path.getsize(f) for f in files) / 2**30
        ok = len(files) == EXPECTED[p] and bool((cubes == FOOTPRINTS).all())
        if not ok:
            problems.append(f"pass {p}: {len(files)} samples, expected {EXPECTED[p]}")
        discovered[p] = set(stems)
        _say(f"pass {p:13s}: {len(groups[p]):2d} traps x {len(dates)} flights x "
             f"{sorted(set(cubes))} footprints = {len(files):,} samples ({gib:.1f} GiB, buffer "
             f"{radius} m) {'ok' if ok else 'MISMATCH, expected ' + format(EXPECTED[p], ',')}"
             f"  [{time.time() - t0:.1f} s]")
    n_all = sum(len(v) for v in discovered.values())
    _say(f"all 24 traps: {n_all:,} samples per model "
         f"({'ok' if n_all == sum(EXPECTED.values()) else 'MISMATCH'}: "
         f"{EXPECTED['deciduous']:,} + {EXPECTED['mixed_conifer']:,} = "
         f"{sum(EXPECTED.values()):,}) from {samples_dir}")
    # 2. models and stored predictions
    running = _running_outs()
    _say(f"\n{'key':8s} {'kind':5s} {'tier':>4s} {'status':11s} {'model file':16s} "
         f"{'stored deciduous':22s} {'stored mixed/conifer':22s} label")
    for m in sel:
        mf = "MISSING" if not m.model_file.is_file() else \
            f"ok {m.model_file.stat().st_size / 1e9:5.2f} GB" if m.kind == "rf" else \
            f"ok {m.model_file.stat().st_size / 1e6:5.1f} MB"
        if m.rf_config and not (tg.REPO / m.rf_config).is_file():
            mf = "RF CONFIG MISSING"
        if not mf.startswith("ok"):
            problems.append(f"{m.key}: {mf.lower()} ({m.model_file})")
        cells = []
        for p in PASSES:
            f, fp = _stored_files(m, p)
            if not f.is_file():
                cells.append("MISSING")
                problems.append(f"{m.key}: stored per-sample file missing: {f}")
                continue
            ids = pd.read_csv(f, usecols=["sample_id"])["sample_id"]
            same = set(ids) == discovered[p] and len(ids) == len(discovered[p])
            cells.append(f"{len(ids):,} {'= samples' if same else 'DIFFERENT'}"
                         f"{'' if fp.is_file() else ', no profile'}")
            if not same:
                problems.append(f"{m.key}: stored ids of pass {p} differ from the samples")
        st = _status(ROOT / m.key, running)
        extra = ""
        if st == "done":
            with contextlib.suppress(Exception):
                pr = json.loads((ROOT / m.key / "provenance.json").read_text())
                vs = _verify_summary(ROOT / m.key)
                worst = max(v["max_abs_dev_lt_date_mean"] for v in vs.values())
                extra = f"  [{pr['wall_time_s'] / 60:.1f} min, trap-date max |dev| {worst:.2g}]"
        _say(f"{m.key:8s} {m.kind:5s} {m.tier:>4d} {st:11s} {mf:16s} {cells[0]:22s} "
             f"{cells[1]:22s} {m.label}{extra}")
    # 3. plan per lane
    jobs = _jobs(sel)
    todo, skip = _todo(jobs, running, args.force)
    lanes = _lanes(gpus, args, {j.kind for j in todo})
    plan = _plan(todo, lanes)
    _say(f"\nplan ({len(todo)} job(s); longest first per lane type; not scheduled: "
         f"{', '.join(skip) or 'none'}):")
    _print_plan(plan, lanes, args, running)
    # 4. GPUs, other processes, resources
    if any(lane.gpu for lane in lanes):
        _say(f"\nGPU lanes ({why}):")
        for g in gpus:
            _say(f"  physical GPU {g}: {_gpu_status(g)}")
    others = _live_instances()
    if others:
        _say("\nactive processes of this script:")
        for line in _describe(others):
            _say(f"  {line}")
        if any(_role(a) == "queue" for _, a in others):
            _say("  a queue is alive: a new queue would refuse to start")
    _say("\nresources (estimate):")
    for line in _resources(plan, lanes, args):
        _say(f"  {line}")
    if problems:
        _say(f"\n{len(problems)} problem(s): fix them before the real run:")
        for p in problems:
            _say(f"  - {p}")
        return 1
    _say("\ninput checks passed")
    return 0


def smoke(key: str, gpus: list[str], args) -> int:
    m = tg.METHOD[key]
    if m.kind not in ("ckpt", "rf"):
        raise SystemExit(f"{key}: kind {m.kind} has no vertical profile")
    job = Job(key, m.kind, SMOKE_ROOT / key, SMOKE_ROOT / "_logs" / f"smoke_{key}.log",
              _est_min(key) / 38, dates=list(args.smoke_dates))
    lanes = [ln for ln in _lanes(gpus[:1], args, {m.kind}) if ln.kind == m.kind][:1] \
        or [Lane("cpu1", "rf")]
    _say(f"smoke test: {key} ({m.label}), both passes, flight(s) {' '.join(job.dates)}, "
         f"lane {lanes[0].name}, device {'cpu' if m.kind == 'rf' else args.device} -> "
         f"{_rel(job.out)}")
    args.poll = min(args.poll, 2.0)
    results, _ = run_queue([job], lanes, args, SMOKE_ROOT / "_logs", force=True)
    rc = results[0]["returncode"] if results else 1
    if rc == 0:
        v = json.loads((job.out / "verify.json").read_text())
        pr = json.loads((job.out / "provenance.json").read_text())
        _say(json.dumps(v, indent=2))
        _say(f"seconds per pass: " + ", ".join(
            f"{p} {pr['passes'][p]['seconds_total']}" for p in PASSES)
            + f"; memory: {pr['memory']}")
        for p in PASSES:
            z = np.load(job.out / f"profiles_{p}.npz", allow_pickle=False)
            _say(f"profiles_{p}.npz: " + ", ".join(f"{k} {z[k].dtype} {z[k].shape}"
                                                    for k in z.files)
                 + f"; {(job.out / f'profiles_{p}.npz').stat().st_size / 2**20:.2f} MiB")
        _say(f"smoke test passed -> {_rel(job.out)}")
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true",
                    help="plan per lane, input checks, time and resource estimate")
    ap.add_argument("--tiers", nargs="+", type=int, default=[1, 2, 3],
                    help="method tiers (default 1 2 3: the paper's 14 learned models; "
                         "4 = deciduous set, 5 = experimental exp18*, exp20*)")
    ap.add_argument("--only", nargs="+", default=None, metavar="KEY")
    ap.add_argument("--kinds", nargs="+", choices=["ckpt", "rf"], default=None)
    ap.add_argument("--gpus", nargs="+", default=None, metavar="N",
                    help="physical GPU indices, one deep job at a time on each; default: a "
                         "single GPU named in CUDA_VISIBLE_DEVICES, else 2")
    ap.add_argument("--rf-lanes", type=int, default=3,
                    help="Random Forests running at the same time on the CPU (default 3)")
    ap.add_argument("--rf-threads", type=int, default=1,
                    help="threads per Random Forest prediction (n_jobs); default 1, 3x "
                         "faster than 40 for one-sample predictions, identical results")
    ap.add_argument("--device", choices=["cuda:0", "cpu"], default="cuda:0",
                    help="device of the deep models (default cuda:0 on each GPU lane); cpu "
                         "hides every GPU from the job")
    ap.add_argument("--workers", type=int, default=None,
                    help="dataloader workers per deep job (default: eval.num_workers of "
                         "configs/ecosense.yaml, 24, on a GPU lane; 8 with --device cpu)")
    ap.add_argument("--torch-threads", type=int, default=None,
                    help="torch intra-op threads of a deep job (default: torch's own on the "
                         "GPU, 8 on the CPU)")
    ap.add_argument("--force", action="store_true",
                    help="redo finished models (the old folder is kept as <key>.bak_<time>)")
    ap.add_argument("--stop-on-error", action="store_true",
                    help="start no new job after a failure (default: continue)")
    ap.add_argument("--smoke", nargs="?", const="", default=None, metavar="KEY",
                    help="one model, both passes, one flight -> _smoke/<KEY>; default "
                         "exp16d, or the first selected model if --only/--kinds excludes it")
    ap.add_argument("--smoke-dates", nargs="+", default=[SMOKE_DATE], metavar="YYYY-MM-DD",
                    help=f"flight(s) of the smoke test (default {SMOKE_DATE})")
    ap.add_argument("--out-root", default=str(DEFAULT_ROOT),
                    help=f"output root (default {_rel(DEFAULT_ROOT)})")
    ap.add_argument("--pred-root", default=None,
                    help=f"stored mixed/coniferous predictions to verify against (default "
                         f"{_rel(tg.DEFAULT_PRED)})")
    ap.add_argument("--traps", nargs="+", default=None, metavar="LT",
                    help="restrict both passes to these traps (at least one per pass); for "
                         "rehearsals: refused for a queue into the default output root")
    ap.add_argument("--poll", type=float, default=10.0, help="seconds between job polls")
    ap.add_argument("--heartbeat", type=float, default=15.0,
                    help="minutes between status lines in the overview log")
    # internal: one job in this process
    ap.add_argument("--job", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--dates", nargs="+", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    _set_root(Path(args.out_root))
    global PRED_ROOT
    if args.pred_root:
        PRED_ROOT = Path(args.pred_root).resolve()
    only_traps = {str(t).upper() for t in args.traps} if args.traps else None
    if only_traps:
        args.traps = sorted(only_traps)
        if not args.job:
            groups = tg.trap_groups(load_config(str(tg.ECOSENSE_CFG)))
            bad = [p for p in PASSES if not only_traps & set(groups[p])]
            unknown = sorted(only_traps - set(groups["all"]))
            if unknown or bad:
                raise SystemExit(f"--traps {' '.join(args.traps)}: "
                                 + (f"unknown {unknown}; " if unknown else "")
                                 + (f"no trap of pass(es) {bad}" if bad else ""))
            if args.smoke is None and not args.dry_run and ROOT == DEFAULT_ROOT.resolve():
                raise SystemExit("--traps writes partial models: give --out-root (or --smoke)")

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    if args.job:
        # scikit-learn 1.8 warns once per tree per prediction that its global config is
        # not handed to the worker threads (~600 lines per sample). The project never
        # sets that config, so there is nothing to hand over.
        warnings.filterwarnings("ignore", message=r".*sklearn\.utils\.parallel\.delayed")
        run_job(args.job, Path(args.out), args.device, args.dates, args.rf_threads,
                args.workers, args.torch_threads, only_traps)
        return 0

    gpus, why = _physical_gpus(args.gpus)
    if args.smoke is not None:
        key = args.smoke
        if not key:
            sel = _select(args)
            key = "exp16d" if "exp16d" in {m.key for m in sel} else sel[0].key
        if key not in tg.METHOD:
            raise SystemExit(f"unknown key {key}")
        return smoke(key, gpus, args)

    sel = _select(args)
    if args.dry_run:
        return dry_run(sel, gpus, why, args)

    others = [(pid, a) for pid, a in _live_instances() if _role(a) == "queue"]
    if others:
        _say("another queue of this script is still alive:")
        for line in _describe(others):
            _say(f"  {line}")
        _say(f"stop it first (kill {' '.join(str(p) for p, _ in others)}) or let it finish; "
             f"finished models are skipped and interrupted ones redone at the next start.")
        return 2
    jobs = _jobs(sel)
    running = _running_outs()
    todo, _ = _todo(jobs, running, args.force)
    if any(j.kind == "rf" for j in jobs) and args.rf_lanes < 1:
        raise SystemExit("Random Forests selected but --rf-lanes < 1")
    lanes = _lanes(gpus, args, {j.kind for j in jobs})
    LOGS.mkdir(parents=True, exist_ok=True)
    pidfile = LOGS / "queue.pid"
    pidfile.write_text(f"{os.getpid()}\n")
    t0 = time.time()
    try:
        _say(f"[{_now()}] queue PID {os.getpid()}: {len(sel)} model(s) selected "
             f"({' '.join(m.key for m in sel)}); {len(todo)} to run; lanes "
             f"{' '.join(ln.name for ln in lanes) or '-'} (GPUs: {why}); output {_rel(ROOT)}")
        for g in gpus if any(ln.gpu for ln in lanes) else []:
            _say(f"  physical GPU {g}: {_gpu_status(g)}")
        _print_plan(_plan(todo, lanes), lanes, args, running)
        results, skipped = run_queue(jobs, lanes, args, LOGS, force=args.force)
    except _Stop:
        _say(f"[{_now()}] queue stopped; finished models are kept, the interrupted ones "
             f"are redone at the next start")
        return 143
    finally:
        with contextlib.suppress(OSError):
            if pidfile.read_text().strip() == str(os.getpid()):
                pidfile.unlink()
    failed = [r["key"] for r in results if r["returncode"] != 0]
    _say(f"\nsummary ({_hm((time.time() - t0) / 60)} wall time):")
    _say(f"  {'key':8s} {'lane':6s} {'result':8s} {'minutes':>8s}  "
         f"{'deciduous: ids, trap-date max |dev|':36s} mixed/conifer: ids, trap-date max |dev|")
    for r in results:
        cells = []
        for p in PASSES:
            v = (r.get("verify") or {}).get(p) or {}
            dev = v.get("max_abs_dev_lt_date_mean")
            cells.append(f"{'=' if v.get('sample_ids_equal') else '?'} "
                         f"{dev if dev is not None else float('nan'):.2g}"
                         + ("" if v.get("within_tolerance", True) else " WARNING")
                         if v else "-")
        res = "ok" if r["returncode"] == 0 else f"exit {r['returncode']}"
        _say(f"  {r['key']:8s} {r['lane']:6s} {res:8s} {r['minutes']:8.1f}  {cells[0]:36s} "
             f"{cells[1]}")
    if skipped:
        _say(f"  skipped: {', '.join(skipped)}")
    done = [m.key for m in sel if _status(ROOT / m.key) == "done"]
    _say(f"\n{len(done)}/{len(sel)} done" + (f"; FAILED: {' '.join(failed)} (see "
                                             f"{_rel(LOGS)}/<key>.log)" if failed else ""))
    if len(done) == len(sel):
        _say(f"next: stage B (view-cone predictions) reads {_rel(ROOT)}/<key>/profiles_*.npz")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
