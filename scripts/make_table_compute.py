#!/usr/bin/env python
"""Computing environment of the study (paper: Appendix app:compute).

Collects the hardware, software and resource figures the appendix quotes from the records the
pipeline wrote while it ran, so that none of them is typed in by hand.

1. Host (host.json)
   CPU model, physical cores and logical CPUs, the memory the kernel reports, and the GPUs, read on
   the machine that ran the scans and the training (the host name the paper's run manifests record,
   training_host()). The script stops on any other machine, because these values describe the machine it
   runs on. The growpy and HELIOS++ trees are set as upstream locations (src/ml_lidar_lai/utils/upstream.py).
2. Virtual laser scanning (scans.csv)
   For each of the 73 stands of the v2 data, the scan run recorded in
   data/v2/checks/v2_scans.json, and from its scan_report/metrics.json the size of the
   scanned mesh, the peak memory of the scan worker (peak_rss_gb_external: measured by the driver
   process over the whole worker lifetime; the per-stage peaks can be starved, see the note in
   metrics.json), the wall time and the number of HELIOS++ threads.
3. Model training (training.csv)
   For each neural run of the paper (exp21 to exp23, every runs/v2_*zshift_exp2[123]* folder with a
   run_manifest.json), the duration, the DDP world size (number of GPUs) and the software versions
   recorded in the manifest; for the Random Forest runs, the joblib pool size (n_jobs) from
   random_forest/fit_summary.json.
4. Software of the data generation (in summary.json)
   The Grove release named in the growpy README, the Blender (bpy) version pinned in growpy.yml, and
   the HELIOS++ source tree: its branch, git describe, the upstream branch it is based on (merge base,
   date) and the core files the local commits change.

summary.json collects the values the manuscript quotes. The resource budget of the study (40 CPU
cores, 500 GB RAM, 2 GPUs; BUDGET) is a project decision, documented in docs/DESIGN.md.
summary.json repeats it with that source and checks it against the records: 40 HELIOS++ threads,
40 Random Forest jobs, world size 2, peak scan memory below 500 GB.

Usage:  python scripts/make_table_compute.py [--out runs/summary/compute]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import socket
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import synthetic_data as SD  # noqa: E402  the synthetic datasets, read through the layout resolver
from ml_lidar_lai.utils import upstream as U  # noqa: E402

SCANS = SD.record("v2", "v2_scans.json")      # the scan record of v2 (the pulse10 scans of the 73 stands)
RUNS = REPO / "runs"
GROWPY = U.get("growpy")
HELIOS = U.get("helios")
HELIOS_UPSTREAM = "origin/alpha-doc"
CORE_PATHS = ["src", "python", "cmake", "CMakeLists.txt", "pyproject.toml"]
BUDGET = {"cpu_cores": 40, "ram_gb": 500, "gpus": 2,
          "source": "docs/DESIGN.md (resource budget)"}


def sh(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def git(*args: str) -> str:
    return sh("git", "-C", str(HELIOS), *args)


def training_host() -> str:
    """The one host name that the run manifests of the paper's neural runs record."""
    names = {json.loads((d / "run_manifest.json").read_text())["environment"]["hostname"]
             for d in RUNS.glob("v2_*zshift_exp2[123]*") if (d / "run_manifest.json").is_file()}
    if len(names) != 1:
        raise SystemExit(f"the run manifests record {len(names)} host names ({sorted(names)}), expected one")
    return names.pop()


def host_facts() -> dict:
    name, host = socket.gethostname(), training_host()
    if name != host:
        raise SystemExit(f"run on {host}: this host is {name}, and host.json describes the host it runs on")
    lscpu = dict(line.split(":", 1) for line in sh("lscpu").splitlines() if ":" in line)
    lscpu = {k.strip(): v.strip() for k, v in lscpu.items()}
    mem_kb = int(re.search(r"MemTotal:\s+(\d+) kB", Path("/proc/meminfo").read_text()).group(1))
    gpus = [dict(zip(("name", "memory_mib"), (s.strip() for s in row.split(","))))
            for row in sh("nvidia-smi", "--query-gpu=name,memory.total",
                          "--format=csv,noheader,nounits").splitlines()]
    return {"hostname": name, "cpu_model": lscpu["Model name"],
            "physical_cores": int(lscpu["Core(s) per socket"]) * int(lscpu["Socket(s)"]),
            "logical_cpus": int(lscpu["CPU(s)"]), "mem_total_gib": round(mem_kb / 2**20, 1),
            "gpus": gpus}


def scan_rows() -> list[dict]:
    record = json.loads(SCANS.read_text())
    rows = []
    for stand, s in sorted(record["stands"].items()):
        m = json.loads((Path(s["points_path"]).parents[1] / "scan_report" / "metrics.json").read_text())
        mesh_gb = m["obj_size_bytes"] / 1e9
        peak = m["peak_rss_gb_external"]
        rows.append({"stand": stand, "run": s["run"], "mesh_gb": round(mesh_gb, 3), "peak_rss_gb": peak,
                     "peak_over_mesh": round(peak / mesh_gb, 1), "wall_h": round(m["totals"]["wall_s"] / 3600, 2),
                     "threads": m["params"]["num_threads"], "scan_host": m["host"]})
    if len(rows) != record["n_stands"]:
        raise SystemExit(f"{len(rows)} scans for {record['n_stands']} stands in {SCANS}")
    return rows


def training_rows() -> list[dict]:
    rows = []
    for d in sorted(RUNS.glob("v2_*zshift_exp2[123]*")):
        man = d / "run_manifest.json"
        if man.is_file():
            m = json.loads(man.read_text())
            env = m["environment"]
            rows.append({"run": d.name, "kind": "neural", "duration_h": round(m["run"]["duration_s"] / 3600, 2),
                         "gpus": m["ddp"]["world_size"], "n_jobs": "", "host": env["hostname"],
                         "python": env["python"]["version"], "torch": env["packages"]["torch"],
                         "cuda": env["cuda"]["torch_cuda_version"], "cudnn": env["cuda"]["cudnn_version"],
                         "sklearn": env["packages"]["sklearn"]})
        fit = d / "random_forest" / "fit_summary.json"
        if fit.is_file():
            rows.append({"run": d.name, "kind": "random_forest", "duration_h": "", "gpus": 0,
                         "n_jobs": json.loads(fit.read_text())["params"]["n_jobs"], "host": "", "python": "",
                         "torch": "", "cuda": "", "cudnn": "", "sklearn": ""})
    return rows


def software() -> dict:
    grove = re.search(r"The Grove (\d+\.\d+)", (GROWPY / "README.md").read_text()).group(1)
    bpy = re.search(r"bpy==([\d.]+)", (GROWPY / "growpy.yml").read_text()).group(1)
    base = git("merge-base", "HEAD", HELIOS_UPSTREAM)
    changed = git("diff", "--name-only", base, "HEAD", "--", *CORE_PATHS).splitlines()
    return {"the_grove": grove, "blender_bpy": bpy,
            "helios": {"branch": git("rev-parse", "--abbrev-ref", "HEAD"), "describe": git("describe", "--tags"),
                       "upstream": HELIOS_UPSTREAM, "upstream_base": git("describe", "--tags", base),
                       "upstream_base_date": git("log", "-1", "--format=%ad", "--date=short", base),
                       "local_commits": int(git("rev-list", "--count", f"{base}..HEAD")),
                       "local_core_changes": changed}}


def spread(values: list[float]) -> dict:
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=RUNS / "summary" / "compute")
    out = ap.parse_args().out
    U.require("growpy", "helios")
    out.mkdir(parents=True, exist_ok=True)

    host, scans, train, sw = host_facts(), scan_rows(), training_rows(), software()
    neural = [r for r in train if r["kind"] == "neural"]
    forest = [r for r in train if r["kind"] == "random_forest"]
    top = max(scans, key=lambda r: r["peak_rss_gb"])
    summary = {
        "host": host, "budget": BUDGET, "software": sw,
        "training_software": {k: sorted({r[k] for r in neural}) for k in ("python", "torch", "cuda", "cudnn", "sklearn", "host")},
        "scans": {"n": len(scans), "threads": sorted({r["threads"] for r in scans}),
                  "peak_rss_gb": spread([r["peak_rss_gb"] for r in scans]),
                  "peak_over_mesh": spread([r["peak_over_mesh"] for r in scans]),
                  "mesh_gb": spread([r["mesh_gb"] for r in scans]),
                  "wall_h": spread([r["wall_h"] for r in scans]),
                  "largest_peak": {k: top[k] for k in ("stand", "mesh_gb", "peak_rss_gb")}},
        "training": {"n_neural": len(neural), "gpus": sorted({r["gpus"] for r in neural}),
                     "duration_h": spread([r["duration_h"] for r in neural]),
                     "random_forest_n_jobs": sorted({r["n_jobs"] for r in forest})},
    }
    summary["checks"] = {
        "scan_threads_within_budget": max(summary["scans"]["threads"]) <= BUDGET["cpu_cores"],
        "rf_jobs_within_budget": max(summary["training"]["random_forest_n_jobs"]) <= BUDGET["cpu_cores"],
        "gpus_within_budget": max(summary["training"]["gpus"]) <= BUDGET["gpus"],
        "scan_peak_below_ram_budget": summary["scans"]["peak_rss_gb"]["max"] < BUDGET["ram_gb"],
    }
    (out / "host.json").write_text(json.dumps(host, indent=2) + "\n", encoding="utf8")
    write_csv(out / "scans.csv", scans)
    write_csv(out / "training.csv", train)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
