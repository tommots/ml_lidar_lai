#!/usr/bin/env bash
# Launcher for scripts/run_ecosense_mixed_conifer_inference.py: every pending job on
# physical GPU 2, detached (nohup), with a log. All GPU jobs run first, then the CPU
# jobs (Random Forests, gap fraction); the queue refuses to start while another run
# of the driver is still alive. Finished jobs are skipped, so the same command
# resumes after an interruption.
#
#   bash scripts/run_ecosense_mixed_conifer_inference.sh            # all pending jobs
#   bash scripts/run_ecosense_mixed_conifer_inference.sh --tiers 1  # tier 1: the core methods
#   GPU=1 bash scripts/run_ecosense_mixed_conifer_inference.sh      # another GPU
#
# Per-job logs: runs/ecosense_mixed_conifer_traps/_logs/<key>.log; the overview in
# _logs/run_<timestamp>.log.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_PY="${CONDA_EXE:+${CONDA_EXE%/bin/conda}/envs/ml_lidar_lai/bin/python}"  # the conda env ml_lidar_lai
[[ -x "$DEFAULT_PY" ]] || DEFAULT_PY="${CONDA_EXE:+${CONDA_EXE%/bin/conda}/envs/dl_lidar_lai/bin/python}"  # or one named dl_lidar_lai
if [[ -z "${PY:-}" ]]; then
  if [[ -n "$DEFAULT_PY" && -x "$DEFAULT_PY" ]]; then PY="$DEFAULT_PY"; else PY="$(command -v python)"; fi
fi
LOGS=runs/ecosense_mixed_conifer_traps/_logs
GPU=${GPU:-2}

cd "$REPO"
mkdir -p "$LOGS"
LOG="$LOGS/run_$(date +%Y%m%d_%H%M%S).log"
nohup "$PY" scripts/run_ecosense_mixed_conifer_inference.py --gpu "$GPU" "$@" > "$LOG" 2>&1 &
PID=$!
# A queue that refuses to start (another run still active) or a --dry-run ends
# within seconds: show its output instead of claiming it runs.
sleep 3
if kill -0 "$PID" 2>/dev/null; then
    echo "started PID $PID on physical GPU $GPU"
    echo "overview log: $LOG"
    echo "follow with:  tail -f $LOG"
else
    rc=0
    wait "$PID" || rc=$?
    cat "$LOG"
    exit "$rc"
fi
