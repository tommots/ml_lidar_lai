#!/usr/bin/env bash
# Launcher for scripts/run_ecosense_profile_inference.py (stage A of the view-cone
# pipeline): every pending learned model, detached (nohup), with an overview log.
# Deep models run one at a time on each GPU lane (GPUS, default "2" = physical GPU
# 2), Random Forests on 3 CPU lanes at the same time. Finished models are skipped,
# so the same command resumes after an interruption; the queue refuses to start
# while another queue of the driver is alive. --dry-run, --smoke and --help run in
# the foreground instead.
#
#   bash scripts/run_ecosense_profile_inference.sh                  # tiers 1-3, GPU 2
#   GPUS="2 3" bash scripts/run_ecosense_profile_inference.sh       # two GPU lanes
#   bash scripts/run_ecosense_profile_inference.sh --tiers 1 2 3 4  # + tier 4 models
#   bash scripts/run_ecosense_profile_inference.sh --dry-run        # plan + estimate
#
# Watch:  tail -f runs/ecosense_profiles/_logs/run_<time>.log   (start / ok / FAILED)
#         tail -f runs/ecosense_profiles/_logs/<key>.log        (one model's progress)
# Stop:   kill $(cat runs/ecosense_profiles/_logs/queue.pid)    (queue + running jobs)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_PY="${CONDA_EXE:+${CONDA_EXE%/bin/conda}/envs/ml_lidar_lai/bin/python}"  # the conda env ml_lidar_lai
[[ -x "$DEFAULT_PY" ]] || DEFAULT_PY="${CONDA_EXE:+${CONDA_EXE%/bin/conda}/envs/dl_lidar_lai/bin/python}"  # or one named dl_lidar_lai
if [[ -z "${PY:-}" ]]; then
  if [[ -n "$DEFAULT_PY" && -x "$DEFAULT_PY" ]]; then PY="$DEFAULT_PY"; else PY="$(command -v python)"; fi
fi
S=scripts/run_ecosense_profile_inference.py
OUT_ROOT=${OUT_ROOT:-runs/ecosense_profiles}
GPUS=${GPUS:-2}

cd "$REPO"
for a in "$@"; do
    case "$a" in
        --dry-run|--smoke|--smoke=*|-h|--help)
            # shellcheck disable=SC2086
            exec "$PY" "$S" --gpus $GPUS --out-root "$OUT_ROOT" "$@" ;;
    esac
done
LOGS="$OUT_ROOT/_logs"
mkdir -p "$LOGS"
LOG="$LOGS/run_$(date +%Y%m%d_%H%M%S).log"
# shellcheck disable=SC2086
nohup "$PY" "$S" --gpus $GPUS --out-root "$OUT_ROOT" "$@" > "$LOG" 2>&1 &
PID=$!
# A queue that refuses to start (another queue alive, bad arguments) ends within
# seconds: show its output instead of claiming it runs.
sleep 5
if kill -0 "$PID" 2>/dev/null; then
    echo "started queue PID $PID (GPU lanes: $GPUS)"
    echo "overview log: $LOG"
    echo "follow with:  tail -f $LOG"
    echo "stop with:    kill $PID    (stops the queue and its running jobs; a rerun resumes)"
else
    rc=0
    wait "$PID" || rc=$?
    cat "$LOG"
    exit "$rc"
fi
