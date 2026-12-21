#!/usr/bin/env bash
# ── run_batch_scan.sh ───────────────────────────────────────────────
# Launch the batch HELIOS scan inside the resource-limited Docker
# container 'helios-bench', inside a tmux session so it survives an
# SSH/VPN drop.
#
# Usage:
#   ./scripts/run_batch_scan.sh                       # all stands, biggest first
#   ./scripts/run_batch_scan.sh --sort size-asc       # smallest first
#   ./scripts/run_batch_scan.sh --dry-run             # just show the order
#   ./scripts/run_batch_scan.sh --obj /path/a.obj /path/b.obj
#   ./scripts/run_batch_scan.sh --limit 2 --sort size-asc   # quick smoke test
#
# Every argument is passed straight through to scripts/batch_scan.py,
# so all of its flags (--sort, --obj, --root, --force, --limit,
# --timeout-min, --threads, --no-ground, …) work here unchanged.
#
# Env vars: MESH_DIR (required: the folder of the stand meshes, mounted read-only);
# optional CPUS=40  MEMORY=600g  THREADS=40  SESSION=helios-batch
#
# Watch progress / reattach after a dropped connection:
#   ./scripts/run_batch_scan.sh --attach
#   (equivalently: docker exec -it helios-bench tmux attach -t helios-batch)

set -euo pipefail

# ── Configuration ───────────────────────────────────────────────────
CPUS="${CPUS:-40}"
MEMORY="${MEMORY:-600g}"
THREADS="${THREADS:-40}"
IMAGE_NAME="${IMAGE_NAME:-helios-bench}"
CONTAINER_NAME="${CONTAINER_NAME:-helios-bench}"
TMUX_SESSION="${SESSION:-helios-batch}"

HELIOS_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MESH_DIR="${MESH_DIR:-}"   # the folder of the stand meshes, mounted read-only into the container
OUTPUT_DIR="${HELIOS_DIR}/example_notebooks/output"

HOST_UID="$(id -u)"
HOST_GID="$(id -g)"

# Kept so error messages can echo back the full command the user typed
# ("$*" inside a function would expand to the function's own arguments).
SCRIPT_ARGS="$*"

# ── --attach / --status shortcuts ───────────────────────────────────
if [[ "${1:-}" == "--attach" ]]; then
    exec docker exec -it "${CONTAINER_NAME}" tmux attach -t "${TMUX_SESSION}"
fi
if [[ "${1:-}" == "--status" ]]; then
    docker exec "${CONTAINER_NAME}" tmux list-sessions 2>/dev/null || echo "No tmux sessions."
    echo ""
    LATEST="$(ls -t "${OUTPUT_DIR}"/batch_scan_*.log 2>/dev/null | head -1 || true)"
    if [[ -n "${LATEST}" ]]; then
        echo "=== tail of ${LATEST} ==="
        tail -n 40 "${LATEST}"
    fi
    exit 0
fi

mkdir -p "${OUTPUT_DIR}"
LOG_FILE="${OUTPUT_DIR}/batch_scan_$(date +%Y%m%d_%H%M%S).log"

# ── Ensure the container is running with the right limits ───────────
ensure_container() {
    if docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
        local mem cpus mem_gib want_gib
        mem="$(docker inspect "${CONTAINER_NAME}" --format '{{.HostConfig.Memory}}')"
        cpus="$(docker inspect "${CONTAINER_NAME}" --format '{{.HostConfig.NanoCpus}}')"
        mem_gib=$((mem / 1024 / 1024 / 1024))
        want_gib="${MEMORY%[gG]}"
        echo "Container '${CONTAINER_NAME}' is already running."
        echo "  memory limit: ${mem_gib} GiB"
        echo "  cpu limit   : $((cpus / 1000000000)) cores"

        # A container's memory limit cannot be raised in place, and Docker
        # will happily reuse an under-provisioned one — which is exactly how
        # the April runs died at 100 GiB. Refuse rather than repeat that.
        if [[ "${mem}" != "0" && "${mem_gib}" -lt "${want_gib}" ]]; then
            echo ""
            echo "ERROR: running container has only ${mem_gib} GiB but ${want_gib} GiB was requested."
            echo "       Large stands will be OOM-killed (exit 137). Recreate it:"
            echo ""
            echo "         docker rm -f ${CONTAINER_NAME}"
            echo "         $0 ${SCRIPT_ARGS}"
            echo ""
            echo "       (or re-run with MEMORY=${mem_gib}g to accept the current limit)"
            exit 1
        fi
        return
    fi

    [[ -n "${MESH_DIR}" && -d "${MESH_DIR}" ]] || {
        echo "set MESH_DIR to the folder that holds the stand meshes (got '${MESH_DIR}')" >&2; exit 2; }
    echo "=== Starting container '${CONTAINER_NAME}' (CPUs=${CPUS}, Memory=${MEMORY}) ==="
    docker build -t "${IMAGE_NAME}" "${HELIOS_DIR}"
    docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true

    # --memory-swap == --memory disables swap, so a runaway scan fails fast
    # instead of thrashing the host's 8 GB of swap.
    docker run -d \
        --name "${CONTAINER_NAME}" \
        --cpus="${CPUS}" \
        --memory="${MEMORY}" \
        --memory-swap="${MEMORY}" \
        -v "${HELIOS_DIR}:${HELIOS_DIR}" \
        -v "${MESH_DIR}:${MESH_DIR}:ro" \
        -w "${HELIOS_DIR}" \
        "${IMAGE_NAME}" \
        sleep infinity
    echo "Container started."
}

ensure_container

# ── tmux inside the container ───────────────────────────────────────
docker exec --user root "${CONTAINER_NAME}" bash -c \
    "command -v tmux >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq tmux)"

# Refuse to stomp on a scan that is still running.
if docker exec "${CONTAINER_NAME}" tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
    echo ""
    echo "ERROR: tmux session '${TMUX_SESSION}' already exists — a batch may still be running."
    echo "  Attach:  $0 --attach"
    echo "  Kill it: docker exec ${CONTAINER_NAME} tmux kill-session -t ${TMUX_SESSION}"
    exit 1
fi

# ── Build the command ───────────────────────────────────────────────
# Run as the host user (NOT root) so every output file stays owned by
# $(id -u):$(id -g) and can be moved/deleted from the host afterwards.
# HOME is set because the host UID has no entry in the container's passwd.
PYTHON_CMD=$(printf '%q ' python "${HELIOS_DIR}/scripts/batch_scan.py" \
    --threads "${THREADS}" --output-dir "${OUTPUT_DIR}" "$@")
FULL_CMD="cd ${HELIOS_DIR} && ${PYTHON_CMD} 2>&1 | tee $(printf '%q' "${LOG_FILE}")"

docker exec -d \
    --user "${HOST_UID}:${HOST_GID}" \
    -e HOME=/tmp \
    -e PYTHONUNBUFFERED=1 \
    -e MPLBACKEND=Agg \
    -e MPLCONFIGDIR=/tmp/mplconfig \
    "${CONTAINER_NAME}" \
    tmux new-session -d -s "${TMUX_SESSION}" \
    "bash -lc $(printf '%q' "${FULL_CMD}"); echo; echo '=== batch finished — press any key to close ==='; read -n 1"

echo ""
echo "════════════════════════════════════════════════════════════════"
echo "  Batch scan launched in tmux session '${TMUX_SESSION}'"
echo "  inside Docker container '${CONTAINER_NAME}', as UID ${HOST_UID}:${HOST_GID}."
echo ""
echo "  Output dir : ${OUTPUT_DIR}"
echo "  Log file   : ${LOG_FILE}"
echo "  State file : ${OUTPUT_DIR}/batch_state.json"
echo ""
echo "  Watch live progress:"
echo "    $0 --attach            (detach again with Ctrl-b then d)"
echo "    tail -f ${LOG_FILE}"
echo ""
echo "  Quick status without attaching:"
echo "    $0 --status"
echo ""
echo "  Stop the batch:"
echo "    docker exec ${CONTAINER_NAME} tmux kill-session -t ${TMUX_SESSION}"
echo "════════════════════════════════════════════════════════════════"
