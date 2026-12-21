#!/usr/bin/env bash
# Start the LAI canopy viewer server: python -m lai_viewer serve [options].
# Options are passed through, e.g.  ./serve.sh --port 8767 --open
# Default: http://127.0.0.1:8766/ (loopback only; the server has no authentication). It shows
# the prepared data sets; python -m lai_viewer prepare builds them.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
DEFAULT_PY="${CONDA_EXE:+${CONDA_EXE%/bin/conda}/envs/ml_lidar_lai/bin/python}"  # the conda env ml_lidar_lai
[[ -x "$DEFAULT_PY" ]] || DEFAULT_PY="${CONDA_EXE:+${CONDA_EXE%/bin/conda}/envs/dl_lidar_lai/bin/python}"  # or one named dl_lidar_lai
if [[ -z "${PY:-}" ]]; then
  if [[ -n "$DEFAULT_PY" && -x "$DEFAULT_PY" ]]; then PY="$DEFAULT_PY"; else PY="$(command -v python)"; fi
fi
exec "$PY" -m lai_viewer serve "$@"
