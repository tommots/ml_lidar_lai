#!/usr/bin/env bash
# Reference end-to-end driver. Run from the repo root.
#
# Data layout (docs/DATA.md): a dataset version is one base, data/<version>/ (filtered_pc,
# voxels_1m, samples, samples_rotated, samples_thinned, samples_zshift*), shared by its
# subsets, data/<version>/subsets/<subset>/ (splits.json, samples_index, zarr stores). What a
# subset holds is its spec, configs/datasets/<version>/<subset>.yaml. The training config names
# its data as `dataset: {version, subset}` (configs/train.yaml); DATA_VERSION / DATA_SUBSET
# override it here.
#
# Resume model
# ------------
# Every stage from data check to zarr packing is resume-aware and no-clobber: re-running
# this script after adding stands to the version's stand list does not re-process anything
# that already has a valid output on disk, and never rewrites an existing file:
#
#   stage                 skip rule
#   --------------------  --------------------------------------------------
#   check-data            cheap; always runs (file-pairing only)
#   filter-ground         per-LAS skip when the filtered file exists
#   voxelize              per-stand skip when *.zarr exists; cached
#                         validation result is reused
#   make-samples          per-stand resume via _records.jsonl + per-NPZ skip
#   augment-{thin,rotate} per-NPZ skip
#   subset                dl-lidar-lai-subset: a draft subset (a new spec) is built
#                         (its lists from the rule and the pinned split assignment,
#                         z-shift copies for a z-shift subset, the index, and with
#                         --pack its zarr stores); a built or frozen subset is verified
#   train / baselines /   a new run only: an existing runs/<experiment.name>/ is
#   evaluate              refused unless OVERWRITE=1 (then --overwrite to the CLIs)
#
# The z-shift copies belong to a z-shift subset (configs/datasets/<version>/<subset>.yaml
# with `extends` + `zshift`), and its build computes the copies the base does not hold yet.
# FORCE_REBUILD is refused: the builders never overwrite, and a changed dataset is a new
# subset or a new version.
#
# Knobs: DATA_VERSION, DATA_SUBSET (default: configs/train.yaml dataset.version/.subset),
# PACK=1 (the subset build packs its zarr stores), OVERWRITE=0, NPROC, CUDA_DEVICES,
# RUN_ECOSENSE, CFG_ECO, PY.
set -euo pipefail

CFG_DATA=configs/data.yaml
CFG_PRE=configs/preprocess.yaml
CFG_SMP=configs/samples.yaml
CFG_AUG=configs/augment.yaml
CFG_TRN=configs/train.yaml
CFG_BASE=configs/baselines.yaml

# Multi-GPU? Set NPROC>1 to launch training under torchrun + DDP.
# CUDA_DEVICES picks which physical GPUs are exposed (must list NPROC ids,
# e.g. "0,1"). Ignored when NPROC=1.
NPROC="${NPROC:-1}"
CUDA_DEVICES="${CUDA_DEVICES:-0,1}"
PACK="${PACK:-1}"
OVERWRITE="${OVERWRITE:-0}"
if [[ -n "${FORCE_REBUILD:-}" && "${FORCE_REBUILD}" != 0 ]]; then
  echo "[run_pipeline] FORCE_REBUILD is not supported: the builders" \
       "never overwrite; a changed dataset is a new subset (configs/datasets/<version>/<subset>.yaml)" \
       "or a new version" >&2
  exit 2
fi
DEFAULT_PY="${CONDA_EXE:+${CONDA_EXE%/bin/conda}/envs/ml_lidar_lai/bin/python}"  # the conda env ml_lidar_lai
[[ -x "$DEFAULT_PY" ]] || DEFAULT_PY="${CONDA_EXE:+${CONDA_EXE%/bin/conda}/envs/dl_lidar_lai/bin/python}"  # or one named dl_lidar_lai
if [[ -z "${PY:-}" ]]; then
  if [[ -n "$DEFAULT_PY" && -x "$DEFAULT_PY" ]]; then PY="$DEFAULT_PY"; else PY="$(command -v python)"; fi
fi

# The dataset and the run of the training config (read only): "<version> <subset> <run dir>"
CFG_INFO="$("$PY" - "$CFG_TRN" <<'PYEOF'
import os, sys
from dl_lidar_lai.utils.config import load_config
cfg = load_config(sys.argv[1])
ds = cfg.get("dataset") or {}
exp = cfg.get("experiment") or {}
print(ds.get("version") or "-", ds.get("subset") or "-",
      os.path.join(str(exp.get("output_dir", "runs")), str(exp["name"])))
PYEOF
)" || { echo "[run_pipeline] cannot read $CFG_TRN (dataset, experiment.name)" >&2; exit 2; }
read -r CFG_VERSION CFG_SUBSET RUN_DIR <<<"$CFG_INFO"
DATA_VERSION="${DATA_VERSION:-$CFG_VERSION}"
DATA_SUBSET="${DATA_SUBSET:-$CFG_SUBSET}"
if [[ "$DATA_VERSION" == - || "$DATA_SUBSET" == - ]]; then
  echo "[run_pipeline] $CFG_TRN names no dataset: {version, subset} (set it, or DATA_VERSION and DATA_SUBSET)" >&2
  exit 2
fi
if [[ "$DATA_VERSION/$DATA_SUBSET" != "$CFG_VERSION/$CFG_SUBSET" ]]; then
  echo "[run_pipeline] note: the subset stage uses $DATA_VERSION/$DATA_SUBSET, $CFG_TRN trains on $CFG_VERSION/$CFG_SUBSET"
fi
OVERWRITE_ARGS=()
if [[ -e "$RUN_DIR" ]]; then
  if [[ "$OVERWRITE" != 1 ]]; then
    echo "[run_pipeline] refusing: $RUN_DIR exists (an earlier run of experiment.name); no run is" \
         "written into by default. Rename the experiment, or OVERWRITE=1 to replace it." >&2
    exit 1
  fi
  echo "[run_pipeline] OVERWRITE=1 -> train, baselines and evaluate get --overwrite ($RUN_DIR exists)"
  OVERWRITE_ARGS+=(--overwrite)
fi

echo "[0/8] check raw data"
dl-lidar-lai-check-data       --config "$CFG_DATA"

echo "[1/8] strip near-ground (z_min must be a positive integer)"
dl-lidar-lai-filter-ground    --config "$CFG_PRE"

echo "[2/8] 1 m base voxelization (run once)"
dl-lidar-lai-voxelize         --config "$CFG_PRE"

echo "[3/8] sample extraction (zeros lower z-bins of GT profile to match z_min)"
dl-lidar-lai-make-samples     --config "$CFG_SMP"

echo "[4/8] (optional) thinning augmentation"
dl-lidar-lai-augment-thin     --config "$CFG_AUG" || true
echo "[5/8] (optional) rotation augmentation"
dl-lidar-lai-augment-rotate   --config "$CFG_AUG" || true

LIFECYCLE="$("$PY" -c 'import sys; from dl_lidar_lai.data import specs as S; print(S.load_subset(sys.argv[1], sys.argv[2], resolve=False)["lifecycle"])' \
             "$DATA_VERSION" "$DATA_SUBSET")"
if [[ "$LIFECYCLE" == draft ]]; then
  echo "[6/8] subset $DATA_VERSION/$DATA_SUBSET: build (lists, index$( [[ "$PACK" == 1 ]] && echo ', zarr stores'))"
  SUBSET_ARGS=(build --version "$DATA_VERSION" --subset "$DATA_SUBSET")
  [[ "$PACK" == 1 ]] && SUBSET_ARGS+=(--pack)
else
  echo "[6/8] subset $DATA_VERSION/$DATA_SUBSET: verify ($LIFECYCLE)"
  SUBSET_ARGS=(verify --version "$DATA_VERSION" --subset "$DATA_SUBSET")
fi
"$PY" -m dl_lidar_lai.cli.subset "${SUBSET_ARGS[@]}"

echo "[7/8] train (NPROC=$NPROC)"
if [[ "$NPROC" -gt 1 ]]; then
  CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" \
    torchrun --standalone --nproc_per_node="$NPROC" \
             -m dl_lidar_lai.cli.train --config "$CFG_TRN" ${OVERWRITE_ARGS[@]+"${OVERWRITE_ARGS[@]}"}
else
  dl-lidar-lai-train          --config "$CFG_TRN" ${OVERWRITE_ARGS[@]+"${OVERWRITE_ARGS[@]}"}
fi

echo "[7b]  (optional) score the non-deep baselines for comparison"
dl-lidar-lai-baselines        --config "$CFG_BASE" ${OVERWRITE_ARGS[@]+"${OVERWRITE_ARGS[@]}"} || true

echo "[8/8] evaluate"
dl-lidar-lai-evaluate         --config "$CFG_TRN" \
                              --checkpoint "$RUN_DIR/best.pt" ${OVERWRITE_ARGS[@]+"${OVERWRITE_ARGS[@]}"}

# ---------------------------------------------------------------------------
# Optional: real-world transferability check against the Ecosense litter-trap
# site. Steps 10/11 only need to run once per geometry/cut config (resume-
# aware); step 12 is per-checkpoint. Set RUN_ECOSENSE=1 to enable.
# ---------------------------------------------------------------------------
RUN_ECOSENSE="${RUN_ECOSENSE:-0}"
CFG_ECO="${CFG_ECO:-configs/ecosense.yaml}"
if [[ "$RUN_ECOSENSE" == "1" ]]; then
  echo "[10/12] ecosense — build samples from LAS cubes"
  dl-lidar-lai-ecosense-make-samples --config "$CFG_ECO"

  echo "[11/12] ecosense — cut ground from samples"
  dl-lidar-lai-ecosense-cut-ground   --config "$CFG_ECO"

  echo "[11b]  ecosense — plot cubes (verify ground cut)"
  dl-lidar-lai-ecosense-plot-cubes   --config "$CFG_ECO" || true

  echo "[12/12] ecosense — evaluate model on real-world data"
  dl-lidar-lai-ecosense-evaluate     --config "$CFG_ECO" \
                                     --checkpoint "$RUN_DIR/best.pt"
fi

echo "DONE."
