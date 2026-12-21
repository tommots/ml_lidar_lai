#!/usr/bin/env bash
# =============================================================================
# exp21: exp18's PointNet++ / Random Forest / Feature-MLP retrained on the v2 z-shift
# dataset (the pulse10 re-scans with the Zenmuse L2 dead zone, labels up to 46 m) with
# the LAI cap, then evaluated, scored and diagnosed next to exp16 (the source) and exp18
# (the same models on the original scans). exp23: the same without the LiDAR return
# channels (parallel to exp20). exp22: exp21 on all stands (there is no exp19
# counterpart on the original scans).
#
#   key     run (runs/<name>)                                       model          source
#   exp21d  v2_foliage_max75_zshift_exp21d_feature_mlp              Feature-MLP    exp16d
#   exp21   v2_foliage_max75_zshift_exp21                           PointNet++     exp16
#   exp21b  v2_foliage_max75_zshift_exp21b_baselines                Random Forest  exp16b
#   exp21a  v2_foliage_max75_zshift_exp21a_pointnetsimple           PointNet       exp16a
#   exp21c  v2_foliage_max75_zshift_exp21c_kpconv                   KPConv         exp16c
#   exp21e  v2_foliage_max75_zshift_exp21e_pointnetpp_feature_mlp   Fusion-A       exp16e
#   exp21f  ..._exp21f_pointnetpp_feature_mlp_optimized_fusion      Fusion-B       exp16f
#   exp21g  ..._exp21g_pointnetpp_feature_mlp_optimized_fusion_2    Fusion-C       exp16g
#   exp23d  v2_foliage_max75_zshift_exp23d_feature_mlp_noreturns   Feature-MLP    exp17d
#   exp23   v2_foliage_max75_zshift_exp23_noreturns                PointNet++     exp17
#   exp23b  v2_foliage_max75_zshift_exp23b_baselines_noreturns     Random Forest  exp17b
#   exp22d  v2_allstands_zshift_exp22d_feature_mlp                  Feature-MLP    exp14d
#   exp22   v2_allstands_zshift_exp22                               PointNet++     exp14
#   exp22b  v2_allstands_zshift_exp22b_baselines                    Random Forest  exp14b
#
# Without ONLY the three main keys run (exp21d, exp21, exp21b); the appendix architectures
# (exp21a, exp21c, exp21e, exp21f, exp21g), exp23 and exp22 only when ONLY names them. exp22
# trains on the subset v2/all_stands_zshift, exp21 / exp23 on v2/foliage_max75_zshift
# (data/v2/subsets/<subset>/): one start takes the keys of one dataset (series exp21 =
# exp21 + exp23, series exp22).
#
# Comparisons (scripts/score_exp18.py --series exp21 / exp22): every model next to its
# sibling, the source of its config (exp21x: exp16x, exp23x: exp17x, exp22x: exp14x)
# and, for exp21x / exp23x, its peer: the same model on the original scans with
# the 40 m z-shift (exp18x / exp20x). exp21x - exp18x changes two things at once: the scans
# and the shift range (40 -> 46 m). The synthetic test split holds the same stands and
# footprint lattice as v1 but the new scans, so its sample set is compared, not required.
#
# Configs: scripts/make_exp18_configs.py --series v2 -> configs/generated/exp21/ (exp23:
# --returns off -> exp23/; exp22: --dataset all_stands -> exp22/), regenerated on every
# start for the families of the selected keys. Only the data location (dataset: {version,
# subset} in place of output_root), the LAI cap and the v2 dataset definition (include_stands,
# dataset_definition: the stands, scans and split assignment of the subset spec
# configs/datasets/v2/<subset>.yaml) differ from the source run, which the generator verifies.
#
# Prerequisite: the z-shift subset, built and packed (train/val zarr stores with their
#   store_info.json): data/v2/subsets/foliage_max75_zshift (exp22: all_stands_zshift), whose
#   test list is its parent's; `dl-lidar-lai-subset verify` must pass. The train and eval
#   stages stop with a clear message while it is missing or incomplete (a new subset:
#   bash scripts/build_zshift_dataset.sh, i.e. dl-lidar-lai-subset build --pack).
#
# Existing runs are never written by default: a finished training
# (run_manifest.json 'completed'), a scored forest, an evaluation (eval/metrics.json) and the
# ECOSENSE outputs of a run are skipped, also when they are older than the model (then the
# start reports them and FORCE=1 redoes them, with --overwrite to the CLIs); an unfinished
# forest bundle is refused without FORCE=1. An unfinished deep training resumes from its
# last.pt (its own run). EVAL_OUT=<dir> re-evaluates into a scratch folder.
#
# Stages (STAGES; always in this order; finished work is skipped):
#   train     deep models with DDP on $TRAIN_GPUS (torchrun), shortest first; then the
#             Random Forest on the CPU (its CLI fits and scores the synthetic test split)
#   eval      deep models on the synthetic test split; every model, its sibling and its peer
#             on the v2 probe set (score_exp18.py probe-eval --series -> runs/zshift_probe_v2/
#             <key>/, exp22: runs/zshift_probe_v2_all/); the synthetic summary
#   ecosense  the 15 deciduous traps through the pipeline, the 9 mixed/coniferous traps, the
#             per-footprint profiles at all 24 traps (the same runners as exp18)
#   score     scripts/score_exp18.py --series <series> -> runs/summary/exp21/ (exp22/)
#   diag      scripts/analyze_vertical_profiles.py --series <series> -> .../vertical/ (the
#             ECOSENSE point-height cache is seeded from exp18's once: model-independent)
#
# Usage (in tmux, so that the run outlives the terminal)
# ------------------------------------------------------
#   cd <repo>
#   bash scripts/train_exp21.sh --dry-run          # plan, time + disk estimate, config diffs
#   bash scripts/train_exp21.sh --smoke            # rehearsal outside runs/ and data/ (~15 min,
#                                                  #  needs: bash scripts/build_v2_datasets.sh --smoke)
#   tmux new -s exp21                              # detach: Ctrl-b d; back: tmux attach -t exp21
#   bash scripts/train_exp21.sh                    # exp21d, exp21, exp21b (~13 h + ECOSENSE ~3 h)
#   ONLY=exp21d bash scripts/train_exp21.sh        # quickest first look (~3 h)
#   ONLY="exp23d" bash scripts/train_exp21.sh      # exp23 (no returns): name its keys
#   ONLY="exp22d exp22 exp22b" bash scripts/train_exp21.sh     # all stands, a separate start
#   tail -f runs/_logs/exp21/train_exp21_latest.log            # follow
#   bash scripts/status_exp21.sh [--watch]                     # one-screen status
#   WAIT=1 ONLY=exp23d bash scripts/train_exp21.sh  # queue behind a running driver (lock)
# All three series in one queue, every training first, then the evaluations on one GPU:
#   bash scripts/train_v2.sh --dry-run (it calls this driver key by key / series by series)
# Re-run the same command after an interruption: it resumes (finished work is skipped, an
# unfinished deep training resumes from its last.pt). One driver at a time
# (runs/_logs/exp21/.train_exp21.lock); check `nvidia-smi` before starting next to another GPU job.
#
# Stop: Ctrl-C once in the pane; nohup: kill <driver pid>. The running step's process group
# gets SIGTERM (SIGKILL after 60 s); re-run the same command to resume.
#
# Editing this script while a driver runs or waits: bash reads a script from its file as it
# goes, so a running driver reads each later stage when it gets there, and a WAIT=1 driver
# reads all its stages only after the wait. Replace the file only atomically then: write the
# new version to a temp file in scripts/, then mv it over this one (the driver keeps the
# version it opened). Never save it in place (shell '>', Python open(..., 'w'), an editor
# that overwrites the file): the driver would read on at its old byte offset in the new text.
#
# Knobs (environment variables; --dry-run / --smoke set the matching two)
#   ONLY="exp21d exp21"  run only these keys (or full run names); default: exp21d exp21 exp21b;
#                       every other key (exp21a, exp21c, exp21e-g, exp22*, exp23*) only when named
#   SKIP="exp21b"        skip these
#   STAGES="train eval ecosense score diag"   any subset, run in this order
#   TRAIN_GPUS=1,2       physical GPUs of the DDP training (default 1,2); another GPU count than
#                        the source run changes the global batch and the steps per epoch, so
#                        outside --smoke it is refused unless ALLOW_WORLD_MISMATCH=1
#   EVAL_GPU=2           physical GPU of eval / probe / ECOSENSE (default 2)
#   WAIT=1               if another driver holds the lock, wait for it instead of stopping
#                        (blocking flock; Ctrl-C / kill <pid> cancels the wait)
#   WAIT_NOTE_MIN=30     minutes between the "still waiting" notes
#   FORCE=1              redo the selected stages for the selected models; the earlier
#                        last.pt / best.pt / run_manifest.json / history.json (Random Forest:
#                        eval/metrics.json) are kept as <file>.before_force_<time>
#   STOP_ON_ERROR=1      abort at the first failed step (default: continue, report)
#   QUIET=1              step output only in its own log, not in the pane / main log
#   ECO_RF_THREADS=1     forest n_jobs for the ECOSENSE predictions (default 1)
#   PROFILE_RF_LANES=3   parallel Random-Forest lanes of the profile stage
#   DIAG_WORKERS=24      processes reading the ECOSENSE samples for the diag cache
#   ECOSENSE_CONFIG=configs/ecosense.yaml
#   PY=<python>          default: the dl_lidar_lai conda env interpreter
#   DATA_SUBSET=foliage_max75_zshift   the z-shift subset of v2 the series trains on (exp22:
#               all_stands_zshift). Another subset trains new runs named
#               v2_<subset>_<key>... (make_exp18_configs.py --subset); only the stages train and
#               eval (synthetic test) are then available, the others go through the registry
#               of the existing runs (scripts/make_table_trap_groups.py). The data root is
#               $DL_LIDAR_LAI_DATA_ROOT (written to the configs as dataset.root) or REPO/data.
#               ZSHIFT_ROOT is refused.
#   EVAL_OUT=<abs dir>  re-evaluation into a scratch folder, never into runs/: STAGES=eval only;
#               deep models with `evaluate --out-dir EVAL_OUT/<name>/eval`, forests with
#               `baselines --score-only --out-dir EVAL_OUT/<name>/random_forest`; no probe,
#               no summary
#   smoke only: SMOKE_ROOT (default ${TMPDIR:-/tmp}/dl_lidar_lai_exp21_smoke), SMOKE_DATA_ROOT
#               (the data root of the smoke subset, default ${TMPDIR:-/tmp}/dl_lidar_lai_v2_smoke/
#               data, exported as DL_LIDAR_LAI_DATA_ROOT; it must hold
#               v2/subsets/<DATA_SUBSET>, e.g. built by bash scripts/build_v2_datasets.sh --smoke),
#               SMOKE_EPOCHS=1, SMOKE_RF_TREES=10
#
# Time (the exp18 measurements, runs/_logs/exp18/_summary.log: the v2 z-shift dataset has
# the same file counts as exp18's, 54,387 train + 11,448 val; exp22 x1.28 for 69,408 +
# 14,778): train exp21d ~2.9 h (exp18d 10,429 s), exp21 ~8.2 h (exp18 29,393 s), exp21b
# ~25 min (exp18b 1,344 s), all on 2 GPUs / 40 CPU threads; exp23 as exp20; ECOSENSE
# exp21d ~5 min, exp21 + exp21b ~2.6 h (exp18 + exp18b: 61 + 36 + 61 min); eval, probe,
# score, diag minutes (the first diag of a series copies exp18's cache).
# Disk: ~1.4 GB per series (models + predictions), next to the ~0.8 TB of the v2 datasets.
#
# Outputs
# -------
#   runs/<name>/                       best.pt / model.joblib, eval/, ecosense_validation_*/
#   runs/zshift_probe_v2/<key>/        probe predictions on the v2 probe set (exp21*, exp23* and
#                                      their siblings and peers; exp22: runs/zshift_probe_v2_all/)
#   runs/ecosense_mixed_conifer_traps/<key>/, runs/ecosense_profiles/<key>/
#   runs/summary/exp21/                score_exp18.py --series exp21 tables; vertical/ (exp22/)
#   runs/_logs/exp21/                  train_exp21_<time>.log (+ _latest), <name>.<step>.log,
#                                      _summary.log, cli/ (the CLIs' own run.log files)
# Nothing under data/ is written (the CLIs' logs go to runs/_logs/exp21/cli/).
# =============================================================================
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_REAL="$(realpath -m "$REPO")"
cd "$REPO"

DRY_RUN="${DRY_RUN:-0}"
SMOKE="${SMOKE:-0}"
for a in "$@"; do
  case "$a" in
    --dry-run) DRY_RUN=1 ;;
    --smoke)   SMOKE=1 ;;
    -h|--help) sed -n '2,/^# =====/p' "${BASH_SOURCE[0]}" | sed -e 's/^# \{0,1\}//' -e '/^=====/d'; exit 0 ;;
    *) echo "unknown argument: $a (expected --dry-run, --smoke or --help)" >&2; exit 2 ;;
  esac
done

DEFAULT_PY="${CONDA_EXE:+${CONDA_EXE%/bin/conda}/envs/ml_lidar_lai/bin/python}"  # the conda env ml_lidar_lai

[[ -x "$DEFAULT_PY" ]] || DEFAULT_PY="${CONDA_EXE:+${CONDA_EXE%/bin/conda}/envs/dl_lidar_lai/bin/python}"  # or one named dl_lidar_lai
if [[ -z "${PY:-}" ]]; then
  if [[ -n "$DEFAULT_PY" && -x "$DEFAULT_PY" ]]; then PY="$DEFAULT_PY"; else PY="$(command -v python || true)"; fi
fi
TRAIN_GPUS="${TRAIN_GPUS:-1,2}"
EVAL_GPU="${EVAL_GPU:-2}"
NPROC="$(awk -F, '{print NF}' <<<"$TRAIN_GPUS")"
ALLOW_WORLD_MISMATCH="${ALLOW_WORLD_MISMATCH:-0}"
STAGES="${STAGES:-train eval ecosense score diag}"
ONLY="${ONLY:-}"
SKIP="${SKIP:-}"
FORCE="${FORCE:-0}"
STOP_ON_ERROR="${STOP_ON_ERROR:-0}"
QUIET="${QUIET:-0}"
ECO_RF_THREADS="${ECO_RF_THREADS:-1}"
PROFILE_RF_LANES="${PROFILE_RF_LANES:-3}"
DIAG_WORKERS="${DIAG_WORKERS:-24}"
WAIT="${WAIT:-0}"
WAIT_NOTE_MIN="${WAIT_NOTE_MIN:-30}"
STOP_GRACE_S=60          # SIGTERM -> SIGKILL of a stopped step's process group (the
                         # profile runner itself waits 30 s for its own children)
export TQDM_MININTERVAL="${TQDM_MININTERVAL:-30}"     # a progress line every ~30 s in logs

for st in $STAGES; do
  case "$st" in train|eval|ecosense|score|diag) ;;
    *) echo "unknown stage '$st' (train eval ecosense score diag)" >&2; exit 2 ;; esac
done
[[ "$NPROC" =~ ^[1-9][0-9]*$ ]] || { echo "TRAIN_GPUS='$TRAIN_GPUS': expected e.g. 1,2" >&2; exit 2; }
[[ "$WAIT_NOTE_MIN" =~ ^[1-9][0-9]*$ ]] || { echo "WAIT_NOTE_MIN='$WAIT_NOTE_MIN': expected minutes, e.g. 30" >&2; exit 2; }

# Series: exp21 + exp23 train on the subset v2/foliage_max75_zshift, exp22 on
# v2/all_stands_zshift. One start takes the keys of one series (ONLY decides).
SERIES=exp21
for x in $ONLY; do [[ "$x" == exp22* || "$x" == *_exp22* ]] && SERIES=exp22; done
if [[ "$SERIES" == exp22 ]]; then
  for x in $ONLY; do
    if [[ "$x" == exp21* || "$x" == exp23* || "$x" == *_exp21* || "$x" == *_exp23* ]]; then
      echo "ONLY='$ONLY': exp22 (all stands) trains on another dataset than exp21 / exp23;" \
           "start the two series separately" >&2
      exit 2
    fi
  done
fi
# The dataset: a z-shift subset of v2, addressed by
# (version, subset) and resolved by dl_lidar_lai.data.layout (ds_paths below), never by a
# folder name. The existing runs of a series train on its default subset.
DATA_VERSION=v2                          # series v2 of scripts/make_exp18_configs.py
if [[ "$SERIES" == exp22 ]]; then DEF_SUBSET=all_stands_zshift; else DEF_SUBSET=foliage_max75_zshift; fi
for v in ZSHIFT_ROOT SMOKE_DATA SMOKE_V2_CFG; do
  if [[ -n "${!v:-}" ]]; then
    echo "$v is not supported: the dataset is DATA_SUBSET (a z-shift" \
         "subset of $DATA_VERSION, default $DEF_SUBSET); a smoke data root is SMOKE_DATA_ROOT" >&2
    exit 2
  fi
done
DATA_SUBSET="${DATA_SUBSET:-$DEF_SUBSET}"
NEW_SUBSET=0; [[ "$DATA_SUBSET" == "$DEF_SUBSET" ]] || NEW_SUBSET=1
if (( NEW_SUBSET )); then
  for st in $STAGES; do
    case "$st" in train|eval) ;;
      *) echo "DATA_SUBSET=$DATA_SUBSET (not the series' $DEF_SUBSET): its runs are new and not in the" \
              "method registry, so only the stages train and eval are available (STAGES='$STAGES')" >&2
         exit 2 ;;
    esac
  done
fi
EVAL_OUT="${EVAL_OUT:-}"
if [[ -n "$EVAL_OUT" ]]; then
  [[ "$EVAL_OUT" == /* ]] || { echo "EVAL_OUT must be an absolute path: $EVAL_OUT" >&2; exit 2; }
  EVAL_OUT="$(realpath -m "$EVAL_OUT")"
  case "$EVAL_OUT/" in "$REPO"/runs/*|"$REPO"/data/*|"$REPO_REAL"/runs/*|"$REPO_REAL"/data/*)
    echo "EVAL_OUT must be outside runs/ and data/: $EVAL_OUT" >&2; exit 2 ;; esac
  [[ "$STAGES" == eval ]] || { echo "EVAL_OUT re-evaluates only: set STAGES=eval (STAGES='$STAGES')" >&2; exit 2; }
fi

if (( SMOKE )); then
  SMOKE_ROOT="${SMOKE_ROOT:-${TMPDIR:-/tmp}/dl_lidar_lai_exp21_smoke}"
  SMOKE_ROOT="$(realpath -m "$SMOKE_ROOT")"
  SMOKE_DATA_ROOT="$(realpath -m "${SMOKE_DATA_ROOT:-${TMPDIR:-/tmp}/dl_lidar_lai_v2_smoke/data}")"
  case "$SMOKE_ROOT/" in "$REPO"/runs/*|"$REPO"/data/*)
    echo "SMOKE_ROOT must be outside runs/ and data/: $SMOKE_ROOT" >&2; exit 2 ;; esac
  case "$SMOKE_DATA_ROOT/" in "$REPO"/data/*|"$REPO"/runs/*|"$REPO_REAL"/data/*|"$REPO_REAL"/runs/*)
    echo "SMOKE_DATA_ROOT must be a scratch data root outside data/ and runs/: $SMOKE_DATA_ROOT" >&2; exit 2 ;; esac
  export DL_LIDAR_LAI_DATA_ROOT="$SMOKE_DATA_ROOT"    # every child (generator, CLIs) resolves there
  CFG_DIR="$SMOKE_ROOT/configs"
  RUNS_DIR="$SMOKE_ROOT/runs"
  LOG_DIR="$SMOKE_ROOT/logs"
  MIXED_ROOT="$SMOKE_ROOT/ecosense_mixed_conifer_traps"
  MIXED_PRED="$MIXED_ROOT/_smoke"            # the runner's --smoke output
  PROFILE_ROOT="$SMOKE_ROOT/ecosense_profiles"
  PROFILE_PRED="$PROFILE_ROOT/_smoke"
  PROBE_ROOT="$SMOKE_ROOT/zshift_probe"
  SUMMARY_OUT="$SMOKE_ROOT/summary/$SERIES"
  ECO_CFG="$CFG_DIR/ecosense_smoke.yaml"
  # The pipeline's scatter plots need >= 1 pair with an in-situ reference (2024-09-20 ..
  # 2024-12-16), the mixed/coniferous smoke uses one flight (its SMOKE_DATE, 2025-07-02):
  # the deciduous smoke trap covers the flights from SMOKE_ECO_START to that date.
  SMOKE_ECO_START="${SMOKE_ECO_START:-2024-10-15}"
  # make_table_trap_groups.py: the tier-5 registry entries point at the smoke runs
  export LAI_TIER5_RUNS_ROOT="$RUNS_DIR" LAI_TIER5_PREFIX="smoke_" LAI_TIER5_CFG_DIR="$CFG_DIR"
else
  CFG_DIR="configs/generated/$SERIES"
  RUNS_DIR="runs"
  LOG_DIR="runs/_logs/exp21"
  MIXED_ROOT="runs/ecosense_mixed_conifer_traps"
  MIXED_PRED="$MIXED_ROOT"
  PROFILE_ROOT="runs/ecosense_profiles"
  PROFILE_PRED="$PROFILE_ROOT"
  if [[ "$SERIES" == exp22 ]]; then PROBE_ROOT="runs/zshift_probe_v2_all"; else PROBE_ROOT="runs/zshift_probe_v2"; fi
  SUMMARY_OUT="runs/summary/$SERIES"
  ECO_CFG="${ECOSENSE_CONFIG:-configs/ecosense.yaml}"
  unset LAI_TIER5_RUNS_ROOT LAI_TIER5_PREFIX LAI_TIER5_CFG_DIR   # never relocate real runs
fi
# EVAL_OUT: the driver's logs and its regenerated configs go there too (configs/ and runs/ untouched)
[[ -n "$EVAL_OUT" ]] && LOG_DIR="$EVAL_OUT/_logs"
PARTIAL=(); (( SMOKE )) && PARTIAL=(--allow-partial)   # smoke: subsets of traps / test files

# ---- helpers -------------------------------------------------------------------
ts()  { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
# say: a timestamped line; if the terminal logger is gone (see on_pipe) the line goes
# straight into the main log instead of being lost
say() {
  local line; line="[$(ts)] $*"
  printf '%s\n' "$line" 2>/dev/null || { [[ -n "${MAIN_LOG:-}" ]] && printf '%s\n' "$line" >>"$MAIN_LOG"; }
}
hr()  { printf '%s\n' "-------------------------------------------------------------------------------"; }
has_stage() { [[ " $STAGES " == *" $1 "* ]]; }
in_list()   { local x="$1" l="$2" p; for p in $l; do [[ "$x" == "$p" ]] && return 0; done; return 1; }
DEFAULT_FAMILY=exp21     # the family of the default keys
DEFAULT_KEYS="exp21d exp21 exp21b"   # without ONLY only these; every other key must be named
fam_of()    { [[ "$1" =~ ^(exp[0-9]+) ]] && echo "${BASH_REMATCH[1]}"; }   # exp23d -> exp23
selected()  {   # selected <key> <name>: exact key or run-name match; no ONLY: DEFAULT_KEYS
  if [[ -n "$ONLY" ]]; then
    ! in_list "$1" "$ONLY" && ! in_list "$2" "$ONLY" && return 1
  else
    in_list "$1" "$DEFAULT_KEYS" || return 1
  fi
  [[ -n "$SKIP" ]] && { in_list "$1" "$SKIP" || in_list "$2" "$SKIP"; } && return 1
  return 0
}
# The registry keys a v2 model is compared with (scripts/score_exp18.py --series): its
# sibling, the source run of its config (exp21x <- exp16x, exp23x <- exp17x, exp22x <-
# exp14x), and its peer, the same model on the original scans (exp21x: exp18x, exp23x:
# exp20x; exp22x: none).
sibling_key() { case "$1" in exp21*) echo "exp16${1#exp21}" ;; exp23*) echo "exp17${1#exp23}" ;;
                             exp22*) echo "exp14${1#exp22}" ;; esac; }
peer_key()    { case "$1" in exp21*) echo "exp18${1#exp21}" ;; exp23*) echo "exp20${1#exp23}" ;; esac; }
# registry_ready <key>: a model of the registry outside this driver's plan (a peer) is
# trained: its model file (and a Random Forest's config) exist.
registry_ready() {
  "$PY" - "$1" 2>/dev/null <<'PYEOF'
import sys
sys.path.insert(0, "scripts")
import make_table_trap_groups as tg
m = tg.METHOD.get(sys.argv[1])
ok = m is not None and m.model_file is not None and m.model_file.is_file() \
    and (m.kind != "rf" or (tg.REPO / m.rf_config).is_file())
sys.exit(0 if ok else 1)
PYEOF
}
newer() { [[ -e "$1" && -e "$2" && "$1" -nt "$2" ]]; }      # newer A B: A is newer than B
fatal() { say "FATAL: $*"; exit 1; }
# note <msg>: a status line of the signal handler, which ignores SIGPIPE first: a
# write into a dead logger then fails instead of killing the shell, and say() puts
# the line straight into the main log.
note() { say "$@"; }

# ---- time / disk estimates (minutes; the Time section above) ----------------------
# deep training on 2 GPUs (scaled by 2 / number of GPUs), the Random Forest on the CPU
# exp21x: the measured exp18x (runs/_logs/exp18/_summary.log); exp23x: exp20d measured,
# exp20 / exp20b as estimated for them; exp22x: exp21x x1.28 (more files per epoch)
# exp21a/c/e/f/g: their exp16 source x1.35 (= exp21 / exp16 measured: 29,258 / 21,653 s);
# exp23: exp20 measured (29,239 s, the same file counts), exp23d: exp20d (10,607 s)
declare -A EST_TRAIN=([exp21d]=174 [exp21]=490 [exp21b]=25 [exp23d]=177 [exp23]=487 [exp23b]=30
                      [exp22d]=223 [exp22]=627 [exp22b]=32
                      [exp21a]=128 [exp21c]=478 [exp21e]=446 [exp21f]=483 [exp21g]=490)
declare -A EST_EVAL_LO=([exp21d]=1 [exp21]=2 [exp23d]=1 [exp23]=2 [exp22d]=1 [exp22]=3
                        [exp21a]=1 [exp21c]=2 [exp21e]=2 [exp21f]=2 [exp21g]=2)
declare -A EST_EVAL_HI=([exp21d]=1 [exp21]=7 [exp23d]=1 [exp23]=7 [exp22d]=2 [exp22]=9
                        [exp21a]=2 [exp21c]=10 [exp21e]=7 [exp21f]=7 [exp21g]=7)
declare -A EST_ECO_LO=([exp21a]=10 [exp21c]=72 [exp21e]=72 [exp21f]=72 [exp21g]=72
                       [exp21d]=5 [exp21]=72 [exp21b]=60 [exp23d]=5 [exp23]=72 [exp23b]=60
                       [exp22d]=5 [exp22]=72 [exp22b]=60)
declare -A EST_ECO_HI=([exp21a]=40 [exp21c]=132 [exp21e]=132 [exp21f]=132 [exp21g]=132
                       [exp21d]=5 [exp21]=132 [exp21b]=138 [exp23d]=5 [exp23]=132 [exp23b]=138
                       [exp22d]=5 [exp22]=132 [exp22b]=138)
declare -A EST_DISK_MB=([exp21a]=40 [exp21c]=80 [exp21e]=80 [exp21f]=80 [exp21g]=80
                        [exp21d]=60 [exp21]=60 [exp21b]=1100 [exp23d]=60 [exp23]=80 [exp23b]=1400
                        [exp22d]=60 [exp22]=60 [exp22b]=1400)
EST_LO=0; EST_HI=0; EST_UNKNOWN=""; EST_MB=0
fmt_min() {  # fmt_min <lo> <hi>: "~5 min", "~1.2-2.2 h"
  local lo="$1" hi="$2"
  if (( hi < 90 )); then
    (( lo == hi )) && echo "~${lo} min" || echo "~${lo}-${hi} min"
  else
    local a b; a="$(awk -v m="$lo" 'BEGIN{printf "%.1f", m/60}')"; b="$(awk -v m="$hi" 'BEGIN{printf "%.1f", m/60}')"
    [[ "$a" == "$b" ]] && echo "~${a} h" || echo "~${a}-${b} h"
  fi
}
estimate() {  # estimate <what> <lo min> <hi min> [note]: print it, add it to the plan's sum
  if (( SMOKE )); then return 0; fi
  if [[ -z "$2" || -z "$3" ]]; then EST_UNKNOWN+=" $1"; say "  estimate: unknown ($1)"; return 0; fi
  EST_LO=$(( EST_LO + $2 )); EST_HI=$(( EST_HI + $3 ))
  say "  estimate: $(fmt_min "$2" "$3")${4:+  ($4)}"
}

# ---- signals ---------------------------------------------------------------------------
# A step runs in its own session / process group and writes its log file itself; the
# pane gets a `tail --pid` view of it. So a helper process that outlives a killed step
# (a multiprocessing forkserver or resource tracker of an OOM-killed trainer keeps the
# step's stdout open) can never hold up the queue, and it is removed with the group
# afterwards. A step does not see the terminal's Ctrl-C (other session; bash also
# starts it with SIGINT ignored), so INT / TERM / HUP of the driver stop the running
# step's group here: SIGTERM first, before anything is printed, SIGKILL after
# $STOP_GRACE_S s, then the driver exits. The main-log tee ignores these signals
# (below): Ctrl-C reaches the whole foreground process group, and a tee that died with
# it would turn the driver's next line of output into a fatal SIGPIPE before the step is
# stopped (an orphaned step that keeps the GPU and the lock).
STEP_PGID=""; TAIL_PID=""; STOPPING=0; FLOCK_PID=""
on_signal() {
  trap '' PIPE                               # a dead logger must not kill the driver now
  local pg="$STEP_PGID" i
  if [[ -n "$FLOCK_PID" ]]; then             # WAIT=1, still waiting: nothing has started
    kill -TERM "$FLOCK_PID" 2>/dev/null
    note "received SIG$1 while waiting for the lock: nothing was started; exiting"
    exit 130
  fi
  if (( STOPPING )); then                    # another signal while stopping: no more grace
    [[ -n "$pg" ]] && kill -KILL -- "-$pg" 2>/dev/null
    note "received SIG$1 while stopping: process group ${pg:-none} killed"
    exit 130
  fi
  STOPPING=1
  [[ -n "$pg" ]] && kill -TERM -- "-$pg" 2>/dev/null
  [[ -n "$TAIL_PID" ]] && kill -TERM "$TAIL_PID" 2>/dev/null
  { printf '\n'; } 2>/dev/null               # the step's last output line may lack its newline
  note "received SIG$1: stopping the running step${pg:+ (process group $pg: SIGTERM sent)}"
  if [[ -n "$pg" ]]; then
    for (( i = 0; i < STOP_GRACE_S; i++ )); do kill -0 -- "-$pg" 2>/dev/null || break; sleep 1; done
    if kill -0 -- "-$pg" 2>/dev/null; then
      kill -KILL -- "-$pg" 2>/dev/null
      note "process group $pg still alive after ${STOP_GRACE_S} s: SIGKILL sent"
    fi
  fi
  [[ -n "${SUMMARY_LOG:-}" ]] && printf '[%s] STOP received SIG%s\n' "$(ts)" "$1" >>"$SUMMARY_LOG" 2>/dev/null
  note "stopped; re-run the same command to resume"
  exit 130
}
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP
# The terminal logger died anyway (e.g. kill -9): keep the driver alive (its death
# would orphan the running step) and log straight into the main log from here on.
PIPE_LOST=0
on_pipe() {
  (( PIPE_LOST )) && return 0
  PIPE_LOST=1
  [[ -n "${MAIN_LOG:-}" ]] || return 0
  exec >>"$MAIN_LOG" 2>&1
  say "note: the terminal logger (tee, pid ${TEE_PID:-?}) is gone; logging straight into $MAIN_LOG"
}

run_cmd() {  # run_cmd <logfile> <cmd...>
  local log="$1"; shift
  say "  \$ $*"
  say "    log: $log"
  (( DRY_RUN )) && return 0
  mkdir -p "$(dirname "$log")"
  printf '\n===== %s  %s\n' "$(ts)" "$*" >>"$log"
  local rc start
  start=$(( $(stat -c %s "$log") + 1 ))
  setsid "$@" >>"$log" 2>&1 </dev/null &
  STEP_PGID=$!
  if (( ! QUIET )); then tail -c "+$start" -f --pid="$STEP_PGID" "$log" & TAIL_PID=$!; fi
  wait "$STEP_PGID"; rc=$?
  [[ -n "$TAIL_PID" ]] && wait "$TAIL_PID" 2>/dev/null
  TAIL_PID=""
  kill -TERM -- "-$STEP_PGID" 2>/dev/null       # leftovers of the step, if any
  STEP_PGID=""
  if (( rc != 0 )); then
    if (( QUIET )); then
      say "  !! FAILED (exit $rc); last 40 log lines:"; tail -n 40 "$log" | sed 's/^/     | /'
    else
      say "  !! FAILED (exit $rc); see $log"
    fi
  fi
  return $rc
}

declare -a DONE_OK=() DONE_FAIL=() DONE_SKIP=()
record() {  # record <what> <stage> <rc> <elapsed s>
  local n="$1" st="$2" rc="$3" el="$4"
  if (( DRY_RUN )); then
    say "### $st:$n planned"; DONE_OK+=("$st:$n (planned)"); return 0
  fi
  if (( rc == 0 )); then
    say "### $st:$n OK (${el}s)"; DONE_OK+=("$st:$n")
    (( DRY_RUN )) || printf '[%s] OK   %-9s %-48s %7ss\n' "$(ts)" "$st" "$n" "$el" >>"$SUMMARY_LOG"
  else
    say "### $st:$n FAILED (exit $rc, ${el}s)"; DONE_FAIL+=("$st:$n (exit $rc)")
    (( DRY_RUN )) || printf '[%s] FAIL %-9s %-48s %7ss exit=%s\n' "$(ts)" "$st" "$n" "$el" "$rc" >>"$SUMMARY_LOG"
    if [[ "$STOP_ON_ERROR" == "1" ]]; then say "STOP_ON_ERROR=1: aborting"; report; exit 1; fi
  fi
}
skip() { say "  skip: $2"; DONE_SKIP+=("$1 ($2)"); }
# refused <what> <why>: an existing output of a run that a default start never replaces;
# FORCE=1 redoes it. A failure of a real start.
refused() {
  local what="$1"; shift
  say "  !! refused: $*"
  if (( DRY_RUN )); then DONE_SKIP+=("$what (a real start REFUSES: $*)"); return 0; fi
  DONE_FAIL+=("$what (refused: $*)")
  printf '[%s] FAIL %-9s %-48s %7ss refused\n' "$(ts)" "${what%%:*}" "${what#*:}" 0 >>"$SUMMARY_LOG"
  if [[ "$STOP_ON_ERROR" == "1" ]]; then say "STOP_ON_ERROR=1: aborting"; report; exit 1; fi
}
OVERWRITE=(); [[ "$FORCE" == 1 ]] && OVERWRITE=(--overwrite)   # the CLIs refuse to replace a run's files without it

manifest_status() {  # completed | running | failed | ... | absent
  [[ -f "$1/run_manifest.json" ]] || { echo absent; return; }
  "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status") or "unknown")' \
        "$1/run_manifest.json" 2>/dev/null || echo unreadable
}

# set_aside <dir> <file...>: keep an earlier run's files as <file>.before_force_<time>
set_aside() {
  local d="$1" f stamp; shift
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  for f in "$@"; do
    [[ -e "$d/$f" ]] || continue
    if (( DRY_RUN )); then
      say "  FORCE=1: would keep the earlier $d/$f as $f.before_force_<time>"
    else
      mv -f -- "$d/$f" "$d/$f.before_force_$stamp" \
        && say "  FORCE=1: kept the earlier $d/$f as $f.before_force_$stamp"
    fi
  done
}

# ckpt_epochs <last.pt> <config>: "<epochs stored in last.pt> <train.epochs>" ('?' = unknown)
ckpt_epochs() {
  "$PY" - "$1" "$2" 2>/dev/null <<'PYEOF' || echo "? ?"
import sys
try:
    import torch
    ep = int((torch.load(sys.argv[1], map_location="cpu", weights_only=True).get("state") or {})["epoch"])
except Exception:
    ep = "?"
try:
    import yaml
    n = int(yaml.safe_load(open(sys.argv[2]))["train"]["epochs"])
except Exception:
    n = "?"
print(ep, n)
PYEOF
}

report() {
  hr
  say "finished in $(( SECONDS - T_START ))s"
  say "ok:      ${#DONE_OK[@]}";   for x in "${DONE_OK[@]:-}";   do [[ -n "$x" ]] && say "   + $x"; done
  say "skipped: ${#DONE_SKIP[@]}"; for x in "${DONE_SKIP[@]:-}"; do [[ -n "$x" ]] && say "   . $x"; done
  say "failed:  ${#DONE_FAIL[@]}"; for x in "${DONE_FAIL[@]:-}"; do [[ -n "$x" ]] && say "   ! $x"; done
  hr
  if (( DRY_RUN && ! SMOKE )); then
    say "estimated wall time of the planned steps: $(fmt_min "$EST_LO" "$EST_HI")${EST_UNKNOWN:+ (+ unknown:$EST_UNKNOWN)}"
    say "estimate_minutes: $EST_LO $EST_HI${EST_UNKNOWN:+  unknown:$EST_UNKNOWN}"   # read by scripts/train_v2.sh
    say "estimated new disk: ~$(awk -v m="$EST_MB" 'BEGIN{ if (m >= 1000) printf "%.1f GB", m/1000; else printf "%d MB", m }') (models + predictions; the v2 datasets themselves: ~0.8 TB, scripts/build_v2_datasets.sh)"
    hr
  fi
  say "logs:       $LOG_DIR/"
  say "runs:       $RUNS_DIR/<name>/ (eval/, ecosense_validation_*/)"
  say "summary:    $SUMMARY_OUT/  (ecosense_hdhp.csv, synthetic_test.csv, probe.csv, vertical/)"
}

# ---- interpreter, registry facts --------------------------------------------------
[[ -n "$PY" ]] && "$PY" -c "import dl_lidar_lai, torch" >/dev/null 2>&1 \
  || fatal "'${PY:-python}' cannot import dl_lidar_lai and torch; set PY=... or conda activate ml_lidar_lai"
read -r ECO_SUBDIR DEC0 CON0 SMOKE_DATE < <("$PY" - <<'EOF'
import sys
sys.path.insert(0, "scripts")
import make_table_trap_groups as tg
import run_ecosense_mixed_conifer_inference as drv
from dl_lidar_lai.utils.config import load_config
g = tg.trap_groups(load_config(str(tg.ECOSENSE_CFG)))
print(tg.ECO_SUBDIR, g["deciduous"][0], g["mixed_conifer"][0], drv.SMOKE_DATE)
EOF
)
[[ -n "${SMOKE_DATE:-}" ]] || fatal "could not read the method registry (scripts/make_table_trap_groups.py)"

# The subset's files, from dl_lidar_lai.data.layout (DatasetRef; data root: DL_LIDAR_LAI_DATA_ROOT
# or REPO/data). Reads nothing; prints shell assignments.
ds_paths() {
  "$PY" - "$1" "$2" <<'PYEOF'
import shlex, sys
from dl_lidar_lai.data import layout as L
r = L.DatasetRef(sys.argv[1], sys.argv[2])
for k, v in (("DS_ROOT", r.root), ("DS_DIR", r.subset_dir), ("DS_JSON", r.subset_json),
             ("DS_SPLITS", r.splits_file), ("DS_PROBE", r.probe_file)):
    print(f"{k}={shlex.quote(str(v))}")
PYEOF
}
DS_OUT="$(ds_paths "$DATA_VERSION" "$DATA_SUBSET")" || fatal "dataset $DATA_VERSION/$DATA_SUBSET: not a valid (version, subset)"
eval "$DS_OUT"
PROBE_FILES="$DS_PROBE"

# One config family per variant (scripts/make_exp18_configs.py --series v2): exp21 (exp16
# sources), exp23 (exp17 sources, --returns off) and exp22 (exp14 sources, --dataset
# all_stands), each in its own folder; the smoke writes them into $CFG_DIR, where the
# registry's LAI_TIER5_CFG_DIR points. The plan lists all three; one start selects the
# keys of one series (exp21 + exp23, or exp22).
FAMILIES="exp21 exp23 exp22"
cfg_dir_of() {
  if (( SMOKE )); then echo "$CFG_DIR"
  elif [[ -n "$EVAL_OUT" ]]; then echo "$EVAL_OUT/configs/$1"
  else echo "configs/generated/$1"; fi
}
gen_cmd() {   # gen_cmd <family>: GEN = the config generator's command for that family
  # the selected series' subset (DATA_SUBSET); the other series' default subset (--keys only)
  local sub
  if [[ "$1" == exp22 ]]; then sub=all_stands_zshift; else sub=foliage_max75_zshift; fi
  if [[ "$1" == exp22 && "$SERIES" == exp22 ]] || [[ "$1" != exp22 && "$SERIES" != exp22 ]]; then
    sub="$DATA_SUBSET"
  fi
  GEN=(scripts/make_exp18_configs.py --series v2 --out-dir "$(cfg_dir_of "$1")" --eval-gpu "$EVAL_GPU"
       --subset "$sub" --runs-dir "$RUNS_DIR")
  # a data root other than REPO/data (smoke: always) is written into the configs (dataset.root)
  if [[ -n "${DL_LIDAR_LAI_DATA_ROOT:-}" ]]; then GEN+=(--data-root "$DL_LIDAR_LAI_DATA_ROOT"); fi
  if (( SMOKE )); then
    GEN+=(--name-prefix smoke_ --epochs "${SMOKE_EPOCHS:-1}" --rf-trees "${SMOKE_RF_TREES:-10}")
  fi
  if [[ "$1" == exp21 ]]; then           # every exp16 architecture has an exp21 counterpart
    GEN+=(--models pointnetpp pointnet rf kpconv feature_mlp fusion_a fusion_b fusion_c)
  fi
  if [[ "$1" == exp23 ]]; then GEN+=(--returns off); fi
  if [[ "$1" == exp22 ]]; then GEN+=(--dataset all_stands); fi
}
PLAN=()
for fam in $FAMILIES; do
  gen_cmd "$fam"
  mapfile -t P < <("$PY" "${GEN[@]}" --keys)
  (( ${#P[@]} )) || fatal "scripts/make_exp18_configs.py --keys returned no plan ($fam)"
  PLAN+=("${P[@]}")
done

# Deep models shortest first (Feature-MLP before PointNet++), then the Random Forests.
declare -a QUEUE=()
# key -> its source (exp16 / exp17 run dir or RF config), run name, kind, config file
declare -A SRC_OF=() NAME_OF=() KIND_OF=() CFG_OF=()
for want in exp21a exp21d exp23d exp22d exp21e exp21c exp21f exp21 exp21g exp23 exp22 \
            exp21b exp23b exp22b; do
  for line in "${PLAN[@]}"; do
    read -r k kind name src <<<"$line"
    if [[ "$k" == "$want" ]]; then
      QUEUE+=("$k|$kind|$name"); SRC_OF[$k]="$src"; NAME_OF[$k]="$name"; KIND_OF[$k]="$kind"
      CFG_OF[$k]="$(cfg_dir_of "$(fam_of "$k")")/$name.yaml"
    fi
  done
done
ALL_KEYS="$(for e in "${QUEUE[@]}"; do printf '%s ' "${e%%|*}"; done)"
declare -a SEL=()
for e in "${QUEUE[@]}"; do
  IFS='|' read -r k kind name <<<"$e"
  if selected "$k" "$name"; then SEL+=("$e")
  elif [[ -z "$ONLY" ]] && ! in_list "$k" "$DEFAULT_KEYS"; then
    DONE_SKIP+=("$k (not selected: runs only when ONLY names it)")
  else DONE_SKIP+=("$k (not selected)"); fi
done
(( ${#SEL[@]} )) || fatal "nothing selected (ONLY='$ONLY' SKIP='$SKIP'; keys: ${ALL_KEYS% })"
SEL_KEYS="$(for e in "${SEL[@]}"; do printf '%s ' "${e%%|*}"; done)"
SEL_FAMS="$(for e in "${SEL[@]}"; do fam_of "${e%%|*}"; done | awk '!seen[$0]++' | tr '\n' ' ')"
SEL_CFG_DIRS="$(for f in $SEL_FAMS; do cfg_dir_of "$f"; done | awk '!seen[$0]++' | tr '\n' ' ')"

run_dir()    { echo "$RUNS_DIR/$1"; }                  # run_dir <name>
model_file() { [[ "$2" == rf ]] && echo "$RUNS_DIR/$1/random_forest/model.joblib" || echo "$RUNS_DIR/$1/best.pt"; }
# model_ready <name> <kind>: training finished. best.pt exists from the first improving
# epoch on, so a deep model needs run_manifest.json status 'completed'; a Random Forest
# its scored test split (metrics.json and the predictions, written after model.joblib).
model_ready() {
  if [[ "$2" == rf ]]; then
    local ev="$RUNS_DIR/$1/random_forest/eval"
    [[ -f "$ev/metrics.json" && -f "$ev/predictions_profile.npz" ]] \
      && newer "$ev/predictions_profile.npz" "$RUNS_DIR/$1/random_forest/model.joblib"
  else [[ -f "$RUNS_DIR/$1/best.pt" && "$(manifest_status "$RUNS_DIR/$1")" == completed ]]; fi
}

# ---- lock + log ---------------------------------------------------------------------
T_START=$SECONDS
TEE_PID=""
if (( ! DRY_RUN )); then
  mkdir -p "$LOG_DIR"
  LOCK="$LOG_DIR/.train_exp21.lock"
  exec 9>"$LOCK"
  if ! flock -n 9; then
    if [[ "$WAIT" == 1 ]]; then
      # Queue behind the running driver: block on the lock (flock -w in the background
      # plus `wait`, so Ctrl-C / kill reach on_signal at once), a note every
      # WAIT_NOTE_MIN min. Nothing is written before the lock is ours.
      say "another scripts/train_exp21.sh holds the lock $LOCK"
      say "WAIT=1: this driver (pid $$, selected: ${SEL_KEYS% }) waits for it; a note every"
      say "        $WAIT_NOTE_MIN min; Ctrl-C or kill $$ cancels the wait (nothing has started)"
      # the holders, without this driver (the subshell closes fd 9 for fuser and the pipe)
      HOLDERS="$(exec 9>&-; fuser "$LOCK" 2>/dev/null | tr -s ' ' '\n' | sed '/^$/d' \
                 | grep -vx "$$" | paste -sd, -)"
      if [[ -n "$HOLDERS" ]]; then
        say "   processes holding the lock now (a driver, or a step it started):"
        ps -o pid=,pgid=,etime=,args= -p "$HOLDERS" 2>/dev/null | cut -c1-150 | sed 's/^/     /'
      fi
      W0=$SECONDS
      while :; do
        flock -w $(( WAIT_NOTE_MIN * 60 )) 9 & FLOCK_PID=$!
        wait "$FLOCK_PID"; rc=$?
        FLOCK_PID=""
        (( rc == 0 )) && break
        (( rc == 1 )) || fatal "flock failed (exit $rc) while waiting for $LOCK"
        say "  still waiting for the lock: $(( (SECONDS - W0) / 60 )) min so far" \
            "(the running queue: bash scripts/status_exp21.sh)"
      done
      say "lock acquired after $(( (SECONDS - W0) / 60 )) min of waiting: starting"
      T_START=$SECONDS
    else
      exec 9>&-
      say "FATAL: another scripts/train_exp21.sh is running on $LOG_DIR (lock file $LOCK)"
      HOLDERS="$(fuser "$LOCK" 2>/dev/null | tr -s ' ' ',' | sed 's/^,//; s/,$//')"
      if [[ -n "$HOLDERS" ]]; then
        say "   processes holding the lock (a driver, or a step it started):"
        ps -o pid=,pgid=,etime=,args= -p "$HOLDERS" 2>/dev/null | cut -c1-150 | sed 's/^/     /'
        say "   to stop them: kill -- -<pgid>   (a driver stops its running step itself)"
      fi
      say "   to queue behind it instead: WAIT=1 (waits for the lock)"
      exit 1
    fi
  fi
  MAIN_LOG="$LOG_DIR/train_exp21_$(date -u +%Y%m%dT%H%M%SZ).log"
  ln -sfn "$(basename "$MAIN_LOG")" "$LOG_DIR/train_exp21_latest.log"
  # The tee ignores INT / TERM / HUP (see "signals"): it lives until the driver and
  # the pane view have closed the pipe, and logs the driver's last lines.
  exec > >(trap '' INT TERM HUP; exec tee -a "$MAIN_LOG") 2>&1
  TEE_PID=$!
  trap on_pipe PIPE
  SUMMARY_LOG="$LOG_DIR/_summary.log"
  say "queue started (pid $$, host $(hostname))" >>"$SUMMARY_LOG"
fi

if (( NPROC > 1 )); then TRAIN_MODE="DDP: torchrun, nproc_per_node=$NPROC"
else TRAIN_MODE="single GPU, no torchrun"; fi
hr
say "train_exp21.sh  (pid $$)$( (( DRY_RUN )) && echo '  DRY RUN: nothing is executed')$( (( SMOKE )) && echo '  SMOKE')"
say "repo:        $REPO"
say "python:      $PY"
say "selected:    $SEL_KEYS  (ONLY='${ONLY}' SKIP='${SKIP}')"
say "stages:      $STAGES"
if has_stage train; then TG_TXT="$TRAIN_GPUS ($TRAIN_MODE)"; else TG_TXT="unused (no train stage)"; fi
if has_stage eval || has_stage ecosense; then EG_TXT="$EVAL_GPU"; else EG_TXT="unused (no eval / ecosense stage)"; fi
say "train GPUs:  $TG_TXT   eval GPU: $EG_TXT"
say "dataset:     $DATA_VERSION/$DATA_SUBSET   ($DS_DIR; series $SERIES)$( (( NEW_SUBSET )) && echo '  NEW SUBSET: new run names, stages train/eval only')"
[[ -n "$EVAL_OUT" ]] && say "eval out:    $EVAL_OUT/<name>/   (re-evaluation; nothing under runs/ is written)"
say "configs:     ${SEL_CFG_DIRS% }    runs: $RUNS_DIR    logs: $LOG_DIR"
say "summary:     $SUMMARY_OUT    probe: $PROBE_ROOT"
say "force: $FORCE   quiet: $QUIET   stop_on_error: $STOP_ON_ERROR"
(( SMOKE )) && say "smoke:       epochs ${SMOKE_EPOCHS:-1}, ${SMOKE_RF_TREES:-10} trees; ECOSENSE $DEC0 ($SMOKE_ECO_START .. $SMOKE_DATE) + $CON0 ($SMOKE_DATE); registry -> $RUNS_DIR (prefix smoke_)"
(( DRY_RUN )) || [[ -z "${MAIN_LOG:-}" ]] || say "log:         $MAIN_LOG"
(( DRY_RUN )) || say "stop:        Ctrl-C here, or: kill $$   (re-run the same command to resume)"
# CUDA numbers only the GPUs it can use: while a card needs a reset ("GPU requires reset"
# in nvidia-smi), the ids after it shift down by one, and nvidia-smi, which still lists
# every card, then disagrees with CUDA_VISIBLE_DEVICES. Show the card behind each id
# (by UUID) and stop on an id CUDA does not have: the one-GPU trainer would otherwise
# fall back to the CPU. Only the GPUs of the selected stages: an
# eval-only start (scripts/train_v2.sh) never touches the training GPUs.
GPU_BAD=(); GPU_IDS=""
has_stage train && GPU_IDS+="$TRAIN_GPUS "
{ has_stage eval || has_stage ecosense; } && GPU_IDS+="$EVAL_GPU"
for g in $(tr ', ' '\n\n' <<<"$GPU_IDS" | sed '/^$/d' | awk '!seen[$0]++'); do
  U="$(CUDA_VISIBLE_DEVICES="$g" "$PY" -c 'import torch; print(torch.cuda.get_device_properties(0).uuid if torch.cuda.is_available() else "")' 2>/dev/null | tail -n 1)"
  if [[ -z "$U" ]]; then
    say "  CUDA id $g: no usable GPU"; GPU_BAD+=("$g")
  elif command -v nvidia-smi >/dev/null 2>&1; then
    say "  CUDA id $g = nvidia-smi GPU $(nvidia-smi -i "GPU-$U" --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>&1 | head -n 1)"
  else
    say "  CUDA id $g = GPU-$U"
  fi
done
if (( ${#GPU_BAD[@]} )); then
  say "CUDA has no usable GPU with the id(s) ${GPU_BAD[*]}. A card in a fault state is left out of"
  say "CUDA's numbering, so the ids after it shift down by one (nvidia-smi keeps the old ones)."
  if (( DRY_RUN )); then say "(dry run: continuing to show the plan; a real start stops here)"
  else fatal "no usable GPU with the CUDA id(s) ${GPU_BAD[*]}"; fi
fi

# ---- global batch vs the source run (training on another GPU count is a confound) ----
# The trainer's batch_size is per process, so the global batch and the optimizer steps
# per epoch scale with the number of GPUs. exp21 (exp23, exp22) is meant to differ from
# exp16 (exp17, exp14) only by the dataset, the LAI cap and the dataset definition.
WORLD_BAD=()
if has_stage train; then
  for e in "${SEL[@]}"; do
    IFS='|' read -r k kind name <<<"$e"
    [[ "$kind" == train ]] || continue
    [[ "$FORCE" == 1 ]] || ! model_ready "$name" "$kind" || continue     # nothing to train
    read -r SW SB SE < <("$PY" - "${SRC_OF[$k]:-}/run_manifest.json" 2>/dev/null <<'PYEOF' || echo "? ? ?"
import json, sys
t = json.load(open(sys.argv[1])).get("training") or {}
print(t.get("world_size", "?"), t.get("batch_size_per_rank", "?"), t.get("effective_batch_size", "?"))
PYEOF
)
    if [[ ! "$SW" =~ ^[0-9]+$ || ! "$SB" =~ ^[0-9]+$ ]]; then
      say "global batch $k: cannot read the source run's world size (${SRC_OF[$k]:-?}/run_manifest.json)"
      continue
    fi
    MSG="global batch $k: $NPROC GPU(s) x $SB = $(( NPROC * SB ))   (${SRC_OF[$k]}: $SW x $SB = ${SE})"
    if (( NPROC == SW )); then say "$MSG  same"; continue; fi
    if (( SMOKE )); then say "$MSG  differs (smoke: fine)"
    elif [[ "$ALLOW_WORLD_MISMATCH" == 1 ]]; then say "$MSG  DIFFERS (ALLOW_WORLD_MISMATCH=1: training anyway)"
    else say "$MSG  DIFFERS"; WORLD_BAD+=("$k"); fi
  done
fi
hr
if (( ${#WORLD_BAD[@]} )); then
  say "TRAIN_GPUS=$TRAIN_GPUS gives $NPROC training process(es), the source run(s) (exp16 / exp17 / exp14) of ${WORLD_BAD[*]} trained"
  say "with another number: a different global batch and number of optimizer steps per epoch."
  say "Use as many GPUs as the source run (default TRAIN_GPUS=1,2), or set ALLOW_WORLD_MISMATCH=1."
  if (( DRY_RUN )); then say "(dry run: continuing to show the plan; a real start stops here)"
  else fatal "training world size differs from the source run"; fi
fi

# ---- preflight: the dataset (train / eval only) ---------------------------------------
# What a training and an evaluation read (dl_lidar_lai.data.layout / specs; read only): the
# subset spec (built or frozen), subset.json and splits.json, the train/val zarr stores with
# their store_info.json (the trainer checks them against the list), and a test list equal to
# the parent subset's (the z-shift child adds train/val files only). The test store is not
# required: the evaluation reads the npz of the test list. Then `dl-lidar-lai-subset verify`.
dataset_problems() {   # dataset_problems <version> <subset>: one line per problem
  "$PY" - "$1" "$2" <<'PYEOF'
import json, sys
from dl_lidar_lai.data import layout as L, specs as S
v, s = sys.argv[1:3]
try:
    spec = S.load_subset(v, s)
except S.SpecError as exc:
    print(f"subset spec: {exc}")
    sys.exit(0)
r = L.DatasetRef(v, s)
p = []
if spec["lifecycle"] == "draft":
    p.append(f"{S.subset_spec_path(v, s).name}: lifecycle 'draft' (the subset is not built)")
if "extends" not in spec:
    p.append(f"{v}/{s} is not a z-shift subset (no 'extends' in its spec)")
for f in (r.subset_json, r.splits_file):
    if not f.is_file():
        p.append(str(f))
for split in ("train", "val"):
    for f in (r.zarr_store(split), r.store_info(split)):
        if not f.exists():
            p.append(str(f))
if "extends" in spec and r.subset_json.is_file():
    got = ((json.loads(r.subset_json.read_text()).get("lists") or {}).get(L.SPLITS_FILE) or {}).get("test")
    par = ((S.load_subset(v, spec["extends"], resolve=False).get("lists") or {}).get(L.SPLITS_FILE) or {}).get("test")
    if not got or got != par:
        p.append(f"{r.subset_json}: its test list is not the parent's ({spec['extends']}): {got} != {par}")
print("\n".join(p))
PYEOF
}
if has_stage train || has_stage eval; then
  mapfile -t PROBLEMS < <(dataset_problems "$DATA_VERSION" "$DATA_SUBSET" | sed '/^$/d')
  BUILD_HINT="bash scripts/build_zshift_dataset.sh (DATA_VERSION=$DATA_VERSION DATA_SUBSET=$DATA_SUBSET; it runs dl-lidar-lai-subset build --pack)"
  if (( ${#PROBLEMS[@]} )); then
    say "the z-shift subset $DATA_VERSION/$DATA_SUBSET ($DS_DIR) is not built (or not completely):"
    for x in "${PROBLEMS[@]}"; do say "   missing: $x"; done
    if (( SMOKE )); then
      say "   build the smoke subset into SMOKE_DATA_ROOT=$SMOKE_DATA_ROOT first:  bash scripts/build_v2_datasets.sh --smoke"
    else
      say "   build it first:  $BUILD_HINT"
    fi
    (( DRY_RUN )) && say "   (dry run: continuing to show the plan)" || fatal "dataset not ready"
  elif (( DRY_RUN )); then
    say "preflight: dataset complete (spec, subset.json, splits, zarr train/val + store_info, test list = parent's);"
    say "           a real start also runs: $PY -m dl_lidar_lai.cli.subset verify --version $DATA_VERSION --subset $DATA_SUBSET"
  else
    run_cmd "$LOG_DIR/subset_verify.log" "$PY" -m dl_lidar_lai.cli.subset verify \
      --version "$DATA_VERSION" --subset "$DATA_SUBSET" --log-dir "$LOG_DIR/cli/subset" \
      || fatal "dl-lidar-lai-subset verify failed for $DATA_VERSION/$DATA_SUBSET (see $LOG_DIR/subset_verify.log)"
    say "preflight: dataset complete and verified (spec, lists, zarr train/val + store_info, test list = parent's)"
  fi
  if [[ -f "$PROBE_FILES" ]]; then say "probe set:   $PROBE_FILES"
  elif (( ${#PROBLEMS[@]} )); then say "probe set:   not built yet (the dataset build makes one unless PROBE_SHIFTS=\"\")"
  else say "probe set:   none ($PROBE_FILES absent: built with PROBE_SHIFTS=\"\"); probe predictions skipped"; fi
fi
# The probe step runs when the probe set exists; a dry run before the dataset build
# plans it too (the default build makes one).
probe_due() { [[ -f "$PROBE_FILES" ]] || { (( DRY_RUN )) && [[ ! -f "$DS_SPLITS" ]]; }; }

# ---- configs -------------------------------------------------------------------------
for fam in $SEL_FAMS; do                    # the families of the selected keys
  gen_cmd "$fam"
  if (( DRY_RUN )); then
    say "configs (dry run: listed, not written):"
    "$PY" "${GEN[@]}" --list | sed 's/^/    /'
  else
    say "writing configs -> $(cfg_dir_of "$fam")"
    run_cmd "$LOG_DIR/configs.log" "$PY" "${GEN[@]}" || fatal "config generation failed ($fam)"
  fi
done
if (( SMOKE )) && (( ! DRY_RUN )); then
  mkdir -p "$CFG_DIR"
  cat >"$ECO_CFG" <<EOF
# scripts/train_exp21.sh --smoke: configs/ecosense.yaml restricted to one deciduous
# trap and the flights $SMOKE_ECO_START .. $SMOKE_DATE (the pipeline's plots need a pair
# with an in-situ reference; the mixed/coniferous smoke takes $CON0 on $SMOKE_DATE).
base_config: $REPO/configs/ecosense.yaml
eval:
  litter_traps: [$DEC0]
  date_range: {start: $SMOKE_ECO_START, end: $SMOKE_DATE}
  longterm_dhp:
    date_range: {start: $SMOKE_ECO_START, end: $SMOKE_DATE}
EOF
  say "smoke ECOSENSE config -> $ECO_CFG ($DEC0, $SMOKE_ECO_START .. $SMOKE_DATE)"
fi
hr

# =============================================================================
# STAGE train
# =============================================================================
if has_stage train; then
  say "===== STAGE train ====="
  for e in "${SEL[@]}"; do
    IFS='|' read -r KEY KIND NAME <<<"$e"
    CFG="${CFG_OF[$KEY]}"; RUN="$(run_dir "$NAME")"
    hr; say "### train: $KEY  $NAME  [$KIND]"; T0=$SECONDS
    if [[ "$KIND" == rf ]]; then
      if model_ready "$NAME" rf && [[ "$FORCE" != 1 ]]; then
        skip "train:$KEY" "already fitted and scored (FORCE=1 redoes it)"; continue
      fi
      if [[ -e "$RUN/random_forest" && "$FORCE" != 1 ]]; then
        refused "train:$KEY" "$RUN/random_forest exists without a scored test split (an interrupted fit?);" \
                "a default start never replaces it: inspect it, or refit with FORCE=1 ONLY=$KEY STAGES=train"
        continue
      fi
      # The scored test split marks a finished forest: set the earlier one aside, so an
      # interrupted forced refit is redone by the next start.
      [[ "$FORCE" == 1 ]] && set_aside "$RUN/random_forest/eval" metrics.json
      estimate "$KEY training" "${EST_TRAIN[$KEY]:-}" "${EST_TRAIN[$KEY]:-}"
      EST_MB=$(( EST_MB + ${EST_DISK_MB[$KEY]:-0} ))
      run_cmd "$LOG_DIR/$NAME.rf.log" "$PY" -m dl_lidar_lai.cli.baselines --config "$CFG" \
              --log-dir "$LOG_DIR/cli/$NAME" ${OVERWRITE[@]+"${OVERWRITE[@]}"}
      record "$KEY" train $? $(( SECONDS - T0 ))
      continue
    fi
    ST="$(manifest_status "$RUN")"
    if [[ "$ST" == completed && -f "$RUN/best.pt" && "$FORCE" != 1 ]]; then
      skip "train:$KEY" "completed ($RUN/run_manifest.json; FORCE=1 retrains from scratch)"; continue
    fi
    RESUME=()
    if [[ "$FORCE" == 1 ]]; then
      # From scratch: the earlier run's checkpoints and manifest go aside, so a forced
      # run interrupted before its first epoch cannot later "resume" the old model.
      set_aside "$RUN" last.pt best.pt run_manifest.json history.json
    elif [[ -f "$RUN/last.pt" ]]; then
      read -r CK_EP CFG_EP < <(ckpt_epochs "$RUN/last.pt" "$CFG")
      if [[ "$CK_EP" =~ ^[0-9]+$ && "$CFG_EP" =~ ^[0-9]+$ ]] && (( CK_EP >= CFG_EP )); then
        say "  !! $RUN/last.pt already holds all $CK_EP of $CFG_EP epochs, but run_manifest.json"
        say "     says '$ST': nothing left to resume (a run that finished without being"
        say "     finalized, or the files of another run). Inspect $RUN, or retrain from"
        say "     scratch: FORCE=1 ONLY=$KEY STAGES=train (the earlier files are kept as"
        say "     <file>.before_force_<time>)."
        record "$KEY" train 3 $(( SECONDS - T0 ))
        continue
      fi
      RESUME=(--resume "$RUN/last.pt")
      say "  unfinished run (manifest: $ST): resuming from $RUN/last.pt (epoch $CK_EP of $CFG_EP done)"
      if (( ! DRY_RUN )) && [[ -f "$RUN/history.json" ]]; then
        cp -p "$RUN/history.json" "$RUN/history.before_resume_$(date -u +%Y%m%dT%H%M%SZ).json"
      fi
    fi
    if [[ -n "${EST_TRAIN[$KEY]:-}" ]]; then
      T_EST=$(( EST_TRAIN[$KEY] * 2 / NPROC ))
      if (( NPROC == 2 )); then estimate "$KEY training" "$T_EST" "$T_EST"
      else estimate "$KEY training" "$T_EST" "$T_EST" "the 2-GPU figure x 2/$NPROC"; fi
    else
      estimate "$KEY training" "" ""
    fi
    EST_MB=$(( EST_MB + ${EST_DISK_MB[$KEY]:-0} ))
    if (( NPROC > 1 )); then
      say "  DDP: torchrun nproc_per_node=$NPROC on physical GPUs $TRAIN_GPUS"
      run_cmd "$LOG_DIR/$NAME.train.log" env CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" \
        "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
        -m dl_lidar_lai.cli.train --config "$CFG" --log-dir "$LOG_DIR/cli/$NAME" ${RESUME[@]+"${RESUME[@]}"} \
        ${OVERWRITE[@]+"${OVERWRITE[@]}"}
      rc=$?
    else
      # One GPU: the trainer's single-process path takes hardware.devices[0], which
      # under CUDA_VISIBLE_DEVICES=<gpu> must be 0. Train from a copy of the config
      # with hardware.devices [0] (archived in config_resolved.yaml; the eval stage and
      # the ECOSENSE runners choose their device themselves).
      CFG1="${CFG%.yaml}.train_1gpu.yaml"
      if (( ! DRY_RUN )); then
        "$PY" - "$CFG" "$CFG1" <<'PYEOF' || fatal "could not write $CFG1"
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
c.setdefault("hardware", {})["devices"] = [0]
with open(sys.argv[2], "w") as f:
    f.write(f"# {sys.argv[1]} with hardware.devices [0]: one-GPU training under "
            "CUDA_VISIBLE_DEVICES (scripts/train_exp21.sh)\n")
    yaml.safe_dump(c, f, sort_keys=False, default_flow_style=False)
PYEOF
      fi
      say "  one GPU: physical GPU $TRAIN_GPUS (no torchrun; config copy $CFG1)"
      run_cmd "$LOG_DIR/$NAME.train.log" env CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" \
        "$PY" -m dl_lidar_lai.cli.train --config "$CFG1" --log-dir "$LOG_DIR/cli/$NAME" \
        ${RESUME[@]+"${RESUME[@]}"} ${OVERWRITE[@]+"${OVERWRITE[@]}"}
      rc=$?
    fi
    record "$KEY" train $rc $(( SECONDS - T0 ))
  done
fi

# =============================================================================
# STAGE eval: synthetic test split, probe set, synthetic summary
# =============================================================================
if has_stage eval; then
  hr; say "===== STAGE eval (GPU $EVAL_GPU) ====="
  PROBE_T5=(); PROBE_SIB=(); PROBE_PEER=()
  for e in "${SEL[@]}"; do
    IFS='|' read -r KEY KIND NAME <<<"$e"
    RUN="$(run_dir "$NAME")"; MF="$(model_file "$NAME" "$KIND")"
    if ! model_ready "$NAME" "$KIND" && (( ! DRY_RUN )); then
      if [[ -f "$MF" ]]; then
        hr; say "### eval: $KEY  $NAME"
        say "  !! training not finished (manifest: $(manifest_status "$RUN")): not evaluated; re-run the train stage"
        record "$KEY" eval 1 0
      else
        skip "eval:$KEY" "not trained yet ($MF)"
      fi
      continue
    fi
    PROBE_T5+=("$KEY"); PROBE_SIB+=("$(sibling_key "$KEY")")
    P="$(peer_key "$KEY")"; [[ -n "$P" ]] && PROBE_PEER+=("$P")
    if [[ -n "$EVAL_OUT" ]]; then          # re-evaluation into a scratch folder, never runs/
      hr; say "### eval: $KEY  $NAME  -> $EVAL_OUT/$NAME"; T0=$SECONDS
      if [[ "$KIND" == rf ]]; then OD="$EVAL_OUT/$NAME/random_forest"; else OD="$EVAL_OUT/$NAME/eval"; fi
      if [[ -f "$OD/metrics.json" && "$FORCE" != 1 ]]; then skip "eval:$KEY" "$OD/metrics.json exists"; continue; fi
      if [[ "$KIND" == rf ]]; then
        run_cmd "$EVAL_OUT/$NAME/rf_rescore.log" "$PY" -m dl_lidar_lai.cli.baselines --config "${CFG_OF[$KEY]}" \
          --score-only --out-dir "$OD" --n-jobs "${RF_N_JOBS:-1}" --log-dir "$EVAL_OUT/$NAME/logs"
      else
        estimate "$KEY synthetic test" "${EST_EVAL_LO[$KEY]:-}" "${EST_EVAL_HI[$KEY]:-}"
        CFGX="$EVAL_OUT/$NAME/eval_1gpu.yaml"   # as the eval stage's copy, but outside configs/
        if (( ! DRY_RUN )); then
          mkdir -p "$EVAL_OUT/$NAME"
          "$PY" - "${CFG_OF[$KEY]}" "$CFGX" <<'PYEOF' || fatal "could not write $CFGX"
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
c.setdefault("hardware", {})["devices"] = [0]
with open(sys.argv[2], "w") as f:
    f.write(f"# {sys.argv[1]} with hardware.devices [0]: re-evaluation under "
            "CUDA_VISIBLE_DEVICES (scripts/train_exp21.sh EVAL_OUT)\n")
    yaml.safe_dump(c, f, sort_keys=False, default_flow_style=False)
PYEOF
        fi
        run_cmd "$EVAL_OUT/$NAME/reeval.log" env CUDA_VISIBLE_DEVICES="$EVAL_GPU" \
          "$PY" -m dl_lidar_lai.cli.evaluate --use-run-config --config "$CFGX" --checkpoint "$MF" \
          --out-dir "$OD" --log-dir "$EVAL_OUT/$NAME/logs"
      fi
      record "$KEY" eval $? $(( SECONDS - T0 ))
      continue
    fi
    [[ "$KIND" == rf ]] && continue        # the Random Forest scored its test split in train
    hr; say "### eval: $KEY  $NAME"; T0=$SECONDS
    if [[ -f "$RUN/eval/metrics.json" && "$FORCE" != 1 ]]; then
      if newer "$MF" "$RUN/eval/metrics.json"; then
        refused "eval:$KEY" "$RUN/eval/metrics.json is older than $MF; a default start never replaces an" \
                "evaluation: FORCE=1 ONLY=$KEY STAGES=eval redoes it (EVAL_OUT=<dir> evaluates into a scratch folder)"
      else
        skip "eval:$KEY" "$RUN/eval/metrics.json is newer than best.pt"
      fi
      continue
    fi
    estimate "$KEY synthetic test" "${EST_EVAL_LO[$KEY]:-}" "${EST_EVAL_HI[$KEY]:-}"
    # --use-run-config: the model and data pipeline of the checkpoint's own config;
    # --config only overrides eval/train/hardware. As in the one-GPU training path, the
    # evaluator runs under CUDA_VISIBLE_DEVICES=$EVAL_GPU from a copy of the config with
    # hardware.devices [0]: with CUDA_VISIBLE_DEVICES unset, torch counts the GPUs through
    # NVML, and while a card needs a reset the CUDA runtime sees one fewer, so every CUDA
    # call fails at initialization.
    CFGE="${CFG_OF[$KEY]%.yaml}.eval_1gpu.yaml"
    if (( ! DRY_RUN )); then
      "$PY" - "${CFG_OF[$KEY]}" "$CFGE" <<'PYEOF' || fatal "could not write $CFGE"
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
c.setdefault("hardware", {})["devices"] = [0]
with open(sys.argv[2], "w") as f:
    f.write(f"# {sys.argv[1]} with hardware.devices [0]: evaluation under "
            "CUDA_VISIBLE_DEVICES (scripts/train_exp21.sh)\n")
    yaml.safe_dump(c, f, sort_keys=False, default_flow_style=False)
PYEOF
    fi
    run_cmd "$LOG_DIR/$NAME.eval.log" env CUDA_VISIBLE_DEVICES="$EVAL_GPU" \
      "$PY" -m dl_lidar_lai.cli.evaluate --use-run-config --config "$CFGE" \
      --checkpoint "$MF" --log-dir "$LOG_DIR/cli/$NAME" ${OVERWRITE[@]+"${OVERWRITE[@]}"}
    record "$KEY" eval $? $(( SECONDS - T0 ))
  done
  # A v2 model's peer (exp18x / exp20x: the same model on the original scans,
  # runs/new_foliage_max75_zshift_exp18*/_exp20*) joins the compared models once it is trained.
  for P in ${PROBE_PEER[@]+"${PROBE_PEER[@]}"}; do
    in_list "$P" "${PROBE_T5[*]}" && continue
    if registry_ready "$P"; then
      in_list "$P" "${PROBE_SIB[*]}" || PROBE_SIB+=("$P")
    else
      say "  probe: the peer $P is not trained (or its config is missing): not predicted"
    fi
  done
  if [[ -n "$EVAL_OUT" ]] || (( NEW_SUBSET )); then
    # the probe-eval and the summary go through the method registry (the existing runs)
    (( ${#PROBE_T5[@]} )) && skip "eval:probe+summary" \
      "$( [[ -n "$EVAL_OUT" ]] && echo "EVAL_OUT re-evaluation" || echo "new subset $DATA_SUBSET: its runs are not in the registry" )"
  elif (( ${#PROBE_T5[@]} )); then
    if probe_due; then
      hr; say "### probe set: ${PROBE_T5[*]} + compared models ${PROBE_SIB[*]}"; T0=$SECONDS
      NP=$(( ${#PROBE_T5[@]} + ${#PROBE_SIB[@]} ))
      estimate "probe set, $NP models" "$NP" "$(( 2 * NP ))"
      # The compared models (the siblings, the exp18x / exp20x peers) are predicted once
      # per probe set (the v2 one); FORCE only redoes the selected v2 models.
      run_cmd "$LOG_DIR/probe.log" env CUDA_VISIBLE_DEVICES="$EVAL_GPU" "$PY" scripts/score_exp18.py \
        probe-eval --series "$SERIES" --keys "${PROBE_SIB[@]}" --probe-root "$PROBE_ROOT" \
        --version "$DATA_VERSION" --subset "$DATA_SUBSET"
      rc1=$?
      PF=(); [[ "$FORCE" == 1 ]] && PF=(--force)
      run_cmd "$LOG_DIR/probe.log" env CUDA_VISIBLE_DEVICES="$EVAL_GPU" "$PY" scripts/score_exp18.py \
        probe-eval --series "$SERIES" --keys "${PROBE_T5[@]}" --probe-root "$PROBE_ROOT" \
        --version "$DATA_VERSION" --subset "$DATA_SUBSET" ${PF[@]+"${PF[@]}"}
      rc2=$?
      record "probe" eval $(( rc1 | rc2 )) $(( SECONDS - T0 ))
    else
      skip "eval:probe" "no probe set ($PROBE_FILES)"
    fi
    hr; say "### synthetic summary (all rows + originals only, probe)"; T0=$SECONDS
    run_cmd "$LOG_DIR/score_synthetic.log" "$PY" scripts/score_exp18.py --series "$SERIES" \
      --parts synthetic probe --out "$SUMMARY_OUT" --probe-root "$PROBE_ROOT" ${PARTIAL[@]+"${PARTIAL[@]}"}
    record "synthetic summary" eval $? $(( SECONDS - T0 ))
  fi
fi

# =============================================================================
# STAGE ecosense: 15 deciduous traps (pipeline), 9 mixed/coniferous, profiles
# =============================================================================
if has_stage ecosense; then
  hr; say "===== STAGE ecosense (GPU $EVAL_GPU) ====="
  ECO_RUNS=(); ECO_RFS=(); MIX=(); PRO=()
  RUNS_ABS="$(realpath -m "$RUNS_DIR")"
  for e in "${SEL[@]}"; do
    IFS='|' read -r KEY KIND NAME <<<"$e"
    RUN="$(run_dir "$NAME")"; MF="$(model_file "$NAME" "$KIND")"
    if ! model_ready "$NAME" "$KIND" && (( ! DRY_RUN )); then
      skip "ecosense:$KEY" "training not finished ($RUN)"; continue
    fi
    if [[ "$KIND" == rf ]]; then DEC="$RUN/random_forest/$ECO_SUBDIR"; else DEC="$RUN/$ECO_SUBDIR"; fi
    # Existing ECOSENSE outputs are never replaced by default (also when older than the model:
    # reported, FORCE=1 redoes them); missing ones are made.
    REDO=0     # the profiles verify against both stored predictions: redo them with either
    if [[ "$FORCE" == 1 || ! -f "$DEC/summary.json" ]]; then
      REDO=1
      if [[ "$KIND" == rf ]]; then ECO_RFS+=("${CFG_OF[$KEY]}")
      elif [[ "$RUNS_DIR" == runs ]]; then ECO_RUNS+=("$NAME")
      else ECO_RUNS+=("$RUNS_ABS/$NAME"); fi
    elif newer "$MF" "$DEC/summary.json"; then
      refused "ecosense-deciduous:$KEY" "$DEC/summary.json is older than the model; FORCE=1 ONLY=$KEY STAGES=ecosense redoes it"
    else
      skip "ecosense-deciduous:$KEY" "$DEC/summary.json is newer than the model"
    fi
    MOUT="$MIXED_PRED/$KEY"
    if [[ "$FORCE" == 1 || ! -f "$MOUT/done.json" ]]; then
      REDO=1; MIX+=("$KEY")
    elif newer "$MF" "$MOUT/done.json"; then
      refused "ecosense-mixed:$KEY" "$MOUT/done.json is older than the model; FORCE=1 ONLY=$KEY STAGES=ecosense redoes it"
    else skip "ecosense-mixed:$KEY" "$MOUT/done.json is newer than the model"; fi
    POUT="$PROFILE_PRED/$KEY"
    if (( REDO )) || [[ "$FORCE" == 1 || ! -f "$POUT/done.json" ]]; then
      PRO+=("$KEY")
    elif newer "$MF" "$POUT/done.json" || newer "$DEC/summary.json" "$POUT/done.json" \
         || newer "$MOUT/done.json" "$POUT/done.json"; then
      refused "ecosense-profiles:$KEY" "$POUT/done.json is older than the model or its stored predictions;" \
              "FORCE=1 ONLY=$KEY STAGES=ecosense redoes it"
    else skip "ecosense-profiles:$KEY" "$POUT/done.json is newer than the model and its stored predictions"; fi
    if (( REDO )) || in_list "$KEY" "${PRO[*]:-}"; then
      say "  $KEY ECOSENSE (deciduous pipeline + mixed/coniferous + profiles, all that are due):"
      estimate "$KEY ECOSENSE" "${EST_ECO_LO[$KEY]:-}" "${EST_ECO_HI[$KEY]:-}"
      EST_MB=$(( EST_MB + 30 ))
    fi
  done

  if (( ${#ECO_RUNS[@]} + ${#ECO_RFS[@]} )); then
    hr; say "### 15 deciduous traps through the pipeline: ${ECO_RUNS[*]:-} ${ECO_RFS[*]:-}"; T0=$SECONDS
    run_cmd "$LOG_DIR/ecosense_deciduous.log" "$PY" scripts/run_ecosense_evaluations.py \
      --gpu "$EVAL_GPU" --config "$ECO_CFG" --skip-beer-lambert --continue-on-error --force \
      --log-dir "$LOG_DIR/ecosense_deciduous" --cli-log-dir "$LOG_DIR/cli/ecosense" \
      --rf-cpu-limit "$ECO_RF_THREADS" \
      --runs ${ECO_RUNS[@]+"${ECO_RUNS[@]}"} --rf-configs ${ECO_RFS[@]+"${ECO_RFS[@]}"}
    record "deciduous traps" ecosense $? $(( SECONDS - T0 ))
  fi
  if (( ${#MIX[@]} )); then
    hr; say "### 9 mixed/coniferous traps: ${MIX[*]}"; T0=$SECONDS
    if (( SMOKE )); then
      rc=0
      for k in "${MIX[@]}"; do
        run_cmd "$LOG_DIR/ecosense_mixed.log" "$PY" scripts/run_ecosense_mixed_conifer_inference.py \
          --smoke "$k" --out-root "$MIXED_ROOT" --gpu "$EVAL_GPU" --rf-threads "$ECO_RF_THREADS" || rc=1
      done
    else
      run_cmd "$LOG_DIR/ecosense_mixed.log" "$PY" scripts/run_ecosense_mixed_conifer_inference.py \
        --only "${MIX[@]}" --force --gpu "$EVAL_GPU" --rf-threads "$ECO_RF_THREADS"
      rc=$?
    fi
    record "mixed/coniferous traps" ecosense $rc $(( SECONDS - T0 ))
  fi
  if (( ${#PRO[@]} )); then
    hr; say "### per-footprint profiles, 24 traps: ${PRO[*]}"; T0=$SECONDS
    if (( SMOKE )); then
      rc=0
      for k in "${PRO[@]}"; do
        run_cmd "$LOG_DIR/ecosense_profiles.log" "$PY" scripts/run_ecosense_profile_inference.py \
          --smoke "$k" --smoke-dates "$SMOKE_DATE" --traps "$DEC0" "$CON0" \
          --out-root "$PROFILE_ROOT" --pred-root "$MIXED_PRED" --gpus "$EVAL_GPU" || rc=1
      done
    else
      run_cmd "$LOG_DIR/ecosense_profiles.log" "$PY" scripts/run_ecosense_profile_inference.py \
        --only "${PRO[@]}" --force --gpus "$EVAL_GPU" --rf-lanes "$PROFILE_RF_LANES"
      rc=$?
    fi
    record "profiles" ecosense $rc $(( SECONDS - T0 ))
  fi
fi

# =============================================================================
# STAGE score / diag (every model of the series with results, and every exp23 model
# whose model exists; not only the selected ones)
# =============================================================================
if has_stage score; then
  hr; say "===== STAGE score ====="; T0=$SECONDS
  estimate "score" 1 1
  SC=("$PY" scripts/score_exp18.py --series "$SERIES" --out "$SUMMARY_OUT" --pred-root "$MIXED_PRED" --probe-root "$PROBE_ROOT"
      ${PARTIAL[@]+"${PARTIAL[@]}"})
  run_cmd "$LOG_DIR/score.log" "${SC[@]}"
  record "score_exp18" score $? $(( SECONDS - T0 ))
fi
if has_stage diag; then
  hr; say "===== STAGE diag ====="; T0=$SECONDS
  # The ECOSENSE point-height cache is model-independent: seed it once from exp18's (a
  # copy; the exp18 file is never written), it is extended where samples are missing.
  CACHE_V2="$SUMMARY_OUT/vertical/cache/ecosense_footprint_heights.npz"
  CACHE_18="runs/summary/exp18/vertical/cache/ecosense_footprint_heights.npz"
  if [[ ! -f "$CACHE_V2" && -f "$CACHE_18" ]] && (( ! DRY_RUN )); then
    mkdir -p "$(dirname "$CACHE_V2")" && cp -p "$CACHE_18" "$CACHE_V2" \
      && say "  diag: point-height cache seeded from $CACHE_18"
  fi
  if [[ -f "$CACHE_V2" || -f "$CACHE_18" ]]; then estimate "diag" 1 2
  else estimate "diag (first run: builds the ECOSENSE point-height cache)" 5 15; fi
  DG=("$PY" scripts/analyze_vertical_profiles.py --series "$SERIES" --out "$SUMMARY_OUT/vertical"
      --profiles-root "$PROFILE_PRED" --probe-root "$PROBE_ROOT" --workers "$DIAG_WORKERS")
  (( SMOKE )) && DG+=(--subset-from-tier5)
  run_cmd "$LOG_DIR/diag.log" "${DG[@]}"
  record "analyze_vertical_profiles" diag $? $(( SECONDS - T0 ))
fi

report
(( ${#DONE_FAIL[@]} == 0 ))
