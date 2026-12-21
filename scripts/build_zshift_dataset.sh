#!/usr/bin/env bash
# =============================================================================
# Build (or verify) a z-shift subset of a dataset version with dl-lidar-lai-subset, without
# re-creating or modifying any existing file (docs/DATA.md §5).
#
# A z-shift subset extends its parent subset: configs/datasets/<version>/<subset>.yaml has
# `extends: <parent>` and a `zshift` block (min_height_m, shift_sets_m, probe_shifts_m, seed,
# salts, the thinned/rotated variants, the selected stands). Its lists are the parent's lists
# plus one z-shifted copy (and its 5 thinned and 3 rotated copies) of every original
# footprint of the tall train/val stands, appended in sorted order; its test list is the
# parent's; its probe list holds shifted copies of the test footprints (diagnostics only,
# not a split). dl-lidar-lai-subset build
#   computes the z-shift copies the version base does not hold yet into
#     data/<version>/samples_zshift{,_thinned,_rotated,_probe}/ (additive, no-clobber; the
#     version-level z-shift step, from an explicit plan; a stand without a height fails),
#   writes data/<version>/subsets/<subset>/ (splits.json, probe_files.json, zshift_plan.csv,
#     samples_index, subset.json) and, with --pack, its zarr stores (zarr/<split>/store.zarr
#     + store_info.json; the test store is the parent's hard-linked twin),
#   and only verifies a subset that is built or frozen (its lists are pinned in its spec).
# This driver checks the spec, takes its own lock, logs, and runs the builder in its own
# process group (stoppable, re-runnable: the builder resumes; finished files are kept).
#
# The shift sets, probe shifts, minimum height and seed are subset spec parameters: a new
# z-shift subset is a new spec (lifecycle draft) under configs/datasets/<version>/, never a
# change of an existing one.
#
# Usage
# -----
#   cd <repo>
#   bash scripts/build_zshift_dataset.sh --dry-run          # the builder's plan, writes nothing
#   tmux new -s zshift                                      # detach: Ctrl-b d
#   DATA_SUBSET=<new z-shift subset> bash scripts/build_zshift_dataset.sh
#   bash scripts/build_zshift_dataset.sh                    # v2/foliage_max75_zshift: verifies (built)
#   tail -f logs/build_zshift/build_zshift_latest.log
#   bash scripts/build_zshift_dataset.sh --smoke            # into a scratch data root
#
# Knobs (environment variables; --dry-run / --smoke set the flags)
#   DATA_VERSION=v2                    the dataset version
#   DATA_SUBSET=foliage_max75_zshift   the z-shift subset (its spec: configs/datasets/<v>/<s>.yaml)
#   PACK=1                             also pack the zarr stores (--pack); 0: lists only
#   OUT=<abs dir>                      write the subset into this scratch folder (--out; it must
#                                      not exist and lie outside data/), e.g. for a rehearsal
#   SMOKE_DATA_ROOT                    smoke: the scratch data root (default ${TMPDIR:-/tmp}/
#                                      dl_lidar_lai_v2_smoke/data), exported as
#                                      DL_LIDAR_LAI_DATA_ROOT; it must hold the version
#   SMOKE_SPECS_ROOT                   smoke: a scratch copy of configs/datasets matching it
#                                      (default <SMOKE_DATA_ROOT>/../specs), exported as
#                                      DL_LIDAR_LAI_SPECS_ROOT with DL_LIDAR_LAI_SMOKE=1
#   LOG_DIR=logs/build_zshift          the driver's log folder (never under data/)
#   PY=<python>                        default: the dl_lidar_lai conda env interpreter
#   Refused when set: DATASET, SOURCE, OUT_ROOT, STEPS,
#   MIN_HEIGHT, SHIFT_SETS, PROBE_SHIFTS, SEED, SMOKE_FOOTPRINTS, WORKERS, PACK_WORKERS, FORCE
#
# Stop: Ctrl-C in the tmux pane / terminal, or kill <driver pid> (in the log's first lines):
# the builder's process group gets SIGTERM, SIGKILL after 60 s. Re-run the same command to
# resume.
#
# Logs: <LOG_DIR>/build_zshift_<UTC timestamp>.log (+ build_zshift_latest.log); the builder
# logs to its default folder outside data/ (REPO/logs/subset/) unless --log-dir says otherwise.
# The builder's version lock is data/<version>/.lock.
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
for v in DATASET SOURCE OUT_ROOT STEPS MIN_HEIGHT SHIFT_SETS PROBE_SHIFTS SEED SMOKE_FOOTPRINTS \
         WORKERS PACK_WORKERS FORCE; do
  if [[ -n "${!v:-}" ]]; then
    echo "$v is not supported: a z-shift subset is defined by its spec" \
         "configs/datasets/<version>/<subset>.yaml (DATA_VERSION, DATA_SUBSET); see --help" >&2
    exit 2
  fi
done

DATA_VERSION="${DATA_VERSION:-v2}"
DATA_SUBSET="${DATA_SUBSET:-foliage_max75_zshift}"
PACK="${PACK:-1}"
OUT="${OUT:-}"
LOG_DIR="${LOG_DIR:-logs/build_zshift}"
[[ "$PACK" == 0 || "$PACK" == 1 ]] || { echo "PACK='$PACK': expected 0 or 1" >&2; exit 2; }
case "$(realpath -m "$LOG_DIR")/" in "$REPO"/data/*|"$REPO_REAL"/data/*)
  echo "LOG_DIR must be outside data/: $LOG_DIR" >&2; exit 2 ;; esac
if [[ -n "$OUT" ]]; then
  [[ "$OUT" == /* ]] || { echo "OUT must be an absolute path: $OUT" >&2; exit 2; }
  case "$(realpath -m "$OUT")/" in "$REPO"/data/*|"$REPO_REAL"/data/*)
    echo "OUT must be outside data/: $OUT" >&2; exit 2 ;; esac
  [[ -e "$OUT" ]] && { echo "OUT must not exist yet: $OUT" >&2; exit 2; }
fi
if (( SMOKE )); then
  SMOKE_DATA_ROOT="$(realpath -m "${SMOKE_DATA_ROOT:-${TMPDIR:-/tmp}/dl_lidar_lai_v2_smoke/data}")"
  case "$SMOKE_DATA_ROOT/" in "$REPO"/data/*|"$REPO_REAL"/data/*)
    echo "SMOKE_DATA_ROOT must be a scratch data root outside data/: $SMOKE_DATA_ROOT" >&2; exit 2 ;; esac
  [[ -d "$SMOKE_DATA_ROOT/$DATA_VERSION" ]] || {
    echo "SMOKE_DATA_ROOT=$SMOKE_DATA_ROOT holds no version $DATA_VERSION (a scratch copy of a few stands" \
         "of data/$DATA_VERSION is made first, never hard links)" >&2; exit 2; }
  export DL_LIDAR_LAI_DATA_ROOT="$SMOKE_DATA_ROOT"
  # the specs of a scratch data root are a scratch copy too (never the specs in git), and the builders
  # see a smoke run (they refuse REPO/data and the real mount then)
  SMOKE_SPECS_ROOT="$(realpath -m "${SMOKE_SPECS_ROOT:-$(dirname "$SMOKE_DATA_ROOT")/specs}")"
  case "$SMOKE_SPECS_ROOT/" in "$REPO"/configs/datasets/*|"$REPO_REAL"/configs/datasets/*)
    echo "SMOKE_SPECS_ROOT must be a scratch copy of configs/datasets, not the specs in git: $SMOKE_SPECS_ROOT" >&2
    exit 2 ;; esac
  [[ -f "$SMOKE_SPECS_ROOT/$DATA_VERSION.yaml" ]] || {
    echo "SMOKE_SPECS_ROOT=$SMOKE_SPECS_ROOT holds no $DATA_VERSION.yaml (a scratch copy of configs/datasets" \
         "whose integrity matches the scratch data root)" >&2; exit 2; }
  export DL_LIDAR_LAI_SMOKE=1 DL_LIDAR_LAI_SPECS_ROOT="$SMOKE_SPECS_ROOT"
fi

DEFAULT_PY="${CONDA_EXE:+${CONDA_EXE%/bin/conda}/envs/ml_lidar_lai/bin/python}"  # the conda env ml_lidar_lai

[[ -x "$DEFAULT_PY" ]] || DEFAULT_PY="${CONDA_EXE:+${CONDA_EXE%/bin/conda}/envs/dl_lidar_lai/bin/python}"  # or one named dl_lidar_lai
if [[ -z "${PY:-}" ]]; then
  if [[ -n "$DEFAULT_PY" && -x "$DEFAULT_PY" ]]; then PY="$DEFAULT_PY"; else PY="$(command -v python || true)"; fi
fi

ts()  { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
# say: a timestamped line; once the log file is known (LOG) and the terminal logger
# is gone (see on_pipe), the line goes straight into the log instead of being lost
say() {
  local line; line="[$(ts)] $*"
  printf '%s\n' "$line" 2>/dev/null || { [[ -n "${LOG:-}" ]] && printf '%s\n' "$line" >>"$LOG"; }
}
hr()  { printf '%s\n' "-------------------------------------------------------------------------------"; }

if [[ -z "$PY" ]] || ! "$PY" -c "import dl_lidar_lai" >/dev/null 2>&1; then
  say "FATAL: '${PY:-python}' cannot import dl_lidar_lai; run 'conda activate ml_lidar_lai' or set PY=..."
  exit 1
fi

# ---- preflight: the subset spec (dl_lidar_lai.data.specs / layout; reads only) -------------
# prints "<lifecycle> <subset folder> <data root>"; fails if the spec is missing, invalid or
# not a z-shift subset
SPEC_OUT="$("$PY" - "$DATA_VERSION" "$DATA_SUBSET" 2>&1 <<'PYEOF'
import sys
from dl_lidar_lai.data import layout as L, specs as S
v, s = sys.argv[1:3]
try:
    spec = S.load_subset(v, s)
except (S.SpecError, L.LayoutError) as exc:
    sys.exit(f"subset spec: {exc}")
if "extends" not in spec or "zshift" not in spec:
    sys.exit(f"{v}/{s} is not a z-shift subset (no 'extends' + 'zshift' in its spec); "
             f"build it with scripts/build_v2_datasets.sh or dl-lidar-lai-subset build")
r = L.DatasetRef(v, s)
print(spec["lifecycle"], r.subset_dir, r.root)
PYEOF
)" || { say "FATAL: $SPEC_OUT"; exit 1; }
read -r LIFECYCLE SUBSET_DIR DATA_ROOT_USED <<<"$SPEC_OUT"

CMD=("$PY" -m dl_lidar_lai.cli.subset)
if [[ "$LIFECYCLE" == draft ]]; then
  CMD+=(build --version "$DATA_VERSION" --subset "$DATA_SUBSET")
  (( PACK )) && CMD+=(--pack)
  [[ -n "$OUT" ]] && CMD+=(--out "$OUT")
  WHAT="build (a draft spec)$( (( PACK )) && echo ', with the zarr stores')"
else
  [[ -n "$OUT" ]] && { say "FATAL: OUT is for a build; $DATA_VERSION/$DATA_SUBSET is $LIFECYCLE (verified only)"; exit 2; }
  CMD+=(verify --version "$DATA_VERSION" --subset "$DATA_SUBSET")
  WHAT="verify ($LIFECYCLE: its lists are pinned, nothing is written)"
fi

if (( DRY_RUN )); then
  say "subset:    $DATA_VERSION/$DATA_SUBSET ($LIFECYCLE)   folder: $SUBSET_DIR"
  say "data root: $DATA_ROOT_USED"
  say "plan:      $WHAT"
  if [[ "$LIFECYCLE" == draft ]]; then
    say "\$ ${CMD[*]} --dry-run"
    "${CMD[@]}" --dry-run
    exit $?
  fi
  say "\$ ${CMD[*]}   (not run in a dry run)"
  exit 0
fi

# ---- lock + logging ------------------------------------------------------------
mkdir -p "$LOG_DIR"
LOG_ABS="$(cd "$LOG_DIR" && pwd)"
LOCK="$LOG_ABS/.build.lock"
exec 9>"$LOCK"
if ! flock -n 9; then
  exec 9>&-
  echo "FATAL: another build_zshift_dataset.sh is running (lock file $LOCK)" >&2
  HOLDERS="$(fuser "$LOCK" 2>/dev/null | tr -s ' ' ',' | sed 's/^,//; s/,$//')"
  if [[ -n "$HOLDERS" ]]; then
    echo "   processes holding the lock (a driver, or the build it started):" >&2
    ps -o pid=,pgid=,etime=,args= -p "$HOLDERS" 2>/dev/null | cut -c1-150 | sed 's/^/     /' >&2
    echo "   follow: tail -f $LOG_ABS/build_zshift_latest.log   stop: kill <driver pid>" >&2
  fi
  exit 1
fi
# Re-point _latest only now that the lock is ours: a refused second start must not
# turn `tail -f .../build_zshift_latest.log` away from the running build.
LOG="$LOG_ABS/build_zshift_$(date -u +%Y%m%dT%H%M%SZ).log"
ln -sfn "$(basename "$LOG")" "$LOG_ABS/build_zshift_latest.log"
# The tee ignores INT / TERM / HUP: Ctrl-C reaches the whole foreground process group,
# and a tee that died with it would make the driver's next line of output a fatal
# SIGPIPE before the build was stopped. It ends when the driver closes the pipe.
exec > >(trap '' INT TERM HUP; exec tee -a "$LOG") 2>&1
# The logger died anyway (e.g. kill -9): keep the driver alive (its death would orphan
# the build) and log straight into the log file from here on.
PIPE_LOST=0
on_pipe() {
  (( PIPE_LOST )) && return 0
  PIPE_LOST=1
  exec >>"$LOG" 2>&1
  say "note: the terminal logger is gone; logging straight into $LOG"
}
trap on_pipe PIPE

hr
say "build_zshift_dataset.sh  (pid $$, host $(hostname))"
say "repo:      $REPO"
say "python:    $PY"
say "subset:    $DATA_VERSION/$DATA_SUBSET ($LIFECYCLE)   folder: $SUBSET_DIR"
say "data root: $DATA_ROOT_USED$( (( SMOKE )) && echo '   (SMOKE)')"
say "plan:      $WHAT$( [[ -n "$OUT" ]] && echo "   -> $OUT")"
say "log:       $LOG"
say "follow:    tail -f $LOG_ABS/build_zshift_latest.log"
say "stop:      Ctrl-C here, or: kill $$   (re-run the same command to resume)"
hr

# ---- the build, in its own process group -------------------------------------------
# setsid: the builder, its worker processes and the zarr packer form one process group
# outside the terminal's (bash also starts it with SIGINT ignored), so a signal to this
# driver -- Ctrl-C, `kill <driver pid>`, a closed terminal -- is forwarded to the whole
# group here instead of orphaning it. SIGTERM first, before anything is printed; SIGKILL
# after 60 s.
BUILD_PGID=""; STOPPING=0
note() { say "$@"; }   # a status line of on_signal (SIGPIPE ignored there: see say)
on_signal() {
  trap '' PIPE
  local pg="$BUILD_PGID" i
  if (( STOPPING )); then
    [[ -n "$pg" ]] && kill -KILL -- "-$pg" 2>/dev/null
    note "received SIG$1 while stopping: process group ${pg:-none} killed"
    exit 130
  fi
  STOPPING=1
  [[ -n "$pg" ]] && kill -TERM -- "-$pg" 2>/dev/null
  { printf '\n'; } 2>/dev/null               # the builder's last output line may lack its newline
  note "received SIG$1: stopping the build${pg:+ (process group $pg: SIGTERM sent)}"
  if [[ -n "$pg" ]]; then
    for (( i = 0; i < 60; i++ )); do kill -0 -- "-$pg" 2>/dev/null || break; sleep 1; done
    if kill -0 -- "-$pg" 2>/dev/null; then
      kill -KILL -- "-$pg" 2>/dev/null
      note "process group $pg still alive after 60 s: SIGKILL sent"
    fi
  fi
  note "STOPPED after $(( SECONDS - T0 ))s. Completed work is kept: re-run the same command"
  note "to resume. Log: $LOG"
  exit 130
}

T0=$SECONDS
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP
say "\$ ${CMD[*]}"
setsid "${CMD[@]}" </dev/null &
BUILD_PGID=$!
wait "$BUILD_PGID"
rc=$?
BUILD_PGID=""
hr
if (( rc != 0 )); then
  say "FAILED (exit $rc) after $(( SECONDS - T0 ))s. Completed work is kept: fix the cause"
  say "and re-run the same command to resume. Log: $LOG"
  exit "$rc"
fi
say "done in $(( SECONDS - T0 ))s"
say "training configs need:"
say "  dataset:       {version: $DATA_VERSION, subset: $DATA_SUBSET}   (dl_lidar_lai.data.layout)"
say "  splits:        $SUBSET_DIR/splits.json"
say "  zarr stores:   $SUBSET_DIR/zarr/{train,val,test}/store.zarr"
if [[ -f "$SUBSET_DIR/probe_files.json" ]]; then
  say "  probe set:     $SUBSET_DIR/probe_files.json   (diagnostics only, not a split)"
fi
say "log: $LOG"
