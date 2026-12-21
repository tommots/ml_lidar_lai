#!/usr/bin/env bash
# =============================================================================
# Build or verify the subsets of the v2 synthetic dataset (the pulse10 re-scans with the L2-like
# dead zone; the training data of exp21 / exp23 and exp22) with dl-lidar-lai-subset.
#
# v2 is one dataset version, data/v2/ (docs/DATA.md):
#   base       filtered_pc, voxels_1m, samples, samples_rotated, samples_thinned and the four
#              samples_zshift* folders, one copy per stand and file, shared by every subset
#   subsets/   foliage_max75 (51 stands), all_stands (73), and their z-shift children
#              foliage_max75_zshift and all_stands_zshift (+ one z-shifted copy of every tall
#              train/val footprint, 45 m shift sets, a probe set of the test stands)
# Which stands, splits and parameters a subset has is its spec, configs/datasets/v2/<subset>.yaml
# (in git, the authority; configs/generated/v2/*.yaml are fixed build records), the version's
# stage settings, upstream roots and scan setting are configs/datasets/v2.yaml.
#
# The base was preprocessed once from the upstream meshes and scans. The version contract does
# not allow rebuilding it (docs/DATA.md §4): names are immutable, a subset only adds new names
# (new z-shift copies), and adding stands is a version operation.
# So this driver builds what is new and verifies what exists, one subset after the other:
#   lifecycle built / frozen   dl-lidar-lai-subset verify (lists, index order, list sha256,
#                              probe, plan); nothing is written
#   lifecycle draft (new spec) dl-lidar-lai-subset build [--pack] [--out]: its lists from the
#                              rule and the pinned assignment; a z-shift child computes the
#                              z-shift copies the base does not hold yet into data/v2/
#                              (additive, no-clobber), then its subset folder and zarr stores
#
# Usage (in tmux, so that the run outlives the terminal)
# ------------------------------------------------------
#   cd <repo>
#   bash scripts/build_v2_datasets.sh --dry-run    # per subset: verify or build, writes nothing
#   tmux new -s v2data                             # detach: Ctrl-b d; re-attach: tmux attach -t v2data
#   bash scripts/build_v2_datasets.sh              # every subset of configs/datasets/v2.yaml
#   SUBSETS="foliage_max75_zshift" bash scripts/build_v2_datasets.sh
#   tail -f logs/v2_datasets/build_v2_latest.log   # follow from another terminal
#   bash scripts/build_v2_datasets.sh --smoke      # the same on a scratch data root
#
# Knobs (environment variables)
#   SUBSETS="..."     which subsets, in this order (default: the version spec's list, each base
#                     subset followed by its z-shift child: all_stands all_stands_zshift
#                     foliage_max75 foliage_max75_zshift)
#   ZSHIFT=1          0 = skip the z-shift subsets (those with 'extends')
#   PACK=1            a build also packs the zarr stores (--pack); 0: lists only
#   OUT=<abs dir>     a build writes the subset into OUT/<subset> (--out; a rehearsal; OUT must
#                     lie outside data/; OUT/<subset> must not exist)
#   PY=<python>       default: the dl_lidar_lai conda env interpreter
#   SMOKE_DATA_ROOT   --smoke: the scratch data root (default ${TMPDIR:-/tmp}/dl_lidar_lai_v2_smoke/
#                     data), exported as DL_LIDAR_LAI_DATA_ROOT; it must hold a scratch copy of v2
#                     (a few stands, copied, never hard-linked); the builders refuse REPO/data
#   SMOKE_SPECS_ROOT  --smoke: a scratch copy of configs/datasets matching that data root (default
#                     <SMOKE_DATA_ROOT>/../specs), exported as DL_LIDAR_LAI_SPECS_ROOT with
#                     DL_LIDAR_LAI_SMOKE=1 (the specs in git are never rewritten by a smoke run)
#   Refused when set: DATASETS (use SUBSETS), WAIT, WAIT_MIN,
#   SHIFT_SETS, PROBE_SHIFTS_FM75, PROBE_SHIFTS_ALL (subset spec parameters), WORKERS,
#   PACK_WORKERS, SMOKE_STANDS, SMOKE_ROOT
#
# Stop: Ctrl-C in the tmux pane, or kill <driver pid> (in the log's first lines). The running
# step's whole process group is stopped (SIGTERM, SIGKILL after 90 s). Re-run the same command
# to resume: the builder keeps its finished outputs.
#
# Logs: logs/v2_datasets/build_v2_<UTC>.log (+ build_v2_latest.log), never under data/; the
# builder logs to its default folder outside data/. Its version lock is data/v2/.lock.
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
for v in DATASETS WAIT WAIT_MIN SHIFT_SETS PROBE_SHIFTS_FM75 PROBE_SHIFTS_ALL WORKERS PACK_WORKERS \
         SMOKE_STANDS SMOKE_ROOT; do
  if [[ -n "${!v:-}" ]]; then
    echo "$v is not supported: the subsets and their parameters are" \
         "the specs configs/datasets/v2/<subset>.yaml (SUBSETS selects them); see --help" >&2
    exit 2
  fi
done

VERSION=v2
ZSHIFT="${ZSHIFT:-1}"
PACK="${PACK:-1}"
OUT="${OUT:-}"
SUBSETS="${SUBSETS:-}"
LOG_DIR="logs/v2_datasets"
[[ "$PACK" == 0 || "$PACK" == 1 ]] || { echo "PACK='$PACK': expected 0 or 1" >&2; exit 2; }
[[ "$ZSHIFT" == 0 || "$ZSHIFT" == 1 ]] || { echo "ZSHIFT='$ZSHIFT': expected 0 or 1" >&2; exit 2; }
if [[ -n "$OUT" ]]; then
  [[ "$OUT" == /* ]] || { echo "OUT must be an absolute path: $OUT" >&2; exit 2; }
  case "$(realpath -m "$OUT")/" in "$REPO"/data/*|"$REPO_REAL"/data/*)
    echo "OUT must be outside data/: $OUT" >&2; exit 2 ;; esac
fi
if (( SMOKE )); then
  SMOKE_DATA_ROOT="$(realpath -m "${SMOKE_DATA_ROOT:-${TMPDIR:-/tmp}/dl_lidar_lai_v2_smoke/data}")"
  case "$SMOKE_DATA_ROOT/" in "$REPO"/data/*|"$REPO_REAL"/data/*)
    echo "SMOKE_DATA_ROOT must be a scratch data root outside data/: $SMOKE_DATA_ROOT" >&2; exit 2 ;; esac
  [[ -d "$SMOKE_DATA_ROOT/$VERSION" ]] || {
    echo "SMOKE_DATA_ROOT=$SMOKE_DATA_ROOT holds no $VERSION/ (a scratch copy of a few stands of" \
         "data/$VERSION is made first, never hard links)" >&2; exit 2; }
  export DL_LIDAR_LAI_DATA_ROOT="$SMOKE_DATA_ROOT"
  # the specs of a scratch data root are a scratch copy too (never the specs in git), and the builders
  # see a smoke run (they refuse REPO/data and the real mount then)
  SMOKE_SPECS_ROOT="$(realpath -m "${SMOKE_SPECS_ROOT:-$(dirname "$SMOKE_DATA_ROOT")/specs}")"
  case "$SMOKE_SPECS_ROOT/" in "$REPO"/configs/datasets/*|"$REPO_REAL"/configs/datasets/*)
    echo "SMOKE_SPECS_ROOT must be a scratch copy of configs/datasets, not the specs in git: $SMOKE_SPECS_ROOT" >&2
    exit 2 ;; esac
  [[ -f "$SMOKE_SPECS_ROOT/$VERSION.yaml" ]] || {
    echo "SMOKE_SPECS_ROOT=$SMOKE_SPECS_ROOT holds no $VERSION.yaml (a scratch copy of configs/datasets" \
         "whose integrity matches the scratch data root)" >&2; exit 2; }
  export DL_LIDAR_LAI_SMOKE=1 DL_LIDAR_LAI_SPECS_ROOT="$SMOKE_SPECS_ROOT"
  LOG_DIR="$SMOKE_DATA_ROOT/../logs/v2_datasets"
fi

DEFAULT_PY="${CONDA_EXE:+${CONDA_EXE%/bin/conda}/envs/ml_lidar_lai/bin/python}"  # the conda env ml_lidar_lai

[[ -x "$DEFAULT_PY" ]] || DEFAULT_PY="${CONDA_EXE:+${CONDA_EXE%/bin/conda}/envs/dl_lidar_lai/bin/python}"  # or one named dl_lidar_lai
if [[ -z "${PY:-}" ]]; then
  if [[ -n "$DEFAULT_PY" && -x "$DEFAULT_PY" ]]; then PY="$DEFAULT_PY"; else PY="$(command -v python || true)"; fi
fi

ts()  { date +"%Y-%m-%d %H:%M:%S"; }
say() {
  local line; line="[$(ts)] $*"
  printf '%s\n' "$line" 2>/dev/null || { [[ -n "${LOG:-}" ]] && printf '%s\n' "$line" >>"$LOG"; }
}
hr()  { say "-------------------------------------------------------------------------------"; }
fmt() { printf '%dh%02dm' $(( $1 / 3600 )) $(( $1 % 3600 / 60 )); }

if [[ -z "$PY" ]] || ! "$PY" -c "import dl_lidar_lai" >/dev/null 2>&1; then
  say "FATAL: '${PY:-python}' cannot import dl_lidar_lai; run 'conda activate ml_lidar_lai' or set PY=..."
  exit 1
fi

# ---- the plan: per subset its lifecycle and whether it is a z-shift child (specs; reads only) ----
# one line per subset: "<subset> <lifecycle> <extends or -> <subset folder>"
PLAN_OUT="$("$PY" - "$VERSION" "$ZSHIFT" $SUBSETS 2>&1 <<'PYEOF'
import sys
from dl_lidar_lai.data import layout as L, specs as S
version, zshift, want = sys.argv[1], sys.argv[2] == "1", sys.argv[3:]
try:
    v = S.load_version(version)
    names = want or list(v["subsets"])
    specs = {n: S.load_subset(version, n, resolve=False) for n in names}
except (S.SpecError, L.LayoutError) as exc:
    sys.exit(f"spec: {exc}")
bad = [n for n in names if n not in v["subsets"]]
if bad:
    sys.exit(f"SUBSETS {bad}: not subsets of {version} ({', '.join(v['subsets'])})")
if not want:                       # each base subset before its z-shift child(ren), spec order otherwise
    order = [n for n in names if "extends" not in specs[n]]
    for n in [n for n in names if "extends" in specs[n]]:
        p = specs[n]["extends"]
        order.insert(order.index(p) + 1 + sum(1 for m in order if specs[m].get("extends") == p), n)
    names = order
for n in names:
    if "extends" in specs[n] and not zshift:
        continue
    print(n, specs[n]["lifecycle"], specs[n].get("extends", "-"), L.DatasetRef(version, n).subset_dir)
PYEOF
)" || { say "FATAL: $PLAN_OUT"; exit 1; }
mapfile -t PLAN <<<"$PLAN_OUT"
(( ${#PLAN[@]} )) && [[ -n "${PLAN[0]}" ]] || { say "FATAL: nothing selected (SUBSETS='$SUBSETS', ZSHIFT=$ZSHIFT)"; exit 2; }

cmd_of() {   # cmd_of <subset> <lifecycle>: CMD = the builder call for it
  CMD=("$PY" -m dl_lidar_lai.cli.subset)
  if [[ "$2" == draft ]]; then
    CMD+=(build --version "$VERSION" --subset "$1")
    (( PACK )) && CMD+=(--pack)
    [[ -n "$OUT" ]] && CMD+=(--out "$OUT/$1")
  else
    CMD+=(verify --version "$VERSION" --subset "$1")
  fi
}

# ---- dry run: the plan; writes nothing ----------------------------------------------------
if (( DRY_RUN )); then
  say "plan ($VERSION, data root ${DL_LIDAR_LAI_DATA_ROOT:-$REPO/data}):"
  rc_all=0
  for line in "${PLAN[@]}"; do
    read -r sub life ext dir <<<"$line"
    cmd_of "$sub" "$life"
    say "  $sub  [$life$( [[ "$ext" != - ]] && echo ", extends $ext")]  $dir"
    if [[ "$life" == draft ]]; then
      say "    \$ ${CMD[*]} --dry-run"
      "${CMD[@]}" --dry-run || rc_all=1
    else
      say "    \$ ${CMD[*]}   (verify: run by a real start, not by a dry run)"
    fi
  done
  exit "$rc_all"
fi

# ---- lock + logging --------------------------------------------------------------------
mkdir -p "$LOG_DIR"
LOCK="$LOG_DIR/.build.lock"
exec 9>"$LOCK"
if ! flock -n 9; then
  exec 9>&-
  echo "FATAL: another build_v2_datasets.sh is running (lock $LOCK)" >&2
  HOLDERS="$(fuser "$LOCK" 2>/dev/null | tr -s ' ' ',' | sed 's/^,//; s/,$//')"
  [[ -n "$HOLDERS" ]] && ps -o pid=,etime=,args= -p "$HOLDERS" 2>/dev/null | cut -c1-150 | sed 's/^/     /' >&2
  echo "   follow: tail -f $LOG_DIR/build_v2_latest.log" >&2
  exit 1
fi
LOG="$LOG_DIR/build_v2_$(date -u +%Y%m%dT%H%M%SZ).log"
ln -sfn "$(basename "$LOG")" "$LOG_DIR/build_v2_latest.log"
# The tee ignores INT / TERM / HUP so that Ctrl-C reaches the steps (and this driver's
# trap) without killing the logger first.
exec > >(trap '' INT TERM HUP; exec tee -a "$LOG") 2>&1
PIPE_LOST=0
on_pipe() {
  (( PIPE_LOST )) && return 0
  PIPE_LOST=1
  exec >>"$LOG" 2>&1
  say "note: the terminal logger is gone; logging straight into $LOG"
}
trap on_pipe PIPE

hr
say "build_v2_datasets.sh  (pid $$, host $(hostname))"
say "version:   $VERSION   subsets: $(for l in "${PLAN[@]}"; do printf '%s ' "${l%% *}"; done)  (pack: $PACK)$( (( SMOKE )) && printf '   SMOKE')"
say "data root: ${DL_LIDAR_LAI_DATA_ROOT:-$REPO/data}${OUT:+   out: $OUT}"
say "python:    $PY"
say "log:       $LOG"
say "follow:    tail -f $LOG_DIR/build_v2_latest.log"
say "stop:      Ctrl-C here, or: kill $$   (re-run the same command to resume)"
hr

# ---- steps in their own process group --------------------------------------------------
STEP_PGID=""; STOPPING=0; T0=$SECONDS
on_signal() {
  trap '' PIPE
  local pg="$STEP_PGID" i
  if (( STOPPING )); then
    [[ -n "$pg" ]] && kill -KILL -- "-$pg" 2>/dev/null
    say "received SIG$1 while stopping: process group ${pg:-none} killed"
    exit 130
  fi
  STOPPING=1
  [[ -n "$pg" ]] && kill -TERM -- "-$pg" 2>/dev/null
  { printf '\n'; } 2>/dev/null
  say "received SIG$1: stopping${pg:+ (process group $pg: SIGTERM sent)}"
  if [[ -n "$pg" ]]; then
    for (( i = 0; i < 90; i++ )); do kill -0 -- "-$pg" 2>/dev/null || break; sleep 1; done
    if kill -0 -- "-$pg" 2>/dev/null; then
      kill -KILL -- "-$pg" 2>/dev/null
      say "process group $pg still alive after 90 s: SIGKILL sent"
    fi
  fi
  say "STOPPED after $(fmt $(( SECONDS - T0 ))). Finished outputs are kept: re-run the same"
  say "command to resume. Log: $LOG"
  exit 130
}
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP

# run_step <subset> <label> <command...>: the command in its own process group; a failure
# stops the driver (finished work is kept, a re-run resumes)
run_step() {
  local ds="$1" label="$2" t0=$SECONDS rc
  shift 2
  say ">>> $ds: $label"
  say "    \$ $*"
  setsid "$@" </dev/null &
  STEP_PGID=$!
  wait "$STEP_PGID"
  rc=$?
  STEP_PGID=""
  if (( rc != 0 )); then
    hr
    say "FAILED: $ds $label (exit $rc) after $(fmt $(( SECONDS - t0 ))). Finished work is kept:"
    say "fix the cause and re-run the same command to resume. Log: $LOG"
    exit "$rc"
  fi
  say "<<< $ds: $label done in $(fmt $(( SECONDS - t0 )))"
}

# ---- the subsets ---------------------------------------------------------------------------
for line in "${PLAN[@]}"; do
  read -r sub life ext dir <<<"$line"
  cmd_of "$sub" "$life"
  if [[ "$life" == draft ]]; then
    [[ -n "$OUT" && -e "$OUT/$sub" ]] && { say "FATAL: $OUT/$sub exists (OUT/<subset> must be new)"; exit 1; }
    run_step "$sub" "build$( [[ "$ext" != - ]] && echo " (z-shift child of $ext)")$( (( PACK )) && echo ' + pack')" "${CMD[@]}"
  else
    run_step "$sub" "verify ($life)" "${CMD[@]}"
  fi
  hr
done
say "ALL DONE in $(fmt $(( SECONDS - T0 ))): $(for l in "${PLAN[@]}"; do printf '%s ' "${l%% *}"; done)"
for line in "${PLAN[@]}"; do
  read -r sub life ext dir <<<"$line"
  say "  $VERSION/$sub   ${OUT:+(built into $OUT/$sub if it was a draft) }$dir"
done
say "log: $LOG"
