#!/usr/bin/env bash
# =============================================================================
# The v2 models of all three series in one queue: first every training (on the two
# TRAIN_GPUS), then every evaluation (on the one EVAL_GPU), so the second GPU is free for
# others while the long evaluations run.
#   series exp21  v2/foliage_max75_zshift  exp21 exp21b exp21d (main models),
#                                          exp21a exp21c exp21e exp21f exp21g (appendix),
#                                          exp23 exp23b exp23d (no return channels)
#   series exp22  v2/all_stands_zshift     exp22 exp22b exp22d (all stands)
#   (the z-shift subsets data/v2/subsets/<subset>/)
# (the models and run names: bash scripts/train_exp21.sh --help)
#
# Every step is a call of scripts/train_exp21.sh, the driver: it writes the configs, skips
# finished work, resumes an interrupted training from its last.pt, checks the global batch
# against the source run and logs every step. This script only orders the calls:
#   phase train   one call per key: the deep models first (DDP on TRAIN_GPUS, 2 x 32 = 64
#                 as in the source runs), then the Random Forests (CPU; they also score their
#                 synthetic test split)
#   phase eval    per series STAGES=eval (synthetic test split, probe set, summary), then
#                 per series STAGES="ecosense score diag" (ECOSENSE, scores, profile
#                 diagnostics), on EVAL_GPU only. None of them reads the network share
#                 (the reference CSVs are in data/validation/ecosense/reference/), so the
#                 queue does not wait for a Kerberos ticket before them.
# It plans first (a dry run of the driver per series) and prints what it will train and
# evaluate, with the time estimate; finished trainings and evaluations are not repeated.
#
# Selection
#   without ONLY: every key, in the default order
#       exp23d exp23 exp23b  exp22d exp22 exp22b  exp21d exp21 exp21b  exp21a exp21c exp21e exp21f exp21g
#     so the default start does exactly what is still missing
#   ONLY="exp23 exp22d"   these keys; their order is the order of the trainings (deep models
#                         first, then the forests) and of the series in the eval phase
#   SKIP="exp21c"         leave keys out
#   PHASES=train          trainings only;  PHASES=eval: evaluations only (of trained models)
#
# Usage (in tmux, so that the run outlives the terminal)
# ------------------------------------------------------
#   cd <repo>
#   bash scripts/train_v2.sh --dry-run               # the plan and the time estimate
#   tmux new -s v2                                   # detach: Ctrl-b d; back: tmux attach -t v2
#   bash scripts/train_v2.sh                         # everything that is missing
#   ONLY="exp23 exp22" bash scripts/train_v2.sh      # two keys: train both, then evaluate both
#   PHASES=eval ONLY=exp23 bash scripts/train_v2.sh  # evaluate the trained exp23 only
#   bash scripts/status_exp21.sh [--watch]           # status: this queue and the running step
#   tail -f runs/_logs/exp21/train_v2_latest.log     # this queue's own log
# Re-run the same command after an interruption: it continues where it stopped.
#
# Stop: Ctrl-C once in the pane, or kill <pid of this script>: the running driver gets
# SIGTERM and stops its step (SIGKILL after 60 s); no further step starts. A second
# Ctrl-C kills the step at once.
#
# Knobs (environment)
#   TRAIN_GPUS=2,3       the training GPUs (as many as the source runs: 2)
#   EVAL_GPU=2           the evaluation GPU
#   ONLY, SKIP, PHASES   above (PHASES="train eval"; the trainings always come first)
#   EVAL_STAGES="eval ecosense score diag"   the driver stages of the eval phase
#   FORCE=1              retrain and re-evaluate the selected keys (needs ONLY)
#   KRB_WAIT=1           wait for a Kerberos ticket before a step flagged krb=1 in STEPS (no
#                        step is flagged) (0: start it anyway); KRB_NOTE_MIN=30: a note while waiting;
#                        KRB_PROBE: a file on the network share read as the test (default: none,
#                        the ticket alone)
#   WAIT=1               queue behind another scripts/train_v2.sh (its lock); the driver
#                        calls always queue behind a scripts/train_exp21.sh started by hand
#   STOP_ON_ERROR=1      stop at the first failure (default: go on, report at the end)
#   VERBOSE=1            also print the driver's full dry-run plans
#   passed to the driver: QUIET, ALLOW_WORLD_MISMATCH, ECO_RF_THREADS, PROFILE_RF_LANES,
#   DIAG_WORKERS, WAIT_NOTE_MIN, ECOSENSE_CONFIG, PY (not DATA_SUBSET, EVAL_OUT or the smoke
#   knobs: each series trains its registered runs on its own subset; a refusal of the driver
#   (an existing output it never replaces by default) is a problem of the plan)
#
# Logs: runs/_logs/exp21/train_v2_<time>.log (+ train_v2_latest.log): the plan, every step
# with its result and time. The driver calls write their train_exp21_<time>.log and the
# step logs next to it. Lock: runs/_logs/exp21/.train_v2.lock (one queue at a time).
# =============================================================================
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

DRY_RUN="${DRY_RUN:-0}"
for a in "$@"; do
  case "$a" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,/^# =====/p' "${BASH_SOURCE[0]}" | sed -e 's/^# \{0,1\}//' -e '/^=====/d'; exit 0 ;;
    *) echo "unknown argument: $a (expected --dry-run or --help)" >&2; exit 2 ;;
  esac
done

DRIVER="${V2_DRIVER:-scripts/train_exp21.sh}"   # tests only: a stand-in for the driver
LOG_DIR="${V2_LOG_DIR:-runs/_logs/exp21}"       # the driver's log folder
export TRAIN_GPUS="${TRAIN_GPUS:-2,3}"
export EVAL_GPU="${EVAL_GPU:-2}"
PHASES="${PHASES:-train eval}"
EVAL_STAGES="${EVAL_STAGES:-eval ecosense score diag}"
ONLY="${ONLY:-}"
SKIP="${SKIP:-}"
FORCE="${FORCE:-0}"
KRB_WAIT="${KRB_WAIT:-1}"
KRB_NOTE_MIN="${KRB_NOTE_MIN:-30}"
KRB_PROBE="${KRB_PROBE-}"
WAIT="${WAIT:-0}"
STOP_ON_ERROR="${STOP_ON_ERROR:-0}"
VERBOSE="${VERBOSE:-0}"
export FORCE STOP_ON_ERROR
unset ZSHIFT_ROOT SMOKE DATA_SUBSET EVAL_OUT SMOKE_DATA_ROOT   # each series' own subset; never a smoke run

KEYS_EXP21="exp21 exp21b exp21d exp21a exp21c exp21e exp21f exp21g exp23 exp23b exp23d"
KEYS_EXP22="exp22 exp22b exp22d"
DEFAULT_ORDER="exp23d exp23 exp23b exp22d exp22 exp22b exp21d exp21 exp21b exp21a exp21c exp21e exp21f exp21g"
declare -A MODEL_OF=([exp21]="PointNet++" [exp21b]="Random Forest" [exp21d]="Feature-MLP"
  [exp21a]="PointNet" [exp21c]="KPConv" [exp21e]="Fusion-A" [exp21f]="Fusion-B" [exp21g]="Fusion-C"
  [exp23]="PointNet++, no returns" [exp23b]="Random Forest, no returns" [exp23d]="Feature-MLP, no returns"
  [exp22]="PointNet++, all stands" [exp22b]="Random Forest, all stands" [exp22d]="Feature-MLP, all stands")

# ---- helpers -------------------------------------------------------------------
ts()        { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
V2_LOG=""   # this queue's log (real starts only)
say()       { local line="[$(ts)] v2 | $*"; printf '%s\n' "$line"; [[ -z "$V2_LOG" ]] || printf '%s\n' "$line" >>"$V2_LOG"; }
hr()        { say "-------------------------------------------------------------------------"; }
in_list()   { local x="$1" l="$2" p; for p in $l; do [[ "$x" == "$p" ]] && return 0; done; return 1; }
series_of() { case "$1" in exp22*) echo exp22 ;; *) echo exp21 ;; esac; }
is_forest() { [[ "$1" == *b ]]; }
fmt_min() {   # fmt_min <lo> <hi>: "~5 min", "~1.2-2.2 h" (as the driver)
  local lo="$1" hi="$2"
  if (( hi < 90 )); then
    (( lo == hi )) && echo "~${lo} min" || echo "~${lo}-${hi} min"
  else
    local a b; a="$(awk -v m="$lo" 'BEGIN{printf "%.1f", m/60}')"; b="$(awk -v m="$hi" 'BEGIN{printf "%.1f", m/60}')"
    [[ "$a" == "$b" ]] && echo "~${a} h" || echo "~${a}-${b} h"
  fi
}
fmt_s()     { local s="$1"; if (( s >= 3600 )); then printf '%dh%02dm' $(( s / 3600 )) $(( s % 3600 / 60 )); else printf '%dm%02ds' $(( s / 60 )) $(( s % 60 )); fi; }
at_min()    { date -d "+$1 min" '+%a %H:%M'; }                       # local clock time in <n> min
at_range()  { local a b; a="$(at_min "$1")"; b="$(at_min "$2")"; [[ "$a" == "$b" ]] && echo "$a" || echo "$a .. $b"; }
text_min() {  # text_min "~8.1 h" | "~32 min" | "~1.2-2.2 h" -> "<lo> <hi>" minutes (the driver's estimate text)
  awk -v t="$1" 'BEGIN { gsub(/~/, "", t); split(t, p, " "); m = (p[2] == "h") ? 60 : 1
                         k = split(p[1], r, "-"); hi = (k > 1) ? r[2] : r[1]
                         printf "%d %d\n", r[1] * m + 0.5, hi * m + 0.5 }'
}

# ---- selection --------------------------------------------------------------------
for k in $ONLY $SKIP; do
  in_list "$k" "$KEYS_EXP21 $KEYS_EXP22" || { echo "unknown key '$k' (keys: $DEFAULT_ORDER)" >&2; exit 2; }
done
SEL=()
for k in ${ONLY:-$DEFAULT_ORDER}; do
  in_list "$k" "$SKIP" || in_list "$k" "${SEL[*]:-}" || SEL+=("$k")
done
(( ${#SEL[@]} )) || { echo "nothing selected (ONLY='$ONLY' SKIP='$SKIP')" >&2; exit 2; }
DO_TRAIN=0; DO_EVAL=0
for p in $PHASES; do
  case "$p" in train) DO_TRAIN=1 ;; eval) DO_EVAL=1 ;;
    *) echo "unknown phase '$p' (train eval)" >&2; exit 2 ;; esac
done
(( DO_TRAIN || DO_EVAL )) || { echo "PHASES='$PHASES': nothing to do (train eval)" >&2; exit 2; }
STAGES_A=""; STAGES_B=""   # A: the GPU evaluations; B: ECOSENSE, scores, diagnostics (in the driver's order)
for s in $EVAL_STAGES; do
  case "$s" in eval|ecosense|score|diag) ;;
    *) echo "unknown eval stage '$s' (eval ecosense score diag)" >&2; exit 2 ;; esac
done
in_list eval "$EVAL_STAGES" && STAGES_A="eval"
for s in ecosense score diag; do in_list "$s" "$EVAL_STAGES" && STAGES_B+="$s "; done
STAGES_B="${STAGES_B% }"
if [[ "$FORCE" == 1 && -z "$ONLY" ]]; then
  echo "FORCE=1 retrains and re-evaluates: name the keys with ONLY" >&2; exit 2
fi
[[ "$KRB_NOTE_MIN" =~ ^[1-9][0-9]*$ ]] || { echo "KRB_NOTE_MIN='$KRB_NOTE_MIN': expected minutes" >&2; exit 2; }
[[ -f "$DRIVER" ]] || { echo "driver not found: $DRIVER" >&2; exit 2; }

TRAIN_ORDER=()                          # the deep models in selection order, then the forests
for k in "${SEL[@]}"; do is_forest "$k" || TRAIN_ORDER+=("$k"); done
for k in "${SEL[@]}"; do is_forest "$k" && TRAIN_ORDER+=("$k"); done
SERIES_ORDER=()
for k in "${SEL[@]}"; do s="$(series_of "$k")"; in_list "$s" "${SERIES_ORDER[*]:-}" || SERIES_ORDER+=("$s"); done
keys_of() { local k out=""; for k in "${SEL[@]}"; do [[ "$(series_of "$k")" == "$1" ]] && out+="$k "; done; echo "${out% }"; }

# ---- signals ---------------------------------------------------------------------
# The driver runs in the background (`wait` returns at once on a signal): bash starts it
# with SIGINT ignored, so the terminal's Ctrl-C reaches only this script, which passes it
# on as SIGTERM (the driver then stops its step, SIGKILL after 60 s). A second signal is
# passed on as well: the driver then kills the step at once.
DRIVER_PID=""; STOP=0; INTERRUPTED=0
on_signal() {
  INTERRUPTED=1
  if (( STOP )); then
    [[ -n "$DRIVER_PID" ]] && kill -TERM "$DRIVER_PID" 2>/dev/null \
      && say "received SIG$1 again: the driver kills its step now"
    return 0
  fi
  STOP=1
  if [[ -n "$DRIVER_PID" ]]; then
    say "received SIG$1: stopping the running driver (pid $DRIVER_PID, SIGTERM; it stops its step); no further step starts"
    kill -TERM "$DRIVER_PID" 2>/dev/null
  else
    say "received SIG$1: stopping; no further step starts"
  fi
}
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP
TMP="$(mktemp -d "${TMPDIR:-/tmp}/train_v2.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

# ---- Kerberos (only for a step with krb=1 in STEPS; no step is flagged) ------------
krb_ok() {
  if command -v klist >/dev/null 2>&1; then klist -s 2>/dev/null || return 1; fi
  [[ -z "$KRB_PROBE" ]] || timeout 60 head -c 1 "$KRB_PROBE" >/dev/null 2>&1
}
krb_until() { klist 2>/dev/null | awk '/renew until/ { print $3, $4; exit }'; }
krb_wait() {   # krb_wait <step> <its estimate, max minutes>
  local u ue w0 next sp
  if ! krb_ok; then
    say "$1 reads the network share: no valid Kerberos ticket${KRB_PROBE:+ (or $KRB_PROBE not readable)}"
    say "   run in any terminal:  kinit"
    if [[ "$KRB_WAIT" != 1 ]]; then say "   KRB_WAIT=0: starting anyway (the step fails without it)"; return 0; fi
    say "   KRB_WAIT=1: waiting for it (a note every $KRB_NOTE_MIN min; Ctrl-C stops the queue)"
    w0=$SECONDS; next=$(( KRB_NOTE_MIN * 60 ))
    while ! krb_ok; do
      sleep 60 & sp=$!; wait "$sp"; kill "$sp" 2>/dev/null
      (( STOP )) && return 1
      if (( SECONDS - w0 >= next )); then
        say "   still waiting for a Kerberos ticket: $(( (SECONDS - w0) / 60 )) min"; next=$(( next + KRB_NOTE_MIN * 60 ))
      fi
    done
    say "Kerberos ticket found after $(( (SECONDS - w0) / 60 )) min: continuing"
  fi
  u="$(krb_until)"
  [[ -n "$u" ]] || return 0
  say "Kerberos: ticket valid, renewable until $u"
  ue="$(date -d "$u" +%s 2>/dev/null)"
  if [[ -n "$ue" ]] && (( ue < $(date +%s) + $2 * 60 )); then
    say "   WARNING: this step may run until ~$(at_min "$2"), longer than the ticket can be renewed:"
    say "   run kinit before $u (without a ticket the step fails; a re-run redoes what is missing)"
  fi
}

# ---- lock + log (real starts) ----------------------------------------------------------
T_START=$SECONDS
if (( ! DRY_RUN )); then
  mkdir -p "$LOG_DIR"
  LOCK="$LOG_DIR/.train_v2.lock"
  exec 8>>"$LOCK"                        # append: opening must not erase the holder's pid
  exec 7<"$LOCK"
  if ! flock -n 8; then
    if [[ "$WAIT" != 1 ]]; then
      echo "another scripts/train_v2.sh is running (pid $(head -c 20 <&7), lock $LOCK)." >&2
      echo "Queue behind it with WAIT=1, or follow it: bash scripts/status_exp21.sh" >&2
      exit 1
    fi
    echo "[$(ts)] v2 | another scripts/train_v2.sh is running (pid $(head -c 20 <&7)): WAIT=1, waiting for it"
    until flock -w 60 8; do (( STOP )) && exit 130; done
    T_START=$SECONDS
  fi
  exec 7<&-
  echo "$$" >"$LOCK"                     # the holder's pid (the lock is on the open file, not its content)
  V2_LOG="$LOG_DIR/train_v2_$(date -u +%Y%m%dT%H%M%SZ).log"
  ln -sfn "$(basename "$V2_LOG")" "$LOG_DIR/train_v2_latest.log"
fi

hr
say "train_v2.sh  (pid $$)$( (( DRY_RUN )) && echo '  DRY RUN: nothing is executed')"
say "selected:    ${SEL[*]}  (ONLY='$ONLY' SKIP='$SKIP')"
say "phases:      $PHASES   (eval stages: $EVAL_STAGES)"
say "GPUs:        training $TRAIN_GPUS, evaluation $EVAL_GPU   force: $FORCE   stop_on_error: $STOP_ON_ERROR"
[[ -n "$V2_LOG" ]] && say "log:         $V2_LOG"
(( DRY_RUN )) || say "stop:        Ctrl-C here, or: kill $$   (re-run the same command to continue)"

# ---- plan: the driver's dry run per series -------------------------------------------
plan_driver() {   # plan_driver <out file> <stages> <keys>
  env STAGES="$2" ONLY="$3" SKIP="" WAIT=1 DRY_RUN=1 bash "$DRIVER" --dry-run >"$1" 2>&1 8>&- </dev/null
  (( VERBOSE )) && sed 's/^/      | /' "$1"
  return 0
}
plan_est()      { sed -n 's/.*estimate_minutes: \([0-9]*\) \([0-9]*\).*/\1 \2/p' "$1" | tail -n 1; }
plan_trains()   {   # "<key> <estimate text> [<epochs done> <epochs>]" per planned training
  awk '/### train: / { s = $0; sub(/.*### train: /, "", s); split(s, b, " "); cur = b[1]; next }
       cur != "" && /resuming from .*\(epoch [0-9]+ of [0-9]+ done\)/ {
         r = $0; sub(/.*\(epoch /, "", r); split(r, q, " "); ep[cur] = q[1]; tot[cur] = q[3]; next }
       /  estimate: / && cur != "" { e = $0; sub(/.*  estimate: /, "", e); est[cur] = e; cur = ""; next }
       /### train:[^ ]+ planned/ { s = $0; sub(/.*### train:/, "", s); sub(/ planned.*/, "", s)
                                   print s "\t" ((s in est) ? est[s] : "?") "\t" ep[s] "\t" tot[s] }' "$1"
}
plan_evals()    { sed -nE 's/.*### eval:([a-z0-9]+) planned.*/\1/p' "$1" | grep -vx probe | tr '\n' ' '; }
plan_ecos()     { sed -nE 's/.*\]   ([a-z0-9]+) ECOSENSE \(deciduous pipeline.*/\1/p' "$1" | tr '\n' ' '; }
plan_problems() {   # what a real start of the driver would stop on
  grep -E "a real start stops here|is not built \(or not completely\)|   missing: |FATAL|no usable GPU|DIFFERS|!! refused: " "$1" \
    | sed -E 's/^\[[^]]*\] //'
}

hr
say "planning: a dry run of the driver per series and phase ..."
declare -A TR_TEXT=() TR_LO=() TR_HI=() TR_RESUME=()
STEPS=()          # "<label>|<stages>|<keys>|<lo>|<hi>|<needs kerberos 0/1>|<what>"
PROBLEMS=()
SKIPPED_TRAIN=()
add_problems() { local x; while IFS= read -r x; do [[ -n "$x" ]] && PROBLEMS+=("$2: $x"); done < <(plan_problems "$1"); }
if (( DO_TRAIN )); then
  for s in "${SERIES_ORDER[@]}"; do
    f="$TMP/plan_train_$s.log"; plan_driver "$f" train "$(keys_of "$s")"
    (( STOP )) && exit 130
    add_problems "$f" "train, series $s"
    while IFS=$'\t' read -r k e ep tot; do
      [[ -n "$k" ]] || continue
      TR_TEXT[$k]="$e"; read -r lo hi < <(text_min "$e")
      if [[ "$ep" =~ ^[0-9]+$ && "$tot" =~ ^[1-9][0-9]*$ ]] && (( ep < tot )); then
        # an interrupted training resumes from its last.pt: only the remaining epochs
        lo=$(( lo * (tot - ep) / tot )); hi=$(( hi * (tot - ep) / tot ))
        TR_RESUME[$k]="resumes at epoch $(( ep + 1 )) of $tot"
      fi
      TR_LO[$k]=$lo; TR_HI[$k]=$hi
    done < <(plan_trains "$f")
  done
  for k in "${TRAIN_ORDER[@]}"; do
    if [[ -n "${TR_TEXT[$k]:-}" ]]; then
      if is_forest "$k"; then what="CPU"; else what="GPUs $TRAIN_GPUS"; fi
      STEPS+=("train $k|train|$k|${TR_LO[$k]}|${TR_HI[$k]}|0|${MODEL_OF[$k]} ($what${TR_RESUME[$k]:+; ${TR_RESUME[$k]}})")
    else SKIPPED_TRAIN+=("$k"); fi
  done
fi
N_TRAIN_STEPS=${#STEPS[@]}
if (( DO_EVAL )); then
  if [[ -n "$STAGES_A" ]]; then
    for s in "${SERIES_ORDER[@]}"; do
      f="$TMP/plan_eval_$s.log"; plan_driver "$f" "$STAGES_A" "$(keys_of "$s")"
      (( STOP )) && exit 130
      add_problems "$f" "eval, series $s"
      read -r lo hi < <(plan_est "$f"); ev="$(plan_evals "$f")"
      STEPS+=("eval series $s|$STAGES_A|$(keys_of "$s")|${lo:-0}|${hi:-0}|0|synthetic test: ${ev:-none due}; probe set; summary")
    done
  fi
  if [[ -n "$STAGES_B" ]]; then
    for s in "${SERIES_ORDER[@]}"; do
      f="$TMP/plan_eco_$s.log"; plan_driver "$f" "$STAGES_B" "$(keys_of "$s")"
      (( STOP )) && exit 130
      add_problems "$f" "${STAGES_B// /+}, series $s"
      read -r lo hi < <(plan_est "$f"); ec="$(plan_ecos "$f")"
      what="${STAGES_B// / + }"
      in_list ecosense "$STAGES_B" && what="${what/ecosense/ECOSENSE of ${ec:-none due}}"
      STEPS+=("${STAGES_B// /+} series $s|$STAGES_B|$(keys_of "$s")|${lo:-0}|${hi:-0}|0|$what")
    done
  fi
fi
N_STEPS=${#STEPS[@]}

# ---- the plan ----------------------------------------------------------------------------
hr
CUM_LO=0; CUM_HI=0; TR_LO_SUM=0; TR_HI_SUM=0; KRB_FROM=""
say "plan (times: estimates of the driver; clock times if it started now)"
(( DO_TRAIN )) && say "  phase train, GPUs $TRAIN_GPUS:"
for i in "${!STEPS[@]}"; do
  IFS='|' read -r label stages keys lo hi krb what <<<"${STEPS[$i]}"
  if (( i == N_TRAIN_STEPS )); then
    say "  phase eval, GPU $EVAL_GPU only$( (( N_TRAIN_STEPS )) && echo " (the other training GPU is free from ~$(at_range "$TR_LO_SUM" "$TR_HI_SUM"))"):"
  fi
  (( krb )) && [[ -z "$KRB_FROM" ]] && KRB_FROM="$(at_min "$CUM_LO")"
  CUM_LO=$(( CUM_LO + lo )); CUM_HI=$(( CUM_HI + hi ))
  (( i < N_TRAIN_STEPS )) && { TR_LO_SUM=$CUM_LO; TR_HI_SUM=$CUM_HI; }
  say "$(printf '  %3d  %-36s %-12s until ~%s' $(( i + 1 )) "$label" "$(fmt_min "$lo" "$hi")" "$(at_range "$CUM_LO" "$CUM_HI")")"
  say "       $what$( (( krb )) && echo '   [reads the network share: Kerberos]')"
done
if (( N_TRAIN_STEPS == 0 && DO_TRAIN )); then say "    nothing to train"; fi
(( ${#SKIPPED_TRAIN[@]} )) && say "  already trained (not repeated): ${SKIPPED_TRAIN[*]}"
(( N_STEPS == N_TRAIN_STEPS && DO_EVAL )) && say "  phase eval: no stage selected (EVAL_STAGES='$EVAL_STAGES')"
if (( N_STEPS )); then
  if (( N_TRAIN_STEPS && N_STEPS > N_TRAIN_STEPS )); then
    say "  estimate: trainings $(fmt_min "$TR_LO_SUM" "$TR_HI_SUM"), then evaluations $(fmt_min $(( CUM_LO - TR_LO_SUM )) $(( CUM_HI - TR_HI_SUM ))): $(fmt_min "$CUM_LO" "$CUM_HI") in all, done ~$(at_range "$CUM_LO" "$CUM_HI")"
  else
    say "  estimate: $(fmt_min "$CUM_LO" "$CUM_HI") in all, done ~$(at_range "$CUM_LO" "$CUM_HI")"
  fi
  [[ -n "$KRB_FROM" ]] && say "  Kerberos (network share) needed from ~$KRB_FROM to the end: a password kinit lasts 24 h; the queue waits for one if needed"
fi
if (( ${#PROBLEMS[@]} )); then
  hr
  say "the driver's dry runs found problems (a real start of these steps would stop):"
  for x in "${PROBLEMS[@]}"; do say "   ! $x"; done
fi
hr
if (( DRY_RUN )); then
  say "dry run: nothing executed$( (( VERBOSE )) || echo '; VERBOSE=1 prints the driver plans')"
  exit 0
fi
if (( ${#PROBLEMS[@]} )); then say "not started: solve the problems above first"; exit 1; fi
(( N_STEPS )) || { say "nothing to do"; exit 0; }

# ---- run ------------------------------------------------------------------------------
RES=(); N_FAIL=0
run_step() {   # run_step <no> <label> <stages> <keys>: one driver call (interruptible)
  local no="$1" label="$2" stages="$3" keys="$4" t0=$SECONDS rc
  hr
  say ">>> step $no/$N_STEPS: $label  (STAGES='$stages' ONLY='$keys')"
  env STAGES="$stages" ONLY="$keys" SKIP="" WAIT=1 DRY_RUN=0 bash "$DRIVER" 8>&- &
  DRIVER_PID=$!
  while :; do                     # a signal ends `wait` early: wait again for the driver's exit
    INTERRUPTED=0
    wait "$DRIVER_PID"; rc=$?
    (( INTERRUPTED )) || break
  done
  DRIVER_PID=""
  local el=$(( SECONDS - t0 ))
  if (( rc == 0 )); then
    say "<<< step $no/$N_STEPS: $label OK ($(fmt_s "$el"))"; RES+=("OK    $label ($(fmt_s "$el"))")
  elif (( rc == 130 )); then      # the driver was stopped (Ctrl-C here, or kill <driver pid>)
    STOP=1
    say "<<< step $no/$N_STEPS: $label STOPPED ($(fmt_s "$el"))"; RES+=("STOP  $label ($(fmt_s "$el"))")
  else
    say "<<< step $no/$N_STEPS: $label FAILED (exit $rc, $(fmt_s "$el"); see $LOG_DIR/_summary.log)"
    RES+=("FAIL  $label (exit $rc, $(fmt_s "$el"))"); N_FAIL=$(( N_FAIL + 1 ))
  fi
  return "$rc"
}
for i in "${!STEPS[@]}"; do
  (( STOP )) && break
  IFS='|' read -r label stages keys lo hi krb what <<<"${STEPS[$i]}"
  if (( i == N_TRAIN_STEPS && N_TRAIN_STEPS )); then
    hr; say "phase eval: GPU $EVAL_GPU only from now on (the trainings are done)"
  fi
  if (( krb )); then krb_wait "step $(( i + 1 )) ($label)" "$hi" || break; fi
  run_step $(( i + 1 )) "$label" "$stages" "$keys" \
    || { [[ "$STOP_ON_ERROR" == 1 ]] && { say "STOP_ON_ERROR=1: not starting further steps"; break; }; }
done

# ---- report ----------------------------------------------------------------------------
hr
say "finished in $(fmt_s $(( SECONDS - T_START )))$( (( STOP )) && echo ' (stopped)')"
for x in "${RES[@]}"; do say "   $x"; done
(( ${#RES[@]} < N_STEPS )) && say "   not started: $(( N_STEPS - ${#RES[@]} )) step(s) (re-run the same command to continue)"
say "results: runs/summary/exp21/ (exp21, exp23) and runs/summary/exp22/; logs: $LOG_DIR/"
hr
(( STOP )) && exit 130
(( N_FAIL == 0 ))
