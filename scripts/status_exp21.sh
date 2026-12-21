#!/usr/bin/env bash
# =============================================================================
# One-screen status of the exp21 queue (scripts/train_exp21.sh: the exp21, exp23 and exp22
# keys, the v2 datasets of the pulse10 re-scans), from any terminal.
#
# Read-only: it never takes the driver's lock, never signals anything and never
# writes a file, so it is safe to run while a queue is running, finished or failed.
#
# Shows
#   * whether a driver is running (lock holder / process), since when, its main log;
#     drivers queued behind it with WAIT=1 (blocked on the lock), with their ONLY
#   * the current step (stage, model, run) and its log
#   * training steps: epoch x/N, last train loss and validation MAE, best validation
#     MAE so far, seconds per epoch, ETA, and the progress bar of the running epoch
#   * other steps (eval, ECOSENSE, score, diag): time since the step started and the
#     last lines of its log
#   * finished steps of this queue (OK / FAIL with seconds, from _summary.log)
#   * GPU load and memory
#   * the all-series queue (scripts/train_v2.sh), if one ran: its current step and its
#     finished steps (each step is a driver start, shown below it as usual)
#
# Usage (from the repo root or anywhere):
#   bash scripts/status_exp21.sh              # print once
#   bash scripts/status_exp21.sh --watch      # refresh every 30 s; Ctrl-C ends only this view
#   bash scripts/status_exp21.sh --watch 10   # refresh every 10 s
#   LOG_DIR=<dir> bash scripts/status_exp21.sh   # another log folder (e.g. a smoke run)
# =============================================================================
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${LOG_DIR:-$REPO/runs/_logs/exp21}"
MAIN="$LOG_DIR/train_exp21_latest.log"
SUMMARY="$LOG_DIR/_summary.log"
LOCK="$LOG_DIR/.train_exp21.lock"
V2_MAIN="$LOG_DIR/train_v2_latest.log"   # scripts/train_v2.sh: the queue over all v2 series
V2_LOCK="$LOG_DIR/.train_v2.lock"        # holds that queue's pid

WATCH=0; EVERY=30
case "${1:-}" in
  -w|--watch) WATCH=1; [[ "${2:-}" =~ ^[0-9]+$ ]] && EVERY="$2" ;;
  -h|--help)  sed -n '2,/^# =====/p' "$0"; exit 0 ;;
  "") ;;
  *) echo "unknown option: $1 (use --watch [seconds] or --help)" >&2; exit 2 ;;
esac

has_word() { [[ " $2 " == *" $1 "* ]]; }      # has_word <word> <space-separated list>

# last non-empty segment of a log, splitting on newlines and carriage returns
# (progress bars rewrite one line with \r)
segments() { tr '\r' '\n' <"$1" 2>/dev/null | sed '/^[[:space:]]*$/d'; }

age() {  # age <epoch seconds> -> "1h02m" / "4m12s"
  local s=$(( $(date +%s) - $1 ))
  (( s < 0 )) && s=0
  if (( s >= 3600 )); then printf '%dh%02dm' $(( s / 3600 )) $(( s % 3600 / 60 ))
  else printf '%dm%02ds' $(( s / 60 )) $(( s % 60 )); fi
}

status_once() {
  printf '== exp21 status  %s  (%s)\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$LOG_DIR"
  # ---- the all-series queue (scripts/train_v2.sh), if one ran ---------------------
  if [[ -e "$V2_MAIN" ]]; then
    local v2_real v2_pid v2_step
    v2_real="$(readlink -f "$V2_MAIN")"
    v2_pid="$(head -c 20 "$V2_LOCK" 2>/dev/null | tr -dc '0-9')"
    v2_step="$(grep -E '\] v2 \| >>> step ' "$v2_real" | tail -n 1 | sed -E 's/^\[[^]]*\] v2 \| >>> //')"
    if [[ -n "$v2_pid" ]] && fuser "$V2_LOCK" 2>/dev/null | tr -s ' ' '\n' | grep -qx "$v2_pid"; then
      printf 'v2 queue: RUNNING (scripts/train_v2.sh, pid %s): %s\n' "$v2_pid" "${v2_step:-planning}"
    else
      printf 'v2 queue: not running (last: %s)\n' "${v2_real#$REPO/}"
    fi
    grep -E '\] v2 \| <<< step ' "$v2_real" | tail -n 8 | sed -E 's/^\[[^]]*\] v2 \| <<< /          /'
  fi
  if [[ ! -e "$MAIN" ]]; then
    echo "no queue log yet ($MAIN); start one with: bash scripts/train_exp21.sh"
    return 0
  fi
  local main_real; main_real="$(readlink -f "$MAIN")"

  # ---- driver ---------------------------------------------------------------
  local holders="" ino="" waiters="" wpids="" w pp p
  if [[ -e "$LOCK" ]]; then
    holders="$(fuser "$LOCK" 2>/dev/null | tr -s ' ' ' ' | sed 's/^ //')"
    # Drivers queued with WAIT=1 have the lock file open too, but their flock is blocked
    # ('->' lines of /proc/locks; the driver is the flock's parent): not the running queue.
    ino="$(stat -c %i "$LOCK" 2>/dev/null)"
    if [[ -n "$ino" && -r /proc/locks ]]; then
      for w in $(awk -v ino=":$ino" '$2 == "->" && substr($7, length($7) - length(ino) + 1) == ino {print $6}' /proc/locks); do
        pp="$(ps -o ppid= -p "$w" 2>/dev/null | tr -d ' ')"
        [[ -n "$pp" ]] || continue
        waiters+="$pp "; wpids+="$w $pp "
      done
    fi
    if [[ -n "$wpids" ]]; then
      holders="$(for p in $holders; do has_word "$p" "$wpids" || printf '%s ' "$p"; done | sed 's/ $//')"
    fi
  fi
  local started; started="$(grep -m1 -oE '^\[[0-9T:-]+Z\]' "$main_real" | tr -d '[]')"
  local started_local="?"
  [[ -n "$started" ]] && started_local="$(date -d "$(sed 's/T/ /; s/Z$/ UTC/' <<<"$started")" '+%Y-%m-%d %H:%M' 2>/dev/null || echo "$started")"
  if [[ -n "$holders" ]]; then
    local first="${holders%% *}" n_help
    n_help=$(( $(wc -w <<<"$holders") - 1 ))
    printf 'driver:   RUNNING (pid %s%s), queue started %s\n' "$first" \
      "$( (( n_help > 0 )) && printf ' + %d helper process(es)' "$n_help")" "$started_local"
  else
    printf 'driver:   not running (last queue started %s)\n' "$started_local"
  fi
  for w in $waiters; do
    local w_only w_et
    w_only="$(tr '\0' '\n' < "/proc/$w/environ" 2>/dev/null | sed -n 's/^ONLY=//p' | head -n 1)"
    w_et="$(ps -o etime= -p "$w" 2>/dev/null | tr -d ' ')"
    printf 'queued:   pid %s waits for the lock (WAIT=1, ONLY=%s) for %s; starts when the running queue ends\n' \
      "$w" "'${w_only}'" "${w_et:-?}"
  done
  printf 'main log: %s\n' "${main_real#$REPO/}"

  # ---- current / last step ----------------------------------------------------
  local step_line step_log
  step_line="$(grep -E '\] ### [a-z]+: ' "$main_real" | tail -n 1)"
  step_log="$(grep -E '\]     log: ' "$main_real" | tail -n 1 | sed -E 's/.*log: //')"
  if [[ -n "$step_line" ]]; then
    printf 'step:     %s\n' "$(sed -E 's/^\[[^]]*\] ### //' <<<"$step_line")"
  fi
  if [[ -n "$step_log" && -f "$REPO/$step_log" ]]; then
    local f="$REPO/$step_log"
    printf 'step log: %s\n' "$step_log"
    # when did this step start? run_cmd writes '===== <ts>  <cmd>' at its start
    local hdr t0
    hdr="$(grep -E '^===== [0-9T:-]+Z' "$f" | tail -n 1)"
    if [[ -n "$hdr" ]]; then
      t0="$(date -d "$(awk '{print $2}' <<<"$hdr" | sed 's/T/ /; s/Z$/ UTC/')" +%s 2>/dev/null)"
      [[ -n "$t0" ]] && printf 'running:  %s since this step started\n' "$(age "$t0")"
    fi
    local ep best bar
    ep="$(segments "$f" | grep -E 'epoch +[0-9]+/[0-9]+ \| train_loss=' | tail -n 1)"
    if [[ -n "$ep" ]]; then
      # training step: epoch summary, best checkpoint, live bar
      best="$(grep -oE 'new best val MAE=[0-9.]+' "$f" | tail -n 1 | sed 's/.*=//')"
      awk -v best="${best:-?}" '{
        match($0, /epoch +[0-9]+\/[0-9]+/);  e = substr($0, RSTART, RLENGTH); sub(/epoch +/, "", e)
        match($0, /train_loss=[0-9.]+/);     tl = substr($0, RSTART + 11, RLENGTH - 11)
        match($0, /val tot MAE=[0-9.]+/);    vm = substr($0, RSTART + 12, RLENGTH - 12)
        match($0, /\| [0-9.]+s \(avg5/);     sp = substr($0, RSTART + 2, RLENGTH - 8)
        match($0, /ETA [0-9hms]+/);          eta = substr($0, RSTART + 4, RLENGTH - 4)
        printf "training: epoch %s done | train loss %s | val MAE %s | best %s | %s/epoch | ETA %s\n", e, tl, vm, best, sp, eta
      }' <<<"$ep"
      bar="$(segments "$f" | tail -n 1)"
      [[ "$bar" == *"train:"* || "$bar" == *"val"*"%|"* ]] && printf 'now:      %s\n' "$(cut -c1-110 <<<"$bar")"
    else
      echo "last lines of the step log:"
      segments "$f" | tail -n 3 | cut -c1-150 | sed 's/^/          /'
    fi
  fi

  # ---- finished steps of this queue ---------------------------------------------
  if [[ -f "$SUMMARY" && -n "$started" ]]; then
    local done_lines
    done_lines="$(awk -v s="[$started]" 'index($0, s) == 1 { on = 1 } on' "$SUMMARY" | grep -E '\] (OK|FAIL) ')"
    if [[ -n "$done_lines" ]]; then
      echo "finished steps (this queue):"
      sed -E 's/^\[[0-9T:-]+Z\] /          /' <<<"$done_lines" | tail -n 12
    else
      echo "finished steps (this queue): none yet"
    fi
  fi

  # ---- GPUs ---------------------------------------------------------------------------
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "GPUs (index, load, memory used):"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null \
      | sed 's/^/          /'
  fi
}

if (( WATCH )); then
  trap 'echo; exit 0' INT
  while :; do
    clear
    status_once
    printf '\n(refresh every %s s; Ctrl-C ends this view only, the queue keeps running)\n' "$EVERY"
    sleep "$EVERY"
  done
else
  status_once
fi
