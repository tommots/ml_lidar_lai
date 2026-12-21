#!/usr/bin/env bash
# =============================================================================================
# ECOSENSE view-cone experiment: every ECOSENSE result of the paper again, with the learned
# models evaluated inside the hemispherical photo's 20 deg view cone instead of the 10.9 m
# canopy cylinder. One command, five stages, resumable, meant to run in the background.
#
#   stage 1  inference   scripts/run_ecosense_profile_inference.py
#                        per-sample 25-bin profiles of the learned models (tiers 1-3: 14
#                        models) for all 24 traps x 38 flights -> runs/ecosense_profiles/
#                        GPU lanes for the deep models, CPU lanes for the Random Forests;
#                        models with a done.json are skipped
#   stage 2  cone        scripts/make_ecosense_cone_predictions.py
#                        one LAI per (trap, date) for the main cone (cone20_cam1.0), five
#                        sensitivity cones, the main cone with the Random Forest's other
#                        profile mode (cone20_cam1.0_rfraw; with --rf-profile raw:
#                        cone20_cam1.0_rfscaled) and the recomputed cylinder
#                        -> <root>/cone_predictions/
#   stage 3  scoring     scripts/make_table_trap_groups.py --pld-dir, once per cone variant
#                        -> <root>/ (main) and <root>/sensitivity/<variant>/
#   stage 4  paper       the paper's ECOSENSE figures and tables for the main cone variant
#                        -> <root>/paper/ (a scatter figure whose cone values exceed the
#                        paper's 0-21 LAI scale gets a wider scale; 4_paper.log says so)
#   stage 5  comparison  scripts/make_table_cone_vs_cylinder.py: cylinder vs cone side by
#                        side, and whether stages 1-2 reproduced the paper's predictions
#                        (reads the stage-1 verify.json files) -> <root>/comparison/
#   <root> = runs/summary/exp14_17/trap_groups_cone (--root). The paper's folders
#   (runs/summary/exp14_17/trap_groups/, the run bundles) are only read, never written.
#
# START (from the repo root; detached, survives logging out)
#   cd <repo>
#   bash scripts/run_ecosense_cone_experiment.sh --dry-run --gpus 2 3      # preview, runs nothing
#   mkdir -p runs/summary/exp14_17/trap_groups_cone/_logs
#   nohup bash scripts/run_ecosense_cone_experiment.sh --gpus 2 3 \
#       > runs/summary/exp14_17/trap_groups_cone/_logs/orchestrator.log 2>&1 &
#   Without --gpus, stage 1 uses its own default: a single GPU named in CUDA_VISIBLE_DEVICES,
#   else physical GPU 2 (a list such as 0,1,2,3 is ignored).
#
# WATCH
#   tail -f runs/summary/exp14_17/trap_groups_cone/_logs/orchestrator.log  # stage start/end
#   tail -f runs/summary/exp14_17/trap_groups_cone/_logs/1_inference.log   # stage-1 queue,
#                                                       status line every 15 min
#   tail -f runs/ecosense_profiles/_logs/<key>.log      # one model, e.g. exp16c
#   ls runs/ecosense_profiles/*/done.json | wc -l        # finished models (14 with tiers 1-3)
#   nvidia-smi
#   Every stage logs to <root>/_logs/<n>_<stage>.log, with start and end time stamps.
#
# STOP (stops the running stage too: stage 1 ends its running jobs within ~30 s)
#   pkill -TERM -f '^bash scripts/run_ecosense_cone_experiment[.]sh'
#   or: kill $(cat runs/summary/exp14_17/trap_groups_cone/_logs/orchestrator.pid)
#   The pattern is anchored at the start of the command line: it matches the bash process
#   started as above and nothing else, not an editor or pager that has this file open and not
#   a shell whose command text merely mentions it. Started any other way, use the pid file.
#   Never kill -9 the orchestrator: its stage would keep running; if it happened, stop stage 1
#   with kill $(cat runs/ecosense_profiles/_logs/queue.pid).
# RESUME: start the same command again. Stage 1 skips finished models and redoes interrupted
#   ones; stages 2-5 take minutes and simply run again. Only stages 2-5:  --stages post
# EDITING this file while it runs is safe: the run has read the whole file before it starts
#   (all code is in main(), called from the last line); an edit applies to the next start.
#
# TIME AND RESOURCES (estimate; --dry-run prints it for the chosen tiers, GPUs and RF lanes)
#   Measured in the 9-trap run for the 9 mixed/coniferous traps (37,278 samples per model, RTX A6000,
#   24 dataloader workers, Random Forests 1 thread), x 2.667 for all 24 traps (99,408):
#     point networks (exp16 exp16c exp16e exp16f exp16g exp17 exp14)  39-40 min each, GPU
#     PointNet exp16a 5 min, Feature-MLPs exp16d exp17d exp14d 2-3 min each, GPU
#     Random Forests exp17b / exp16b / exp14b  110 / ~120 / 132 min each, 1 CPU core each
#   all five stages, tiers 1-3, 3 RF lanes (stages 2-5 take ~10 min of it):
#     1 GPU (default) ~5 h | --gpus 2 3 ~2 h 50 min | 3 or 4 GPUs ~2 h 20 min, where the
#     Random Forests (2 h 12 min on their CPU lanes, at the same time) set the pace
#   Tier 4 (--tiers 1 2 3 4) adds 42 GPU-min and a 4th forest of ~126 min;
#   give it --rf-lanes 4, or the 4th forest waits for a free lane (~4 h with --gpus 2 3).
#   --tiers 1 (the five core methods only): ~2 h 10 min with 1 or 2 GPUs; the Random Forest
#   exp16b (~2 h on its CPU lane) sets the pace, the GPU lanes need ~40-80 min.
#   CPU  ~25 cores per GPU lane (24 dataloader workers + main), 1 per RF lane; stage 2 16 workers
#   RAM  <= ~15 GB per GPU lane, 2.0-2.4 GB per RF lane; 755 GB installed
#   GPU  one model at a time per lane, a few GB of the 48 GB per A6000
#   disk ~10 MB of profiles per model (~150 MB); stages 2-5 ~35 MB in all (measured on a
#        fixture: ~2 MB per scored variant, 7 of them, 7 MB geometry cache)
#
# WHAT YOU GET WHERE
#   runs/ecosense_profiles/<key>/          profiles_{deciduous,mixed_conifer}.npz, verify.json
#   <root>/cone_predictions/               per-variant series, cone_long.csv, identity_check.csv
#   <root>/results_groups_long.csv, paper_basis/, all/ deciduous/ mixed_conifer/, ...
#                                          the main cone variant scored like trap_groups/
#   <root>/sensitivity/<variant>/          the same for 15/25/30 deg and camera 0.5/1.5 m,
#                                          and for cone20_cam1.0_rfraw: the main cone with the
#                                          Random Forest's raw profile (cone20_cam1.0_rfscaled,
#                                          its scaled profile, with --rf-profile raw)
#   <root>/paper/                          the paper's ECOSENSE figures and tables, cone variant
#   <root>/comparison/                     reproduction_check.{md,csv} (start here: were the
#                                          paper's predictions reproduced?), ranking_changes.md
#                                          (then here), table_cone_vs_cylinder_hdhp.{tex,csv},
#                                          fig_cone_vs_cylinder_hdhp, the same against DHP-LAI
#                                          and LT-LAI (_dhp, _lt; the paper's basis),
#                                          fig_timeseries_cone_vs_cylinder_<trap>,
#                                          cone_vs_cylinder_long.csv, sensitivity_summary.csv
#
# OPTIONS
#   --stages SPEC        all (default) | post (= 2-5) | a list or range, e.g. 1 / 3-5 / 2,5
#   --gpus N...          physical GPUs for stage 1, one deep model at a time on each
#   --rf-lanes K         Random Forests at the same time in stage 1 (stage 1 default 3)
#   --tiers T...         method tiers (default 1 2 3: 14 learned models). --tiers 1
#                        = the five core methods only (gap fraction, Random Forest, Feature-MLP,
#                        PointNet++, KPConv): stage 4 skips what needs tier 2 or 3 (appendix
#                        RMSE table, training-set selection, return channels) and says so in
#                        the log; plot_paper_figures.py's outputs and table_transfer_error then
#                        lack PointNet and the fusion models
#   --rf-profile MODE    scaled (default) | raw: Random Forest profiles in stage 2; the other
#                        mode is the sensitivity variant cone20_cam1.0_rfraw (with raw:
#                        cone20_cam1.0_rfscaled)
#   --cone-workers N     stage-2 processes reading the sample files (default 16)
#   --sensitivity V...   sensitivity variants to score (default: all six, the five cone
#                        geometries and the Random Forest's other profile mode) | none
#   --root DIR           output root of stages 2-5 (default runs/summary/exp14_17/trap_groups_cone)
#   --profiles-root DIR  stage-1 output = stage-2 input, and read by stage 5's reproduction
#                        check (default runs/ecosense_profiles)
#   --dry-run            print the plan, the estimate and every command; run nothing
#   -h, --help           this text
# =============================================================================================
# All code below runs inside main(), which the last line calls: bash reads a script while it
# runs it, so a run must not depend on the file after it started. Keep `main "$@"; exit $?`
# as the last line, on one line.

usage() { sed -n '3,/^# =====/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "ERROR: $*" >&2; exit 2; }
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
hms() { printf '%dh%02dm%02ds' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }

# ---------------------------------------------------------------------------------------------
# arguments
# ---------------------------------------------------------------------------------------------
many() {   # collect the values after an option up to the next option: many <name> "$@"
    local -n _dst=$1
    shift
    _dst=()
    while (($#)) && [[ $1 != --* && $1 != -h ]]; do _dst+=("$1"); shift; done
}

parse_stages() {
    local spec=$1 part i out=()
    case $spec in
        all) echo "1 2 3 4 5"; return ;;
        post) echo "2 3 4 5"; return ;;
    esac
    IFS=',' read -ra parts <<< "$spec"
    for part in "${parts[@]}"; do
        if [[ $part =~ ^([1-5])-([1-5])$ ]]; then
            for ((i = BASH_REMATCH[1]; i <= BASH_REMATCH[2]; i++)); do out+=("$i"); done
        elif [[ $part =~ ^[1-5]$ ]]; then
            out+=("$part")
        else
            die "bad --stages '$spec' (all, post, or e.g. 1 / 3-5 / 2,5)"
        fi
    done
    printf '%s\n' "${out[@]}" | sort -un | tr '\n' ' '
}
want() { [[ " ${STAGES[*]} " == *" $1 "* ]]; }

# The paper's own folder must never be an output root.
mkdir_root_check() {
    local r p
    r=$(realpath -m "$ROOT")
    p=$(realpath -m "$CYLINDER")
    [[ $r != "$p" && $r != "$p"/* ]] || die "--root $ROOT is the paper's $CYLINDER; choose another"
    [[ $r != "$(realpath -m runs)" ]] || die "--root must not be runs/ itself"
}

# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
learned_keys() {   # learned models of the given tiers, in the order of the method registry
    "$PY" - "$@" <<'EOF'
import sys
sys.path.insert(0, "scripts")
import make_table_trap_groups as tg
tiers = {int(t) for t in sys.argv[1:]}
print(" ".join(m.key for m in tg.METHODS if m.kind != "plot_gap" and m.tier in tiers))
EOF
}

estimate() {   # wall-time estimate of stage 1: longest job first onto the least-loaded lane
    "$PY" - "${#GPUS[@]}" "${RF_LANES:-3}" "${TIERS[@]}" <<'EOF'
import sys
sys.path.insert(0, "scripts")
import make_table_trap_groups as tg
n_gpu, n_rf, tiers = max(1, int(sys.argv[1])), int(sys.argv[2]), {int(t) for t in sys.argv[3:]}
# minutes for the 37,278 samples of the 9-trap run; exp16b: 1-thread estimate
MIN9 = {"exp16": 14.53, "exp16c": 14.79, "exp16a": 1.93, "exp16e": 14.93, "exp16f": 15.03,
        "exp16g": 14.89, "exp17": 14.54, "exp14": 14.49, "exp15": 14.53, "exp16d": 0.61,
        "exp17d": 0.93, "exp14d": 0.97, "exp15d": 1.07, "exp16b": 45.0, "exp17b": 41.24,
        "exp14b": 49.45, "exp15b": 47.19}
SCALE = 99408 / 37278
sel = [m for m in tg.METHODS if m.kind != "plot_gap" and m.tier in tiers]
def lpt(jobs, lanes):
    load = [0.0] * lanes
    for t in sorted(jobs, reverse=True):
        load[load.index(min(load))] += t
    return max(load) if jobs else 0.0
gpu = [MIN9[m.key] * SCALE for m in sel if m.kind == "ckpt"]
rf = [MIN9[m.key] * SCALE for m in sel if m.kind == "rf"]
g, r = lpt(gpu, n_gpu), lpt(rf, n_rf)
def hm(x):
    m = int(round(x))
    return f"{m // 60} h {m % 60:02d} min"
print(f"  stage 1: {len(gpu)} deep models on {n_gpu} GPU lane(s): {hm(g)} "
      f"(GPU work {hm(sum(gpu))});")
print(f"           {len(rf)} Random Forests on {n_rf} CPU lane(s): {hm(r)}; both run at once")
print(f"  stages 2-5: ~10 min  ->  total about {hm(max(g, r) + 10)} "
      f"(per-lane throughput of the 9-trap run assumed)")
EOF
}

alive() {   # running and not a zombie (an exited child stays a zombie until it is waited for)
    local st
    st=$(ps -o stat= -p "$1" 2>/dev/null) || return 1
    [[ -n $st && $st != Z* ]]
}
on_signal() {   # forward a stop to the running stage, wait for it, then leave
    local sig=$1 i
    trap '' TERM INT HUP
    echo "[$(stamp)] received SIG$sig: stopping the running stage${CHILD:+ (process group $CHILD)}"
    if [[ -n $CHILD ]] && alive "$CHILD"; then
        kill -TERM -- "-$CHILD" 2>/dev/null || kill -TERM "$CHILD" 2>/dev/null || true
        # stage 1 stops its own jobs (SIGTERM to each job's process group, SIGKILL after 30 s)
        for ((i = 0; i < 90; i++)); do alive "$CHILD" || break; sleep 1; done
        if alive "$CHILD"; then
            echo "[$(stamp)] the stage is still alive after 90 s; SIGKILL to its process group"
            kill -KILL -- "-$CHILD" 2>/dev/null || true
        fi
    fi
    [[ -n $CUR_LOG ]] && printf '===== [%s] STOPPED by SIG%s\n' "$(stamp)" "$sig" >> "$CUR_LOG"
    echo "[$(stamp)] stopped. Start the same command again to resume."
    case $sig in INT) exit 130 ;; HUP) exit 129 ;; *) exit 143 ;; esac
}

cleanup() { [[ -f $PIDFILE && $(cat "$PIDFILE" 2>/dev/null) == "$$" ]] && rm -f "$PIDFILE"; return 0; }

other_instance() {   # PID of another live orchestrator from the pid file, if any
    local pid
    [[ -f $PIDFILE ]] || return 1
    pid=$(cat "$PIDFILE" 2>/dev/null || true)
    [[ $pid =~ ^[0-9]+$ && $pid != "$$" ]] || return 1
    kill -0 "$pid" 2>/dev/null || return 1
    tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "$SCRIPT_NAME" || return 1
    echo "$pid"
}

run_cmd() {   # run_cmd <log> <command...>: print it (dry run) or run it in its own session
    local log=$1 rc=0
    shift
    if ((DRY_RUN)); then
        echo "    $(printf '%q ' "$@")"
        return 0
    fi
    printf '[%s] + %s\n' "$(stamp)" "$(printf '%q ' "$@")" >> "$log"
    # Own session and process group: a stop reaches the whole command, and a Ctrl-C in the
    # terminal reaches only this script, which forwards it. A background child of a script is
    # no group leader, so setsid execs the command in place and $! is its PID and group;
    # -w keeps the exit status right should setsid ever have to fork.
    setsid -w "$@" >> "$log" 2>&1 < /dev/null &
    CHILD=$!
    wait "$CHILD" || rc=$?
    CHILD=""
    printf '[%s] exit %s\n' "$(stamp)" "$rc" >> "$log"
    return "$rc"
}

skipped() {   # skipped <log> <why...>: a command that needs a tier outside --tiers; printed in
              # the dry run, else written to the stage log and the orchestrator's output
    local msg="    (skipped with --tiers ${TIERS[*]}: ${*:2})"
    if ((DRY_RUN)); then echo "$msg"; else echo "$msg" | tee -a "$1"; fi
}

stage() {   # stage <n> <name> <function> <soft: 0|1>
    local n=$1 name=$2 fn=$3 soft=$4 log t0 rc=0 dt
    log="$LOGDIR/${n}_${name}.log"
    if ((DRY_RUN)); then
        echo
        echo "stage $n ($name)    log: $log"
        "$fn" "$log"
        return 0
    fi
    t0=$(date +%s)
    CUR_LOG=$log
    echo "[$(stamp)] stage $n ($name) START   log: $log"
    printf '\n===== [%s] START stage %s (%s)\n' "$(stamp)" "$n" "$name" >> "$log"
    "$fn" "$log" || rc=$?
    dt=$(($(date +%s) - t0))
    printf '===== [%s] END stage %s (%s): exit %s after %s\n' "$(stamp)" "$n" "$name" "$rc" \
        "$(hms "$dt")" >> "$log"
    STAGE_RC[$n]=$rc
    if ((rc == 0)); then
        echo "[$(stamp)] stage $n ($name) done in $(hms "$dt")"
        return 0
    fi
    echo "[$(stamp)] stage $n ($name) FAILED (exit $rc) after $(hms "$dt"); last lines of $log:"
    # only this run's part of the log, which is appended to across runs
    tac "$log" | sed '/^===== .* START stage /q' | tac | tail -n 25 | sed 's/^/    | /'
    if ((soft)); then
        echo "    (stage $n does not feed the next stage; continuing)"
        return 0
    fi
    echo "[$(stamp)] stopping here; fix the cause and start the same command again"
    exit "$rc"
}

# ---------------------------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------------------------
stage1() {
    local log=$1 args=(--tiers "${TIERS[@]}" --out-root "$PROFILES")
    ((${#GPUS[@]})) && args+=(--gpus "${GPUS[@]}")
    [[ -n $RF_LANES ]] && args+=(--rf-lanes "$RF_LANES")
    run_cmd "$log" "$PY" scripts/run_ecosense_profile_inference.py "${args[@]}" || return
}

stage2() {
    local log=$1
    run_cmd "$log" "$PY" scripts/make_ecosense_cone_predictions.py --profiles-root "$PROFILES" \
        --out "$ROOT" --tiers "${TIERS[@]}" --rf-profile "$RF_PROFILE" \
        --workers "$CONE_WORKERS" || return
}

# The registry's learned models outside the selected tiers have no cone series (tier 4 by
# default); --allow-missing (ALLOW_MISSING) leaves them out, after every selected model has
# been checked.
check_variant() {   # check_variant <log> <variant>: every selected learned model has a series
    local log=$1 dir="$ROOT/cone_predictions/$2" k missing=() hint=""
    for k in $SELECTED_KEYS; do [[ -f $dir/$k.csv ]] || missing+=("$k"); done
    if ((${#missing[@]})); then
        if [[ $2 == "$RF_ALT" ]]; then      # named after the --rf-profile of stage 2
            hint="; stage 2 writes $2 with --rf-profile $RF_PROFILE (not with --no-rf-alt):"
            hint+=" give the --rf-profile that stage 2 ran with, or leave $2 out of --sensitivity"
        fi
        echo "[$(stamp)] $dir has no series for: ${missing[*]} (did stage 2 finish?)$hint" | tee -a "$log"
        return 1
    fi
}

stage3() {
    local log=$1 v
    if ((!DRY_RUN)); then
        for v in "$MAIN_VARIANT" "${SENSITIVITY[@]}"; do check_variant "$log" "$v" || return; done
    fi
    run_cmd "$log" "$PY" scripts/make_table_trap_groups.py \
        --pld-dir "$ROOT/cone_predictions/$MAIN_VARIANT" --out "$ROOT" "${ALLOW_MISSING[@]}" || return
    for v in "${SENSITIVITY[@]}"; do
        run_cmd "$log" "$PY" scripts/make_table_trap_groups.py --pld-dir "$ROOT/cone_predictions/$v" \
            --out "$ROOT/sensitivity/$v" "${ALLOW_MISSING[@]}" || return
    done
}

stage4() {   # every command runs; the stage fails at the end if one of them failed
    local log=$1 P="$ROOT/paper" B="$ROOT/paper_basis" failed=0
    run_cmd "$log" "$PY" scripts/plot_transfer_bars_groups.py --reference HDHP \
        --groups-dir "$ROOT" --outdir "$P" || failed=$((failed + 1))
    # --fit-scale: a cone value above the paper's shared 0-21 LAI scale widens the scale of
    # that figure (noted in the log) instead of leaving the figure out
    run_cmd "$log" "$PY" scripts/plot_ecosense_scatter_groups.py --layout groups \
        --groups-dir "$ROOT" --outdir "$P" --fit-scale || failed=$((failed + 1))
    run_cmd "$log" "$PY" scripts/plot_ecosense_scatter_groups.py --layout references \
        --groups-dir "$ROOT" --outdir "$P" --fit-scale || failed=$((failed + 1))
    run_cmd "$log" "$PY" scripts/plot_ecosense_scatter_grid.py \
        --groups-dir "$ROOT" --outdir "$P" --fit-scale || failed=$((failed + 1))
    run_cmd "$log" "$PY" scripts/plot_ecosense_timeseries_groups.py --traps LT11 LT12 \
        --groups-dir "$ROOT" --outdir "$P" || failed=$((failed + 1))
    # gap fraction only, so the same as the paper's; drawn to keep paper/ a complete set
    run_cmd "$log" "$PY" scripts/plot_gap_fraction_factor.py \
        --groups-dir "$ROOT" --outdir "$P" || failed=$((failed + 1))
    if [[ " ${TIERS[*]} " == *" 3 "* ]]; then      # needs exp14, exp14b, exp14d (tier 3)
        run_cmd "$log" "$PY" scripts/make_table_training_set_selection_groups.py \
            --groups-dir "$ROOT" --outdir "$P" || failed=$((failed + 1))
    else
        skipped "$log" "make_table_training_set_selection_groups.py needs tier 3 (exp14, exp14b, exp14d)"
    fi
    run_cmd "$log" "$PY" scripts/plot_paper_figures.py --dataset new_foliage_max75 \
        --results-dir "$B" --outdir "$P" --exclude exp17 exp17b exp17d || failed=$((failed + 1))
    # reads table_transfer.csv and table_synthetic.csv that plot_paper_figures.py just wrote
    run_cmd "$log" "$PY" scripts/make_table_error_metrics.py --dataset new_foliage_max75 \
        --exp-family exp16 --outdir "$P" || failed=$((failed + 1))
    if [[ " ${TIERS[*]} " == *" 2 "* ]]; then      # its RMSE table lists PointNet and the fusions
        run_cmd "$log" "$PY" scripts/make_table_appendix_results.py --dataset new_foliage_max75 \
            --results-dir "$B" --outdir "$P" --exclude exp17 exp17b exp17d || failed=$((failed + 1))
    else
        skipped "$log" "make_table_appendix_results.py needs tier 2 (PointNet exp16a, Fusion-A/B/C exp16e-g)"
    fi
    if [[ " ${TIERS[*]} " == *" 3 "* ]]; then      # the return-channel ablation is tier 3
        run_cmd "$log" "$PY" scripts/plot_return_channels_reference.py --results-dir "$B" \
            --outdir "$P" --references HDHP || failed=$((failed + 1))
        run_cmd "$log" "$PY" scripts/plot_return_channels.py --results-dir "$B" \
            --outdir "$P" || failed=$((failed + 1))
    else
        skipped "$log" "plot_return_channels*.py need the tier-3 ablation exp17*"
    fi
    ((failed == 0)) || { echo "[$(stamp)] $failed command(s) of stage 4 failed" >> "$log"; return 1; }
}

stage5() {   # --profiles-root: stage 1's verify.json files for the reproduction check
    local log=$1 sens="$ROOT/sensitivity"
    ((${#SENSITIVITY[@]})) || sens=none
    run_cmd "$log" "$PY" scripts/make_table_cone_vs_cylinder.py --cylinder "$CYLINDER" \
        --cone "$ROOT" --cone-label "$MAIN_VARIANT" --sensitivity-root "$sens" \
        --profiles-root "$PROFILES" --out "$ROOT/comparison" || return
}

# ---------------------------------------------------------------------------------------------
# preflight: scripts and the options this run relies on (cheap, also in a dry run)
# ---------------------------------------------------------------------------------------------
need() {   # need <script> <option...>
    local f=scripts/$1 o
    shift
    if [[ ! -f $f ]]; then PROBLEMS+=("missing $f"); return; fi
    for o in "$@"; do grep -q -- "$o" "$f" || PROBLEMS+=("$f has no $o option"); done
}

# =============================================================================================
main() {
    set -euo pipefail

    REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    DEFAULT_PY="${CONDA_EXE:+${CONDA_EXE%/bin/conda}/envs/ml_lidar_lai/bin/python}"  # the conda env ml_lidar_lai
    [[ -x "$DEFAULT_PY" ]] || DEFAULT_PY="${CONDA_EXE:+${CONDA_EXE%/bin/conda}/envs/dl_lidar_lai/bin/python}"  # or one named dl_lidar_lai
    if [[ -z "${PY:-}" ]]; then
      if [[ -n "$DEFAULT_PY" && -x "$DEFAULT_PY" ]]; then PY="$DEFAULT_PY"; else PY="$(command -v python)"; fi
    fi
    SCRIPT_NAME=run_ecosense_cone_experiment.sh
    CYLINDER=runs/summary/exp14_17/trap_groups            # the paper's scores, read only
    MAIN_VARIANT=cone20_cam1.0
    GEOMETRY_SENSITIVITY=(cone15_cam1.0 cone25_cam1.0 cone30_cam1.0 cone20_cam0.5 cone20_cam1.5)
    ALL_TIERS=(1 2 3 4)

    STAGES_SPEC=all
    GPUS=()
    RF_LANES=""
    TIERS=(1 2 3)
    RF_PROFILE=scaled
    CONE_WORKERS=16
    SENSITIVITY=()          # default (all six) once --rf-profile is known
    SENSITIVITY_GIVEN=0
    ROOT=runs/summary/exp14_17/trap_groups_cone
    PROFILES=runs/ecosense_profiles
    DRY_RUN=0

    ARGS=("$@")
    while (($#)); do
        case $1 in
            --stages) STAGES_SPEC=${2:?--stages needs a value}; shift 2 ;;
            --gpus) shift; many GPUS "$@"; shift ${#GPUS[@]}
                ((${#GPUS[@]})) || die "--gpus needs at least one GPU index" ;;
            --rf-lanes) RF_LANES=${2:?--rf-lanes needs a value}; shift 2 ;;
            --tiers) shift; many TIERS "$@"; shift ${#TIERS[@]}
                ((${#TIERS[@]})) || die "--tiers needs at least one tier" ;;
            --rf-profile) RF_PROFILE=${2:?--rf-profile needs a value}; shift 2 ;;
            --cone-workers) CONE_WORKERS=${2:?--cone-workers needs a value}; shift 2 ;;
            --sensitivity) shift; many SENSITIVITY "$@"; shift ${#SENSITIVITY[@]}
                SENSITIVITY_GIVEN=1
                ((${#SENSITIVITY[@]})) || die "--sensitivity needs variants or 'none'" ;;
            --root) ROOT=${2:?--root needs a directory}; shift 2 ;;
            --profiles-root) PROFILES=${2:?--profiles-root needs a directory}; shift 2 ;;
            --dry-run) DRY_RUN=1; shift ;;
            -h|--help) usage; exit 0 ;;
            *) die "unknown option '$1' (see --help)" ;;
        esac
    done

    STAGES_LIST=$(parse_stages "$STAGES_SPEC")      # a bad spec stops the script here
    read -ra STAGES <<< "$STAGES_LIST"

    for g in "${GPUS[@]}"; do [[ $g =~ ^[0-9]+$ ]] || die "--gpus takes physical GPU indices, got '$g'"; done
    for t in "${TIERS[@]}"; do [[ $t =~ ^[1-4]$ ]] || die "--tiers takes 1-4, got '$t'"; done
    [[ -z $RF_LANES || $RF_LANES =~ ^[1-9][0-9]*$ ]] || die "--rf-lanes must be a positive integer"
    [[ $CONE_WORKERS =~ ^[1-9][0-9]*$ ]] || die "--cone-workers must be a positive integer"
    [[ $RF_PROFILE == scaled || $RF_PROFILE == raw ]] || die "--rf-profile is scaled or raw"
    # The main cone with the Random Forest's other profile mode, named as stage 2 writes it.
    if [[ $RF_PROFILE == scaled ]]; then RF_ALT=${MAIN_VARIANT}_rfraw; else RF_ALT=${MAIN_VARIANT}_rfscaled; fi
    ALL_SENSITIVITY=("${GEOMETRY_SENSITIVITY[@]}" "$RF_ALT")
    ((SENSITIVITY_GIVEN)) || SENSITIVITY=("${ALL_SENSITIVITY[@]}")
    if [[ ${SENSITIVITY[*]} == none ]]; then
        SENSITIVITY=()
    else
        for v in "${SENSITIVITY[@]}"; do
            [[ " ${ALL_SENSITIVITY[*]} " == *" $v "* ]] && continue
            [[ $v == "${MAIN_VARIANT}"_rf* ]] && die "sensitivity variant '$v' is not written" \
                "with --rf-profile $RF_PROFILE; its other profile mode is $RF_ALT"
            die "unknown sensitivity variant '$v' (${ALL_SENSITIVITY[*]} or none)"
        done
    fi

    cd "$REPO"
    [[ -x $PY ]] || die "project python not found: $PY"
    mkdir_root_check
    LOGDIR=$ROOT/_logs
    PIDFILE=$LOGDIR/orchestrator.pid
    export PYTHONUNBUFFERED=1

    CHILD=""
    CUR_LOG=""
    declare -gA STAGE_RC=()
    ALLOW_MISSING=()
    PROBLEMS=()
    want 1 && need run_ecosense_profile_inference.py --gpus --rf-lanes --tiers --out-root
    want 2 && need make_ecosense_cone_predictions.py --profiles-root --rf-profile --workers --tiers
    want 3 && need make_table_trap_groups.py --pld-dir --allow-missing
    if want 4; then
        for s in plot_transfer_bars_groups.py plot_ecosense_scatter_groups.py plot_ecosense_scatter_grid.py \
            plot_ecosense_timeseries_groups.py make_table_training_set_selection_groups.py \
            plot_gap_fraction_factor.py; do
            need "$s" --groups-dir --outdir
        done
        need plot_ecosense_scatter_groups.py --fit-scale
        need plot_ecosense_scatter_grid.py --fit-scale
        for s in plot_paper_figures.py make_table_error_metrics.py make_table_appendix_results.py \
            plot_return_channels_reference.py plot_return_channels.py; do need "$s"; done
    fi
    want 5 && need make_table_cone_vs_cylinder.py --cylinder --cone --sensitivity-root \
        --profiles-root --out

    SELECTED_KEYS=$(learned_keys "${TIERS[@]}")
    ALL_KEYS=$(learned_keys "${ALL_TIERS[@]}")
    [[ $SELECTED_KEYS == "$ALL_KEYS" ]] || ALLOW_MISSING=(--allow-missing)

    # -----------------------------------------------------------------------------------------
    # plan
    # -----------------------------------------------------------------------------------------
    echo "ECOSENSE view-cone experiment ($(stamp), host $(hostname -s), PID $$)"
    echo "  stages:        ${STAGES[*]}"
    echo "  tiers:         ${TIERS[*]} -> $(wc -w <<< "$SELECTED_KEYS") learned models: $SELECTED_KEYS"
    echo "  GPUs:          ${GPUS[*]:-stage 1 default (single GPU in CUDA_VISIBLE_DEVICES, else 2)}"
    echo "  RF lanes:      ${RF_LANES:-stage 1 default (3)}"
    echo "  cone variants: $MAIN_VARIANT (main)${SENSITIVITY[*]:+, sensitivity: ${SENSITIVITY[*]}}"
    echo "  RF profile:    $RF_PROFILE"
    echo "  profiles:      $PROFILES"
    echo "  output root:   $ROOT   (logs: $LOGDIR)"
    if want 1; then
        echo "estimate:"
        estimate
    fi
    if ((${#PROBLEMS[@]})); then
        printf 'PREFLIGHT PROBLEM: %s\n' "${PROBLEMS[@]}"
        ((DRY_RUN)) || die "fix the problems above first"
    fi

    if ((DRY_RUN)); then
        if pid=$(other_instance); then echo "note: an orchestrator is running now (PID $pid)"; fi
        echo
        echo "commands (dry run: nothing is run, nothing is written):"
        want 1 && stage 1 inference stage1 0
        want 2 && stage 2 cone stage2 0
        want 3 && stage 3 scoring stage3 0
        want 4 && stage 4 paper stage4 1
        want 5 && stage 5 comparison stage5 0
        echo
        echo "dry run only; nothing was run"
        exit 0
    fi

    mkdir -p "$LOGDIR"
    # One run per output root. The lock is atomic and is inherited by the stage processes, so a
    # stage left running by a killed orchestrator also blocks a new start.
    exec 9>> "$LOGDIR/orchestrator.lock"
    if ! flock -n 9; then
        pid=$(other_instance || true)
        die "another run of this script is active${pid:+ (PID $pid)}, or a stage it started is still" \
            "running; stop it first${pid:+: kill $pid}"
    fi
    echo "$$" > "$PIDFILE"
    trap cleanup EXIT
    trap 'on_signal TERM' TERM
    trap 'on_signal INT' INT
    trap 'on_signal HUP' HUP
    echo "  command:       bash scripts/$SCRIPT_NAME ${ARGS[*]}"
    echo "  stop with:     kill $$   (or: kill \$(cat $PIDFILE))"

    T0=$(date +%s)
    if want 1; then stage 1 inference stage1 0; fi
    # The later stages are numpy/pandas work: keep their thread pools moderate.
    export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8} \
        OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
    if want 2; then stage 2 cone stage2 0; fi
    if want 3; then stage 3 scoring stage3 0; fi
    if want 4; then stage 4 paper stage4 1; fi
    if want 5; then stage 5 comparison stage5 0; fi

    echo
    echo "[$(stamp)] finished stages ${STAGES[*]} in $(hms $(($(date +%s) - T0)))"
    failed=()
    for n in "${!STAGE_RC[@]}"; do ((STAGE_RC[$n] == 0)) || failed+=("$n"); done
    if ((${#failed[@]})); then
        echo "stage(s) with errors: ${failed[*]} (see $LOGDIR)"
    fi
    if want 5; then
        echo "start with: $ROOT/comparison/reproduction_check.md (were the paper's predictions reproduced?)"
        echo "then:       $ROOT/comparison/ranking_changes.md and table_cone_vs_cylinder_hdhp.tex"
    fi
    ((${#failed[@]} == 0))
}

main "$@"; exit $?
