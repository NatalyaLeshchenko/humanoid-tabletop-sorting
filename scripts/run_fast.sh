#!/bin/bash
# Fast automatic sort (sort2/sort3): look at the table, pick the most reliable remaining object, plan a template
# grasp, grasp + lift in one process (fast_grasp.py), carry in one process (fast_deliver.py), park the arm,
# repeat; publish /sim/task/done. Same checks as run_all.sh, without per-stage restarts, waits and snapshots.
#   bash scripts/run_fast.sh            (budget from the task: 270 s sort2, 405 s sort3)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
BUDGET="${BUDGET:-}"
RESERVE="${RESERVE:-70}"        # do not start a new object with less simulation time than this left
CARRY_MIN="${CARRY_MIN:-30}"    # carrying (plan + raise + transfer + place + release) needs ~26 s of simulation
cp "$WS"/windows/*.py "$WS"/windows/*.json "$SIM/windows-support/"
[ -w "$SIM/logs" ] || rosx "mkdir -p /nssr_sim/logs && chmod a+rwx /nssr_sim/logs"
W=/nssr_sim/windows-support
simtime() { rosx "python3 $W/sim_clock.py" | tail -1; }
LOG="$SIM/logs/run-fast-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$LOG"
exec > >(tee -a "$LOG/run.log") 2>&1
T0=$(simtime); echo "[run] start, sim time $T0 s"
rosx "python3 $W/sim_clock.py --task" | tail -1 > "$LOG/task.json"
TASK=$("$PY" -c "import json;print(json.load(open('$LOG/task.json')).get('task',''))")
[ -n "$BUDGET" ] || { [ "$TASK" = sort3 ] && BUDGET=405 || BUDGET=270; }
echo "[run] task: $TASK, budget $BUDGET s"
# The limit counts from the task start (sim clock 0), not from our start: when the task has already run
# for a while (e.g. 88 s while the solution was being installed) the remaining time is shorter.
if LC_ALL=C awk "BEGIN{exit !($T0 < $BUDGET)}"; then
  [ "$(LC_ALL=C awk "BEGIN{print ($T0 > 1)}")" = 1 ] && echo "[run] task started $T0 s ago; counting the budget from the task start"
  T0=0
fi
if [ "$TASK" != sort2 ] && [ "$TASK" != sort3 ]; then
  echo "[run] task $TASK is not solved by this solution; finishing"
  rosx "python3 $W/sim_clock.py --done"; exit 0
fi
elapsed() { LC_ALL=C awk "BEGIN{printf \"%.0f\", $(simtime) - $T0}"; }
stage() { rosx "python3 $W/grasp_pool2.py $1 2>&1" | tail -1 || true; }
TRIED=()     # grasp attempted: never again
NOPLAN=()    # no grasp plan in the current layout: retried after the next delivery (fewer neighbours)
FULL=0       # 0: template grasps only (seconds); 1: second pass with the full search for the leftovers
TEMPLATED=() # objects whose template grasps were already tried in some layout
for round in 1 2 3 4 5 6 7 8 9 10 11 12; do
  E=$(elapsed)
  if [ "$E" -gt $((BUDGET - RESERVE)) ]; then echo "[run] ${E}s used, not enough time for another object"; break; fi
  OBSERVE_VIEWS=3 bash "$WS/scripts/observe.sh" > "$LOG/observe-$round.log" 2>&1 || {
    echo "[run] observation failed:"; tail -6 "$LOG/observe-$round.log"; break; }
  FUSED="$(cat "$WS/vision/latest_observation.txt")/objects_fused.json"
  OBJ=$("$PY" "$WS/vision/select_next.py" "$FUSED" ${TRY_HARD:+--try-hard} --task "$LOG/task.json" --skip "${TRIED[@]}" "${NOPLAN[@]}")
  if [ -z "$OBJ" ] && [ "${#NOPLAN[@]}" -gt 0 ] && [ "$FULL" = 0 ]; then
    # Every graspable-looking object without a template grasp: try them again with the full search.
    FULL=1; NOPLAN=()
    echo "[run] template grasps exhausted; full search for the remaining objects"
    OBJ=$("$PY" "$WS/vision/select_next.py" "$FUSED" ${TRY_HARD:+--try-hard} --task "$LOG/task.json" --skip "${TRIED[@]}")
  fi
  if [ -z "$OBJ" ] && [ -z "${TRY_HARD:-}" ]; then
    # Nothing reliable left but time remains: try the hard shapes (tall box, cable). A failed attempt
    # leaves the object on the table (0 points); only the time is spent.
    OBJ=$("$PY" "$WS/vision/select_next.py" "$FUSED" --try-hard --task "$LOG/task.json" --skip "${TRIED[@]}" "${NOPLAN[@]}")
    if [ -n "$OBJ" ]; then echo "[run] reliable objects done; trying the harder ones"; fi
  fi
  [ -n "$OBJ" ] || { echo "[run] no remaining object on the table"; break; }
  rm -f "$SIM"/logs/pool2-fail-*
  echo "[run] round $round: $OBJ ($(elapsed)s used)"
  rm -f "$SIM/logs/pool2-targets.json"; cp "$FUSED" "$SIM/logs/pool2-targets.json"
  SIGN=$("$PY" -c "import json;o=[o for o in json.load(open('$FUSED'))['objects'] if o['name']=='$OBJ'];print(-1 if o and o[0]['approximate_body_center_pelvis_m'][1]<0 else 1)")
  PLANNED=0
  mkdir -p "$LOG/r$round"; cp "$FUSED" "$LOG/r$round/observed-targets.json"
  # Template grasps first; if none fits this layout, the full search. Limits are wall seconds: Isaac Sim
  # loads the CPU (offline 5-14 s plans were not found within 25 s on the laptop), while the simulation
  # runs at ~0.3x real time, so a minute of planning costs only ~20 s of the task budget.
  if [ "$FULL" = 1 ] && [[ " ${TEMPLATED[*]} " == *" $OBJ "* ]]; then TRIES=("0 0 60")
  else TRIES=("1 0 ${PLAN_TIMEOUT:-70}" "1 0.3 45"); TEMPLATED+=("$OBJ"); fi
  for try in "${TRIES[@]}"; do
    set -- $try
    # the full search only while there is still time to carry the object afterwards
    if [ "$1" = 0 ] && [ "$(elapsed)" -gt $((BUDGET - RESERVE - 20)) ]; then break; fi
    WA=$(LC_ALL=C awk "BEGIN{print $SIGN*$2}")
    T1=$(date +%s)
    if rosx "PLAN_TEMPLATE=$1 PLAN_TIMEOUT=$3 PLAN_CANDIDATES=1 python3 $W/plan_pool2_grasp.py --object $OBJ --side auto --waist-angle $WA 2>&1" > "$LOG/plan-$round-$OBJ-t$1w$2.log"; then
      PLANNED=1
    fi
    echo "[run]   plan template=$1 waist=$WA: $([ $PLANNED = 1 ] && echo found || echo none) in $(( $(date +%s) - T1 )) s wall ($(elapsed)s used)"
    cp "$LOG/plan-$round-$OBJ-t$1w$2.log" "$LOG/plan-$round-$OBJ.log"; cp "$SIM/logs/pool2-grasp-plan.json" "$LOG/r$round/grasp-plan-t$1w$2.json" 2>/dev/null || true
    [ "$PLANNED" = 1 ] && break
  done
  if [ "$PLANNED" != 1 ]; then NOPLAN+=("$OBJ"); echo "[run]   no grasp found; later ($(elapsed)s used)"; continue; fi
  TRIED+=("$OBJ")
  echo "[run]   planned: $(grep -o '"side": "[a-z]*", "grasp_family": "[a-z_]*"' "$LOG/plan-$round-$OBJ.log" | tail -1) ($(elapsed)s used)"
  set +e
  rosx "python3 $W/fast_grasp.py 2>&1" > "$LOG/grasp-$round-$OBJ.log"; G=$?
  set -e
  if [ "$G" != 0 ]; then
    tail -3 "$LOG/grasp-$round-$OBJ.log"
    echo "[run]   grasp failed (code $G), recovering the arm"
    mkdir -p "$LOG/r$round"; cp "$SIM"/logs/pool2-{grasp-plan,targets,closed-grip,lift-grip}.json "$SIM"/logs/pool2-fail-* "$LOG/r$round/" 2>/dev/null || true
    # lower first: an object partly lifted goes back onto the table instead of dropping from ~6 cm
    if [ "$G" = 2 ]; then stage lower; fi
    for s in release recover park; do stage $s; done
    continue
  fi
  if [ "$(elapsed)" -gt $((BUDGET - CARRY_MIN)) ]; then
    # Not enough time left to reach the tray: an object still in the hand at the end scores -10.
    echo "[run]   held, but only $((BUDGET - $(elapsed)))s left: putting it back down"
    for s in lower release recover park; do stage $s; done
    break
  fi
  echo "[run]   held ($(elapsed)s used), delivering"
  set +e
  { rosx "python3 $W/payload_from_plan.py" && rosx "python3 $W/observe_tray.py 2>&1" | tail -1 && \
    "$PY" "$WS/vision/localize_tray.py" | tail -1 && rosx "python3 $W/deliver_pool2.py plan 2>&1" | tail -2; } > "$LOG/deliver-plan-$round-$OBJ.log" 2>&1
  P=$?
  if [ "$P" != 0 ]; then
    set -e
    tail -3 "$LOG/deliver-plan-$round-$OBJ.log"
    echo "[run]   no delivery path: putting the object back down"
    mkdir -p "$LOG/r$round"; cp "$SIM"/logs/pool2-{grasp-plan,targets,tray-target,held-payload}.json "$LOG/r$round/" 2>/dev/null || true
    for s in lower release recover park; do stage $s; done
    continue
  fi
  rosx "python3 $W/fast_deliver.py 2>&1" > "$LOG/deliver-$round-$OBJ.log"; D=$?
  set -e
  mkdir -p "$LOG/r$round"; cp "$SIM"/logs/pool2-{grasp-plan,targets,delivery-plan,tray-target,held-payload,closed-grip,held-grip,lift-grip}.json "$SIM"/logs/pool2-fail-* "$LOG/r$round/" 2>/dev/null || true
  if [ "$D" = 0 ]; then echo "[run]   delivered ($(elapsed)s used)"; NOPLAN=()
  else tail -3 "$LOG/deliver-$round-$OBJ.log"; echo "[run]   carry stopped (code $D)"
    # code 1 = the delivery process itself failed: free the arm so the next object can be grasped
    if [ "$D" != 3 ]; then for s in release recover park; do stage $s; done; fi
  fi
done
rosx "python3 $W/sim_clock.py --done"
echo "[run] finished after $(elapsed) s of simulation; logs: $LOG"
