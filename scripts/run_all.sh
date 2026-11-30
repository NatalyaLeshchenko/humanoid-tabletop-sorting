#!/bin/bash
# Automatic sort2 run (development mode on the laptop): look at the table, pick the most reliable
# remaining object, grasp it, carry it to the tray of its category, repeat; publish /sim/task/done.
#   bash scripts/run_all.sh            (BUDGET=270 sim seconds by default)
#   TRY_HARD=1 bash scripts/run_all.sh (also attempt tall boxes and cable loops)
# Rules come from /sim/task, object names from the cameras/YOLO; nothing is hardcoded per object.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
BUDGET="${BUDGET:-}"        # simulation seconds for the layout; default from the task (270 sort2, 405 sort3)
RESERVE="${RESERVE:-140}"   # a full cycle takes ~140 s; time running out with an object in the hand costs -10
export WAIST_ANGLES="${WAIST_ANGLES:-0 0.3}"   # each planning attempt is limited to PLAN_TIMEOUT (40 s)
cp "$WS"/windows/*.py "$WS"/windows/*.json "$SIM/windows-support/"
simtime() { rosx "python3 /nssr_sim/windows-support/sim_clock.py" | tail -1; }
LOG="$SIM/logs/run-all-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$LOG"
exec > >(tee -a "$LOG/run.log") 2>&1
T0=$(simtime); echo "[run] start, sim time $T0 s"
rosx "python3 /nssr_sim/windows-support/sim_clock.py --task" | tail -1 > "$LOG/task.json"
TASK=$("$PY" -c "import json;print(json.load(open('$LOG/task.json')).get('task',''))")
[ -n "$BUDGET" ] || { [ "$TASK" = sort3 ] && BUDGET=405 || BUDGET=270; }
echo "[run] task: $TASK, budget $BUDGET s"
if [ "$TASK" != sort2 ] && [ "$TASK" != sort3 ]; then
  echo "[run] task $TASK is not solved by this solution; finishing"
  rosx "python3 /nssr_sim/windows-support/sim_clock.py --done"; exit 0
fi
elapsed() { LC_ALL=C awk "BEGIN{printf \"%.0f\", $(simtime) - $T0}"; }
recover_arm() {
  # Empty or failed hand: open it, lift to the plan's validated clear pose, return home.
  for stage in release recover home; do
    rosx "python3 /nssr_sim/windows-support/grasp_pool2.py $stage 2>&1" | tail -2 || true
  done
}
TRIED=()
for round in 1 2 3 4 5 6 7 8; do
  E=$(elapsed)
  if [ "$E" -gt $((BUDGET - RESERVE)) ]; then echo "[run] ${E}s used, not enough time for another object"; break; fi
  bash "$WS/scripts/observe.sh" > "$LOG/observe-$round.log" 2>&1 || { echo "[run] observation failed:"; tail -8 "$LOG/observe-$round.log"; break; }
  FUSED="$(cat "$WS/vision/latest_observation.txt")/objects_fused.json"
  OBJ=$("$PY" "$WS/vision/select_next.py" "$FUSED" ${TRY_HARD:+--try-hard} --task "$LOG/task.json" --skip "${TRIED[@]}")
  [ -n "$OBJ" ] || { echo "[run] no remaining object on the table"; break; }
  TRIED+=("$OBJ")
  echo "[run] round $round: $OBJ (${E}s used)"
  OK=0
  if bash "$WS/scripts/grasp.sh" "$OBJ" --reuse-observation > "$LOG/grasp-$round-$OBJ.log" 2>&1 && \
     "$PY" -c "import json,sys;v=json.load(open('$SIM/logs/pool2-grasp-verification.json'));sys.exit(0 if v.get('object')=='$OBJ' else 1)" && \
     "$PY" "$WS/vision/hand_holding.py" | tee -a "$LOG/grasp-$round-$OBJ.log"; then
    echo "[run]   grasp verified, delivering"
    if bash "$WS/scripts/deliver.sh" "$OBJ" > "$LOG/deliver-$round-$OBJ.log" 2>&1; then
      OK=1; echo "[run]   delivered and confirmed"
    else
      tail -3 "$LOG/deliver-$round-$OBJ.log"
      # deliver.sh returns the arm itself after a release; otherwise recover it here.
      grep -q "returning the empty arm\|carry stopped" "$LOG/deliver-$round-$OBJ.log" || recover_arm
      echo "[run]   delivery not confirmed"
    fi
  else
    tail -6 "$LOG/grasp-$round-$OBJ.log"
    echo "[run]   grasp failed, recovering the arm"; recover_arm
  fi
done
rosx "python3 /nssr_sim/windows-support/sim_clock.py --done"
echo "[run] finished after $(elapsed) s of simulation; logs: $LOG"
