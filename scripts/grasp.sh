#!/bin/bash
# Grasp one object and verify the lift by RGB-D (port of windows/pool2-grasp.ps1 + test-grasp.ps1).
#   bash scripts/grasp.sh marc_anthony [--reuse-observation] [--plan-only]
# objects: beta_glucan marc_anthony wilton deskstar razer_mouse rocksmith_cable
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
OBJ="${1:?object name}"; shift || true
REUSE=0; PLAN_ONLY=0
for a in "$@"; do case "$a" in --reuse-observation) REUSE=1;; --plan-only) PLAN_ONLY=1;; esac; done
# Keep the container copy of the ROS scripts in sync with ~/ros_hack/windows.
cp "$WS"/windows/*.py "$WS"/windows/*.json "$SIM/windows-support/"
# logs/ is created by the container as root; make it writable for this user too.
[ -w "$SIM/logs" ] || rosx "mkdir -p /nssr_sim/logs && chmod a+rwx /nssr_sim/logs"
RUN="$SIM/logs/grasp-test-$(date +%Y%m%d-%H%M%S)-$OBJ"; mkdir -p "$RUN"
finish() { cp "$SIM"/logs/pool2-* "$RUN"/ 2>/dev/null || true; echo "[grasp] logs: $RUN"; }
trap finish EXIT
[ "$REUSE" = 1 ] || bash "$WS/scripts/observe.sh"
OBS="$(cat "$WS/vision/latest_observation.txt")"
AGE=$(( $(date +%s) - $(stat -c %Y "$OBS/objects_fused.json") ))
[ "$AGE" -le 120 ] || { echo "Observation is ${AGE}s old; run without --reuse-observation"; exit 1; }
rm -f "$SIM/logs/pool2-targets.json"; cp "$OBS/objects_fused.json" "$SIM/logs/pool2-targets.json"
# If no grasp exists with the body straight, turn the waist toward the object (the archive planner
# supports --waist-angle; the mouse at the far left needed 0.3 rad).
SIGN=$("$PY" -c "import json;t=json.load(open('$SIM/logs/pool2-targets.json'));o=[o for o in t['objects'] if o['name']=='$OBJ'];print(-1 if o and o[0]['approximate_body_center_pelvis_m'][1]<0 else 1)")
PLANNED=0
for w in ${WAIST_ANGLES:-0 0.3 0.15 0.45}; do
  WA=$(LC_ALL=C awk "BEGIN{print $SIGN*$w}")  # C locale: a Russian locale prints -0,3
  echo "[grasp] planning with waist angle $WA" | tee -a "$RUN/planning.log"
  if rosx "python3 /nssr_sim/windows-support/plan_pool2_grasp.py --object $OBJ --side auto --waist-angle $WA 2>&1" | tee -a "$RUN/planning.log"; then
    PLANNED=1; break
  fi
done
[ "$PLANNED" = 1 ] || { echo "[grasp] no feasible grasp at any waist angle; arms were not moved"; exit 1; }
[ "$PLAN_ONLY" = 1 ] && { echo "[grasp] plan only, arms not moved"; exit 0; }
# Snapshots of earlier attempts must not end up in this attempt's log folder.
rosx "cd /nssr_sim/logs && rm -f pool2-before-grasp* pool2-high-approach* pool2-beside* pool2-position* pool2-closed* pool2-lift* pool2-held* pool2-grasp-verification.json"
for stage in approach beside position close lift hold; do
  echo "[grasp] stage $stage"
  rosx "python3 /nssr_sim/windows-support/grasp_pool2.py $stage 2>&1" | tee -a "$RUN/execution.log"
done
"$PY" "$WS/vision/verify_pool2_grasp.py" | tee "$RUN/verification.log"
# Final verdict from the fingers and thumb (catches camera false positives and inconclusive labels).
"$PY" "$WS/vision/hand_holding.py" | tee -a "$RUN/verification.log" || true
