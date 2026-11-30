#!/bin/bash
# Carry the verified held object to the tray of its category and release it there
# (port of the "holding verified object" branch of windows/pool2-pick-and-place.ps1).
#   bash scripts/deliver.sh wilton
# The tray comes from /sim/task (categories), found by the cameras; nothing is hardcoded.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
OBJ="${1:?object name}"
cp "$WS"/windows/*.py "$WS"/windows/*.json "$SIM/windows-support/"
LOGS="$SIM/logs"
LAST="$(ls -td "$LOGS"/grasp-test-*-"$OBJ" 2>/dev/null | head -1)"
[ -n "$LAST" ] || { echo "No grasp-test folder for $OBJ; run grasp.sh first"; exit 1; }
RUN="$LAST/delivery-$(date +%H%M%S)"; mkdir -p "$RUN"
finish() { cp "$LOGS"/pool2-* "$RUN"/ 2>/dev/null || true; echo "[deliver] logs: $RUN"; }
trap finish EXIT
# Only an object whose lift and hold were verified by RGB-D, and not released since, may be carried.
"$PY" - "$LOGS" "$OBJ" <<'EOF'
import json, sys, pathlib
logs = pathlib.Path(sys.argv[1]); proof = logs / 'pool2-grasp-verification.json'
if not proof.exists():
    sys.exit('No grasp verification found; run grasp.sh first.')
v = json.loads(proof.read_text())
if not v.get('success') or v.get('object') != sys.argv[2]:
    sys.exit(f'No verified grasp of {sys.argv[2]} is being held; run grasp.sh first.')
for name in ('pool2-released-grip.json', 'pool2-delivery-released-state.json'):
    p = logs / name
    if p.exists() and p.stat().st_mtime > proof.stat().st_mtime:
        sys.exit('This verified object has already been released.')
EOF
echo "[deliver] measuring the held object"
"$PY" "$WS/vision/held_payload_geometry.py" | tee "$RUN/payload.log"
echo "[deliver] looking at the destination tray"
rosx "python3 /nssr_sim/windows-support/observe_tray.py 2>&1" | tee "$RUN/tray.log"
"$PY" "$WS/vision/localize_tray.py" | tee -a "$RUN/tray.log"
abort_carry() {
  # A carry stage failed after the arm started moving: open the hand where it is (over the tray when
  # placing), retrace to the start of the transfer, straighten the waist, return the arm home.
  echo "[deliver] carry stopped at $1: opening the hand and returning the arm"
  rosx "python3 /nssr_sim/windows-support/deliver_pool2.py abort 2>&1" | tee -a "$RUN/execution.log" || true
  rosx "python3 /nssr_sim/windows-support/grasp_pool2.py home 2>&1" | tee -a "$RUN/execution.log" || true
  exit 3
}
echo "[deliver] stage plan"
rosx "python3 /nssr_sim/windows-support/deliver_pool2.py plan 2>&1" | tee -a "$RUN/execution.log"
for stage in raise transfer place release withdraw; do
  echo "[deliver] stage $stage"
  rosx "python3 /nssr_sim/windows-support/deliver_pool2.py $stage 2>&1" | tee -a "$RUN/execution.log" || abort_carry "$stage"
  case "$stage" in
    raise|transfer) "$PY" "$WS/vision/verify_carry.py" "$stage" | tee -a "$RUN/carry.log" || abort_carry "$stage check" ;;
  esac
done
# The hand is already open: return the arm and waist even if the camera check is inconclusive,
# otherwise the next observation starts with the body still turned to the tray.
VERIFIED=1
"$PY" "$WS/vision/verify_pool2_delivery.py" | tee "$RUN/verification.log" || VERIFIED=0
echo "[deliver] returning the empty arm"
rosx "python3 /nssr_sim/windows-support/deliver_pool2.py return 2>&1" | tee -a "$RUN/execution.log"
rosx "python3 /nssr_sim/windows-support/grasp_pool2.py home 2>&1" | tee -a "$RUN/execution.log"
if [ "$VERIFIED" = 1 ]; then
  echo "[deliver] $OBJ placed and confirmed by RGB-D"
else
  echo "[deliver] $OBJ released over the tray, but the cameras could not confirm it is inside"; exit 2
fi
