#!/bin/bash
# Look at the table from 7 head views, detect (YOLO), localize by RGB-D, fuse views. Arms do not move.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ID="pool2_observation_$(date +%Y%m%d_%H%M%S)"
rosx "OBSERVE_VIEWS=${OBSERVE_VIEWS:-5} python3 /nssr_sim/windows-support/observe_pool2.py --output /nssr_sim/datasets/$ID"
HOST="$WS/nssr-uwt-polygon/datasets/$ID"
PRED="$WS/vision/observations/$ID/predictions"; LOC="$WS/vision/observations/$ID/localization"
"$PY" "$WS/vision/predict_pool2.py" --source "$HOST" --output "$PRED"
"$PY" "$WS/vision/localize_pool2.py" --predictions "$PRED/summary.json" --output "$LOC"
"$PY" "$WS/vision/fuse_localization.py" --input "$LOC/summary.json"
echo "$LOC" > "$WS/vision/latest_observation.txt"
echo "[observe] saved: $LOC/objects_fused.json"
