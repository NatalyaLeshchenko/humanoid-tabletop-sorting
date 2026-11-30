#!/bin/bash
# Team 012 solution entry point (official format): sorts the table with ROS 2 only and publishes /sim/task/done.
# Reads the task from /sim/task; sort2/sort3 are solved, other tasks finish immediately.
set -e
cd "$(dirname "$0")"
export NSSR_SOLUTION=1 PYTHONUTF8=1 HACK_FAST="${HACK_FAST:-1.4}"
# Working tree for the ROS-side scripts (paths kept from the development setup): logs, frames, robot model.
mkdir -p /nssr_sim/logs /nssr_sim/datasets /nssr_sim/windows-support /nssr_sim/assets/robots/tiangong_pro
cp assets/tiangong_pro_with_hands.urdf /nssr_sim/assets/robots/tiangong_pro/
ln -sfn /nssr_sim nssr-uwt-polygon
exec bash scripts/run_fast.sh   # scripts/run_all.sh is the slower staged variant of the same pipeline
