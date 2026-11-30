#!/bin/bash
# Shared settings for the Linux port of the archive's Windows pool-2 pipeline.
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"          # this folder (~/ros_hack or /solution)
export PYTHONUTF8=1
if [ -n "${NSSR_SOLUTION:-}" ]; then
  # Official solution container: everything runs here, ROS 2 settings come from the container.
  SIM=/nssr_sim; PY=/usr/bin/python3
  rosx() { bash -c "export PYTHONPATH=/nssr_sim/windows-support:\${PYTHONPATH:-}; cd /nssr_sim; $*"; }
  return 0 2>/dev/null || true
fi
SIM="${SIM_ROOT:-$HOME/nssr-polygon}"                           # simulator repo, mounted as /nssr_sim
CONTAINER="${SIM_CONTAINER:-nssr-sim}"
PY="$WS/venv/bin/python"
# Run a command inside the simulator container with the hackathon ROS settings.
rosx() {
  docker exec "$CONTAINER" bash -c "source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=146; \
export FASTRTPS_DEFAULT_PROFILES_FILE=/nssr_sim/hackathon/docker/fastdds_hack.xml; \
export PYTHONPATH=/nssr_sim/windows-support:\${PYTHONPATH:-}; cd /nssr_sim; $*"
}
