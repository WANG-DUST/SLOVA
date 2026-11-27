#!/bin/bash
set -e
source "$(dirname "$0")/env.sh"
DISPLAY_ARGS=()
if [ "${SHOW:-0}" = "1" ]; then
  DISPLAY_ARGS=(--display_data=true --display_compressed_images=true --fps=30)
fi
lerobot-teleoperate "${ROBOT_ARGS[@]}" "${TELEOP_ARGS[@]}" "${DISPLAY_ARGS[@]}" "$@"
