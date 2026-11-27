#!/bin/bash
set -e
source "$(dirname "$0")/env.sh"
export FOLLOWER_PORT FOLLOWER_ID CAM_TOP CAM_WRIST
cd "$(dirname "$0")"
FROZEN=()
if { [ "$1" = try ] || [ "$1" = eval ]; } && [[ " $* " != *" --dry-run "* ]]; then
    for u in $(systemctl --user list-units --type=service --state=active --no-legend --plain 'so101-train*' | awk '{print $1}'); do
        systemctl --user freeze "$u" && FROZEN+=("$u")
    done
    if [ ${#FROZEN[@]} -gt 0 ]; then
        trap 'systemctl --user thaw "${FROZEN[@]}" && echo "training resumed"' EXIT
        echo "training paused (${FROZEN[*]}) so that the robot run has the GPU; it resumes automatically afterwards"
    fi
fi
python slova_robot.py "$@"
