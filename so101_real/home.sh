#!/bin/bash
set -e
source "$(dirname "$0")/env.sh"
python - "$FOLLOWER_PORT" "$FOLLOWER_ID" "$(dirname "$0")/home_pose.json" "${1:-3}" <<'PY'
import json
import logging
import sys

from lerobot.common.control_utils import follower_smooth_move_to
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

logging.disable(logging.WARNING)
port, robot_id, pose_file, duration_s = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
home = json.load(open(pose_file))
robot = SO101Follower(SO101FollowerConfig(port=port, id=robot_id, disable_torque_on_disconnect=False))
robot.connect()
obs = robot.get_observation()
current = {k: float(obs[k]) for k in home}
follower_smooth_move_to(robot, current, home, duration_s=duration_s)
robot.disconnect()
print("The arm is back at the start pose.")
PY
