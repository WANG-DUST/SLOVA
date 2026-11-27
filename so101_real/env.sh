source ~/miniconda3/etc/profile.d/conda.sh
conda activate lerobot

FOLLOWER_PORT=/path/to/follower_port
LEADER_PORT=/path/to/leader_port

FOLLOWER_ID=my_follower
LEADER_ID=my_leader

CAM_TOP=/path/to/top_camera
CAM_WRIST=/path/to/wrist_camera
CAMERAS="{ top: {type: opencv, index_or_path: $CAM_TOP, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: $CAM_WRIST, width: 640, height: 480, fps: 30} }"

HOLD_ON_EXIT=(--robot.disable_torque_on_disconnect=false)
ROBOT_ARGS=(--robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" --robot.cameras="$CAMERAS" "${HOLD_ON_EXIT[@]}")
TELEOP_ARGS=(--teleop.type=so101_leader --teleop.port="$LEADER_PORT" --teleop.id="$LEADER_ID")

DATASET_USER=local
