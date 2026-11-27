#!/bin/bash
set -e
source "$(dirname "$0")/env.sh"
NAME=${1:?usage: ./record.sh <dataset> <episodes> "<task description in English>"}
NUM=${2:?give the number of episodes to record}
TASK=${3:?give the task description in English}
DIR=~/.cache/huggingface/lerobot/$DATASET_USER/$NAME
if [ -e "$DIR" ] && [[ " ${*:4} " != *" --resume=true "* ]]; then
  echo "Dataset $NAME already exists ($DIR). Use another name, or add --resume=true to keep recording into it."
  exit 1
fi
lerobot-record "${ROBOT_ARGS[@]}" "${TELEOP_ARGS[@]}" \
  --dataset.repo_id="$DATASET_USER/$NAME" \
  --dataset.root="$DIR" \
  --dataset.no_stamp=true \
  --dataset.num_episodes="$NUM" \
  --dataset.single_task="$TASK" \
  --dataset.episode_time_s="${EPISODE_TIME:-20}" \
  --dataset.reset_time_s="${RESET_TIME:-15}" \
  --dataset.push_to_hub=false \
  "${@:4}"
