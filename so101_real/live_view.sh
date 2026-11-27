#!/bin/bash
source "$(dirname "$0")/env.sh" >/dev/null
export CAM_TOP CAM_WRIST
exec ~/miniconda3/envs/mode/bin/python -I "$(dirname "$0")/live_view.py" "$@"
