#!/bin/bash
exec ~/miniconda3/envs/lerobot/bin/python -I "$(dirname "$0")/qc_r8.py" "$@"
