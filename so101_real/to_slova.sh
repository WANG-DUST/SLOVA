#!/bin/bash
exec ~/miniconda3/envs/lerobot/bin/python -I "$(dirname "$0")/to_slova.py" "$@"
