#!/bin/bash
set -e
cd "$(dirname "$0")"
exec ~/miniconda3/envs/slova/bin/python policy_server.py "$@"
