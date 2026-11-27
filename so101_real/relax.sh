#!/bin/bash
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
python3 -I - "$HERE/tools/feetech_probe.py" "$FOLLOWER_PORT" <<'PY'
import importlib.util
import os
import sys

spec = importlib.util.spec_from_file_location("fp", sys.argv[1])
fp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fp)
WRITE, TORQUE_ENABLE = 0x03, 40
fd = fp.open_port(sys.argv[2])
status = {}
for sid in range(1, 7):
    for _ in range(3):
        fp.txrx(fd, fp.packet(sid, WRITE, (TORQUE_ENABLE, 0)))
        reply = fp.read(fd, sid, TORQUE_ENABLE, 1)
        if reply and reply[2][0] == 0:
            status[sid] = "off"
            break
    else:
        status[sid] = "NO REPLY"
os.close(fd)
print("servo torque: " + "  ".join(f"{sid}={s}" for sid, s in status.items()))
if all(s == "off" for s in status.values()):
    print("Torque is off on all servos; the arm can now be moved by hand.")
else:
    print("Some servos did not reply; check the arm's power and servo cables.")
PY
