#!/usr/bin/env python3
import os
import select
import sys
import termios
import time

PING, READ = 0x01, 0x02


def checksum(body):
    return (~sum(body)) & 0xFF


def packet(sid, instr, params=()):
    body = [sid, len(params) + 2, instr, *params]
    return bytes([0xFF, 0xFF, *body, checksum(body)])


def open_port(path):
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    attrs = termios.tcgetattr(fd)
    attrs[0] = attrs[1] = attrs[3] = 0
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[4] = attrs[5] = termios.B1000000
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    termios.tcflush(fd, termios.TCIOFLUSH)
    return fd


def parse(buf, sent):
    pkts, i = [], 0
    while True:
        k = buf.find(b"\xff\xff", i)
        if k < 0:
            return pkts
        while k + 2 < len(buf) and buf[k + 2] == 0xFF:
            k += 1
        if k + 4 > len(buf):
            return pkts
        end = k + 4 + buf[k + 3]
        if end > len(buf):
            return pkts
        if checksum(buf[k + 2:end - 1]) == buf[end - 1]:
            if buf[k:end] != sent:
                pkts.append((buf[k + 2], buf[k + 4], buf[k + 5:end - 1]))
            i = end
        else:
            i = k + 1


def txrx(fd, sent, timeout=0.03):
    termios.tcflush(fd, termios.TCIFLUSH)
    os.write(fd, sent)
    buf, deadline = b"", time.monotonic() + timeout
    while time.monotonic() < deadline:
        if select.select([fd], [], [], 0.002)[0]:
            try:
                buf += os.read(fd, 256)
            except BlockingIOError:
                pass
    return parse(buf, sent)


def read(fd, sid, addr, n):
    reply = [p for p in txrx(fd, packet(sid, READ, (addr, n))) if p[0] == sid and len(p[2]) == n]
    return reply[0] if reply else None


def main():
    fd = open_port(sys.argv[1])
    found = []
    for sid in range(0, 21):
        if not [p for p in txrx(fd, packet(sid, PING)) if p[0] == sid]:
            continue
        found.append(sid)
        state = read(fd, sid, 56, 8)
        torque = read(fd, sid, 40, 1)
        if not state:
            print(f"id={sid:2d}  answered PING, READ failed")
            continue
        _, err, d = state
        print(f"id={sid:2d}  err=0x{err:02x}  position={d[0] | d[1] << 8:4d}  voltage={d[6] / 10:.1f}V  "
              f"temp={d[7]}C  torque={'on' if torque and torque[2][0] else 'off'}")
    os.close(fd)
    print(f"responding ids: {found}" if found else "no servo answered at 1 Mbps (servo power off?)")


if __name__ == "__main__":
    main()
