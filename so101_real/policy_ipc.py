import json
import struct

import numpy as np

SOCKET_PATH = "/tmp/so101_policy.sock"


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("connection closed by peer")
        buf += chunk
    return bytes(buf)


def send(sock, meta, arrays=None):
    arrays = {k: np.ascontiguousarray(v) for k, v in (arrays or {}).items()}
    spec = [{"name": k, "dtype": v.dtype.str, "shape": list(v.shape)} for k, v in arrays.items()]
    head = json.dumps({"meta": meta, "arrays": spec}).encode()
    body = b"".join(v.tobytes() for v in arrays.values())
    sock.sendall(struct.pack(">II", len(head), len(body)) + head + body)


def recv(sock):
    hl, bl = struct.unpack(">II", _recv_exact(sock, 8))
    head = json.loads(_recv_exact(sock, hl))
    body = _recv_exact(sock, bl)
    arrays, off = {}, 0
    for s in head["arrays"]:
        dt = np.dtype(s["dtype"])
        n = int(np.prod(s["shape"], dtype=np.int64)) * dt.itemsize
        arrays[s["name"]] = np.frombuffer(body, dtype=dt, count=n // dt.itemsize, offset=off).reshape(s["shape"]).copy()
        off += n
    return head["meta"], arrays
