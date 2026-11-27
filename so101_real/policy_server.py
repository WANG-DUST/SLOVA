import argparse, os, signal, socket, sys, time
from pathlib import Path

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CODE = Path(__file__).resolve().parent.parent / "slova"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE))
import hydra
from omegaconf import OmegaConf

import utils
from policy_ipc import SOCKET_PATH, recv, send


class Policy:
    def __init__(self, run_dir, snapshot=None, max_steps=900, device="cuda"):
        run_dir = Path(run_dir).resolve()
        cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
        snaps = sorted((run_dir / "snapshot").glob("*.pt"), key=lambda p: int(p.stem))
        snap = run_dir / "snapshot" / f"{snapshot}.pt" if snapshot is not None else snaps[-1]
        payload = torch.load(snap, map_location=device)
        obs_shape = {k: (3, 128, 128) for k in cfg.suite.pixel_keys}
        obs_shape[cfg.suite.proprio_key] = (6,)
        obs_shape[cfg.suite.feature_key] = (6,)
        cfg.agent.obs_shape = obs_shape
        cfg.agent.action_shape = [6]
        cfg.suite.task_make_fn.max_episode_len = max_steps
        cfg.suite.task_make_fn.max_state_dim = 6
        cfg.device = device
        cwd = os.getcwd()
        os.chdir(CODE)
        try:
            self.agent = hydra.utils.instantiate(cfg.agent)
        finally:
            os.chdir(cwd)
        self.use_ema = bool(cfg.agent.use_policy_ema)
        self.agent.load_snapshot(payload, eval=True, use_ema=self.use_ema)
        self.agent.max_episode_len = max_steps
        self.stats = payload["stats"]
        self.global_step = int(payload["_global_step"])
        data = Path(cfg.suite.data_dir) / cfg.suite.task.suite
        self.embs = {}
        for scene in cfg.suite.task.tasks:
            for names in scene.values():
                for n in names:
                    with h5py.File(data / f"{n}.h5", "r") as f:
                        self.embs[n] = f["task_emb"][()]
        self.run_dir, self.snapshot, self.max_steps, self.data_dir = str(run_dir), str(snap), max_steps, str(data)
        self.task, self.step = None, 0
        self.reset(next(iter(self.embs)))
        z = np.zeros((3, 128, 128), np.uint8)
        for _ in range(3):
            self.act(z, z, np.zeros(6, np.float32))
        self.task, self.step = None, 0
        self.agent.buffer_reset()

    def reset(self, task):
        if task not in self.embs:
            raise KeyError(f"unknown task {task}; available: {list(self.embs)}")
        self.agent.buffer_reset()
        self.task, self.step = task, 0

    def act(self, top, wrist, state):
        if self.step >= self.max_steps:
            raise RuntimeError(f"reached max_steps={self.max_steps}; send reset")
        obs = {"pixels": top, "pixels_egocentric": wrist, "proprioceptive": state.astype(np.float32)}
        with torch.no_grad(), utils.eval_mode(self.agent):
            a = self.agent.act(obs, {"task_emb": self.embs[self.task]}, self.stats,
                               self.step, self.global_step, eval_mode=True)
        self.step += 1
        return np.asarray(a, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=run directory, e.g. plus=runs/plus_20261024_180147")
    ap.add_argument("--snapshot", type=int, default=None, help="default: the latest checkpoint")
    ap.add_argument("--max-steps", type=int, default=900, help="maximum steps per episode (900 = 30 s at 30 Hz)")
    a = ap.parse_args()
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    pols = {}
    for spec in a.runs:
        name, run = spec.split("=", 1)
        pols[name] = Policy(run, a.snapshot, a.max_steps)
        p = pols[name]
        print(f"[{name}] {Path(p.snapshot).relative_to(Path(p.run_dir).parent)}  step {p.global_step}  "
              f"EMA={'on' if p.use_ema else 'off'}  {len(p.embs)} tasks", flush=True)
    if os.path.exists(SOCKET_PATH):
        os.unlink(SOCKET_PATH)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(SOCKET_PATH)
    srv.listen(1)
    print(f"policy server ready: {SOCKET_PATH} (Ctrl+C to stop)", flush=True)
    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                while True:
                    try:
                        meta, arr = recv(conn)
                    except ConnectionError:
                        break
                    try:
                        cmd = meta["cmd"]
                        if cmd == "info":
                            send(conn, {"ok": True, "policies": {
                                k: dict(run=p.run_dir, snapshot=p.snapshot, step=p.global_step, ema=p.use_ema,
                                        tasks=list(p.embs), max_steps=p.max_steps, data=p.data_dir)
                                for k, p in pols.items()}})
                        elif cmd == "reset":
                            pols[meta["policy"]].reset(meta["task"])
                            send(conn, {"ok": True})
                        elif cmd == "act":
                            t0 = time.perf_counter()
                            act = pols[meta["policy"]].act(arr["top"], arr["wrist"], arr["state"])
                            send(conn, {"ok": True, "ms": (time.perf_counter() - t0) * 1e3}, {"action": act})
                        else:
                            send(conn, {"ok": False, "error": f"unknown command {cmd}"})
                    except ConnectionError:
                        break
                    except Exception as e:
                        try:
                            send(conn, {"ok": False, "error": f"{type(e).__name__}: {e}"})
                        except ConnectionError:
                            break
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
        if os.path.exists(SOCKET_PATH):
            os.unlink(SOCKET_PATH)


if __name__ == "__main__":
    main()
