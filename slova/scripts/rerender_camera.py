import argparse, os, sys, time
import numpy as np
import h5py

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import robosuite.utils.transform_utils as T
from libero.libero.envs import OffScreenRenderEnv
from libero.libero import get_libero_path, benchmark

SRC = "/path/to/data_root/expert_demos/libero/libero_90"


def lookat_quat(p, c, up=np.array([0.0, 0.0, 1.0])):
    f = c - p
    f = f / np.linalg.norm(f)
    z = -f
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return T.convert_quat(T.mat2quat(np.stack([x, y, z], axis=1)), to="wxyz")


def axis_rot(axis, angle):
    import robosuite.utils.transform_utils as T

    axis = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(axis)
    if n < 1e-9 or abs(angle) < 1e-12:
        return np.eye(3)
    return T.quat2mat(T.axisangle2quat(axis / n * angle))


def orbit_offset(v, daz, dele, scale):
    v = axis_rot(np.array([0.0, 0.0, 1.0]), daz) @ np.asarray(v, dtype=np.float64)
    ax = np.cross(np.array([0.0, 0.0, 1.0]), v)
    if np.linalg.norm(ax) > 1e-6:
        v = axis_rot(ax, dele) @ v
    return v * scale


def workspace_center(sim):
    pos = []
    for j in range(sim.model.njnt):
        if int(sim.model.jnt_type[j]) == 0:
            a = int(sim.model.jnt_qposadr[j])
            pos.append(np.array(sim.data.qpos[a:a + 3], dtype=np.float64))
    return np.mean(pos, axis=0) if pos else None


def orbit_center(sim, cid, p0, q0):
    fwd = -T.quat2mat(T.convert_quat(q0, to="xyzw"))[:, 2]
    w = workspace_center(sim)
    t = float(np.dot(w - p0, fwd)) if w is not None else 0.95
    return p0 + float(np.clip(t, 0.5, 1.6)) * fwd


def build_env(task, size):
    bm = benchmark.get_benchmark_dict()["libero_90"]()
    names = bm.get_task_names()
    assert task in names, task
    t = bm.get_task(names.index(task))
    bddl = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
    return OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=size,
                              camera_widths=size)


def process_task(task, out_dir, args, rng):
    src = os.path.join(SRC, f"{task}.h5")
    dst = os.path.join(out_dir, f"{task}.h5")
    if os.path.exists(dst) and not args.overwrite:
        print(f"  [skip] {task}", flush=True)
        return 0
    env = build_env(task, args.size)
    env.reset()
    sim = env.env.sim
    cid = sim.model.camera_name2id("agentview")
    fovy = float(sim.model.cam_fovy[cid])
    p_ref = np.array(sim.model.cam_pos[cid], dtype=np.float64).copy()
    q_ref = np.array(sim.model.cam_quat[cid], dtype=np.float64).copy()

    n_frames = 0
    tmp = dst + ".tmp"
    with h5py.File(src, "r") as fi, h5py.File(tmp, "w") as fo:
        for k in fi.keys():
            if not isinstance(fi[k], h5py.Group):
                fo.create_dataset(k, data=np.asarray(fi[k]))
        for demo in [k for k in fi.keys() if isinstance(fi[k], h5py.Group)]:
            gi = fi[demo]
            S = np.asarray(gi["states"], dtype=np.float64)
            sim.model.cam_pos[cid] = p_ref
            sim.model.cam_quat[cid] = q_ref
            env.regenerate_obs_from_state(S[0])
            c = orbit_center(sim, cid, p_ref, q_ref)

            if args.canonical:
                daz = dele = 0.0
                scale = 1.0
            else:
                daz = np.deg2rad(rng.uniform(-args.az, args.az))
                dele = np.deg2rad(rng.uniform(-args.el, args.el))
                scale = 1.0 + rng.uniform(-args.rad, args.rad)
                c = c + rng.normal(0.0, args.lookat, 3)
            p = c + orbit_offset(p_ref - c, daz, dele, scale)
            q = lookat_quat(p, c)
            sim.model.cam_pos[cid] = p
            sim.model.cam_quat[cid] = q
            sim.forward()

            pix = np.empty((len(S), args.size, args.size, 3), dtype=np.uint8)
            for i in range(len(S)):
                obs = env.regenerate_obs_from_state(S[i])
                pix[i] = obs["agentview_image"][::-1]
            n_frames += len(S)

            go = fo.create_group(demo)
            for k in gi.keys():
                if k == "pixels":
                    go.create_dataset("pixels", data=pix, compression=None)
                else:
                    go.create_dataset(k, data=np.asarray(gi[k]))
            go.create_dataset("cam_pos", data=p.astype(np.float32))
            go.create_dataset("cam_quat", data=np.asarray(q, dtype=np.float32))
            go.create_dataset("cam_fovy", data=np.float32(fovy))
            go.create_dataset("cam_lookat", data=np.asarray(c, dtype=np.float32))
    os.replace(tmp, dst)
    env.close()
    del env
    return n_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--az", type=float, default=30.0, help="azimuth half-range, deg")
    ap.add_argument("--el", type=float, default=12.0, help="elevation half-range, deg")
    ap.add_argument("--rad", type=float, default=0.10, help="radius fractional half-range")
    ap.add_argument("--lookat", type=float, default=0.02, help="aim-point jitter sigma, m")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--canonical", action="store_true",
                    help="re-render at the unperturbed pose (pipeline control)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tasks = sorted(f[:-3] for f in os.listdir(SRC) if f.endswith(".h5"))
    if args.limit:
        tasks = tasks[: args.limit]
    mine = [t for i, t in enumerate(tasks) if i % args.nshard == args.shard]
    print(f"shard {args.shard}/{args.nshard}: {len(mine)} / {len(tasks)} tasks", flush=True)

    t0 = time.time()
    total = 0
    for j, task in enumerate(mine):
        n = process_task(task, args.out, args, np.random.default_rng(
            args.seed * 100003 + hash(task) % 100003))
        total += n
        el = time.time() - t0
        rate = total / max(el, 1e-6)
        print(f"  [{j+1}/{len(mine)}] {task[:52]:54s} {n:>6d} frames  "
              f"total {total} frames  {rate:.0f} frames/s  elapsed {el/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
