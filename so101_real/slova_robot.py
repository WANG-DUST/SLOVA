import argparse, csv, itertools, json, os, random, select, socket, sys, time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from policy_ipc import SOCKET_PATH, recv, send

IMG, FPS = 128, 30
CAP_JOINT, CAP_GRIPPER = 35.0, 45.0
OUTCOMES = {"s": "success", "n": "near miss (on the container rim / half outside)", "g": "grasp failed (missed, or dropped after lifting)",
            "w": "wrong source (grasped another object)", "c": "wrong container", "k": "knocked over (knocked the object over)",
            "f": "other failure (stuck, erratic, timeout)", "r": "void, redo (operator error or interference; not counted)"}
def is_bowl(task):
    return "bowl_on_" in task


def bowl_source(task, other=False):
    left = ("lbowl_on_rbowl" in task) != other
    return "on the arm's left (right of the image)" if left else "on the arm's right (left of the image)"


def bowl_hint(task):
    other = bowl_source(task, other=True)
    return (f"  Bowl-stacking criteria: success = picked up the bowl {bowl_source(task)} + it sits firmly inside the other bowl + released"
            f" (the lower bowl may be pushed as long as it does not flip)\n"
            f"           w = picked up the bowl {other}   n = resting tilted on the rim, not inside   c = right bowl but not placed on the other   k = a bowl flipped over\n"
            f"           hesitating between the bowls without grasping either = f, note 'between bowls'; if the lower bowl is clearly pushed, note 'pushed about X cm'")


def draw_placements(task, trials, seed):
    if not task.startswith("r8_"):
        return [None] * trials
    import placement as P
    r = random.Random(f"eval|{seed}|{task}")
    if is_bowl(task):
        return [dict(bowls=P.draw_bowls(r)) for _ in range(trials)]
    perms = []
    while len(perms) < trials:
        perms += r.sample(P.PERMS, len(P.PERMS))
    perms = perms[:trials]
    return [dict(perm=list(p), offsets={o: P.draw_obj(r) for o in p}) for p in perms]


def placement_text(pl):
    import placement as P
    if "bowls" in pl:
        return P.bowls_text(pl["bowls"])
    return "\n".join(f"   slot {slot}: {P.OBJ[o]}" + (f"  {P.offset_text(**pl['offsets'][o])}" if "offsets" in pl else "")
                     for slot, o in enumerate(pl["perm"], 1))


NAMES = {"plus": "SLOVA", "base": "baseline"}
PLACE_LEGEND = "left/right = the arm's left/right (mirrored in the image)  far/near = away from/toward the arm  distances in cm from the marker  orientation unchanged"


class Scene1Arrangement:
    def __init__(self, bg=HERE / "check" / "r8_scene1_bg.png"):
        self.bg = cv2.imread(str(bg)).astype(np.float32)

    def check(self, rgb, perm):
        import placement as P
        from qc_r8 import arrangement
        seen = arrangement(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), self.bg)
        if seen is None:
            return False, "cannot identify the three objects (which slot holds the sponge, the toothpaste and the face wash): is something in the way, or is one missing?", dict(arrangement=None)
        if tuple(seen) != tuple(perm):
            want = " / ".join(f"slot {s} {P.OBJ[o]}" for s, o in enumerate(perm, 1))
            now = " / ".join(f"slot {s} {P.OBJ[o]}" for s, o in enumerate(seen, 1))
            return False, f"wrong arrangement: expected {want}; currently looks like {now}", dict(arrangement=list(seen))
        return True, "", dict(arrangement=list(seen))


FIELDS =["trial", "round", "task", "label", "outcome", "outcome_text", "note", "seconds", "steps", "ended_by",
          "loop_med_ms", "loop_p95_ms", "loop_max_ms", "infer_med_ms", "clamped_steps", "top_brightness", "video",
          "finished_at", "placement", "bowl_check"]


def prep(rgb):
    return np.ascontiguousarray(cv2.resize(rgb, (IMG, IMG), interpolation=cv2.INTER_AREA).transpose(2, 0, 1))


class Norm:
    def __init__(self, run_dir):
        st = json.load(open(Path(run_dir) / "norm_stats.json"))
        self.fps = int(st.get("fps", FPS))
        if FPS % self.fps:
            sys.exit(f"this policy runs at {self.fps} Hz and the control loop at {FPS} Hz; the loop rate must be a multiple of it (30 / 15 / 10 Hz are supported)")
        self.every = FPS // self.fps
        self.joints, self.lo, self.hi = st["joints"], np.array(st["low"]), np.array(st["high"])

    def norm(self, x):
        return (2 * (np.asarray(x, np.float64) - self.lo) / (self.hi - self.lo) - 1).astype(np.float32)

    def denorm(self, a):
        return (np.clip(np.asarray(a, np.float64), -1, 1) + 1) / 2 * (self.hi - self.lo) + self.lo


class Client:
    def __init__(self):
        self.s = None
        self.connect()

    def connect(self):
        if self.s is not None:
            self.s.close()
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.s.connect(SOCKET_PATH)
        except (FileNotFoundError, ConnectionRefusedError):
            sys.exit("cannot reach the policy server: first run ./serve_policy.sh plus=runs/plus_xxx in another terminal")

    def call(self, meta, arrays=None):
        send(self.s, meta, arrays)
        m, a = recv(self.s)
        if not m.get("ok"):
            raise RuntimeError(m.get("error"))
        return m, a

    def policy(self, name):
        pols = self.call({"cmd": "info"})[0]["policies"]
        if name not in pols:
            sys.exit(f"the policy server has no {name}; it has: {list(pols)}")
        return pols[name]


def stats(xs):
    xs = np.asarray(xs)
    return f"median {np.median(xs):5.1f}  p95 {np.percentile(xs, 95):5.1f}  max {xs.max():5.1f}"


def offline(cli, a):
    import to_slova as tb
    info = cli.policy(a.policy)
    nm = Norm(info["run"])
    print(f"policy {a.policy}: {Path(info['snapshot']).name} (step {info['step']}, EMA={'on' if info['ema'] else 'off'})")
    d = os.path.join(tb.ROOT, a.task)
    eps = tb.episodes_of(d)
    if a.episode not in set(eps.episode_index):
        sys.exit(f"{a.task} has no episode {a.episode} ({len(eps)} episodes, indices {eps.episode_index.min()}-{eps.episode_index.max()})")
    e = eps[eps.episode_index == a.episode].iloc[0]
    dat = tb.data_of(d)
    g = dat[dat.episode_index == a.episode].sort_values("frame_index")
    S, A = np.stack(g["observation.state"]), np.stack(g["action"])
    top, wri = tb.frames_rgb(d, e, "top", size=None), tb.frames_rgb(d, e, "wrist", size=None)
    T = min(len(S), len(top), len(wri))
    idx = np.arange(0, T, nm.every)
    print(f"replaying {a.task} episode {a.episode}: {T} frames ({T / FPS:.1f} s), policy at {nm.fps} Hz → {len(idx)} steps, raw image {top[0].shape}")
    import h5py
    with h5py.File(Path(info["data"]) / f"{a.task}.h5", "r") as f:
        g = next(g for k, g in f.items() if k.startswith("demo_") and g.attrs["source_episode"] == a.episode)
        h_top, h_wri, h_s, h_a = g["pixels"][:], g["pixels_egocentric"][:], g["states"][:], g["actions"][:len(idx)]
    same = sum(np.array_equal(prep(top[t]).transpose(1, 2, 0), h_top[k]) and
               np.array_equal(prep(wri[t]).transpose(1, 2, 0), h_wri[k]) for k, t in enumerate(idx))
    print(f"image preprocessing vs training data, pixel by pixel: {same}/{len(idx)} frames identical" + ("" if same == len(idx) else "  !! mismatch: deployment input differs from training input"))
    ds, da = np.abs(nm.norm(S[idx]) - h_s).max(), np.abs(nm.norm(A[idx]) - h_a).max()
    print(f"joint normalisation vs training data: max state difference {ds:.1e}, max action difference {da:.1e}" + ("" if max(ds, da) < 1e-6 else "  !! mismatch"))
    cli.call({"cmd": "reset", "policy": a.policy, "task": a.task})
    pred, srv, rt = [], [], []
    for t in idx:
        t0 = time.perf_counter()
        m, out = cli.call({"cmd": "act", "policy": a.policy},
                          {"top": prep(top[t]), "wrist": prep(wri[t]), "state": nm.norm(S[t])})
        rt.append((time.perf_counter() - t0) * 1e3)
        srv.append(m["ms"])
        pred.append(nm.denorm(out["action"]))
    err = np.abs(np.array(pred) - A[idx])
    print(f"\nerror of predicted vs recorded actions (degrees; gripper 0-100)")
    print(f"  {'joint':14s} {'mean':>6s} {'median':>6s} {'p95':>6s}")
    for j, n in enumerate(nm.joints):
        print(f"  {n:14s} {err[:, j].mean():6.2f} {np.median(err[:, j]):6.2f} {np.percentile(err[:, j], 95):6.2f}")
    print(f"\nlatency (ms): inference {stats(srv)} | round trip {stats(rt)} | the 30 Hz budget is 33.3")


def make_robot():
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    env = {k: os.environ.get(k) for k in ("FOLLOWER_PORT", "FOLLOWER_ID", "CAM_TOP", "CAM_WRIST")}
    if None in env.values():
        sys.exit("robot/camera settings missing: run through ./run_policy.sh (it sources env.sh)")
    cams = {"top": OpenCVCameraConfig(index_or_path=Path(env["CAM_TOP"]), width=640, height=480, fps=FPS),
            "wrist": OpenCVCameraConfig(index_or_path=Path(env["CAM_WRIST"]), width=640, height=480, fps=FPS)}
    cap = {j: CAP_JOINT for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")}
    cap["gripper"] = CAP_GRIPPER
    return SO101Follower(SO101FollowerConfig(port=env["FOLLOWER_PORT"], id=env["FOLLOWER_ID"], cameras=cams,
                                             max_relative_target=cap, disable_torque_on_disconnect=False))


def go_home(robot):
    from lerobot.common.control_utils import follower_smooth_move_to
    home = json.load(open(HERE / "home_pose.json"))
    now = robot.bus.sync_read("Present_Position")
    cur = {k: float(now[k[:-4]]) for k in home}
    dev = max(abs(cur[k] - home[k]) for k in home if not k.startswith("gripper"))
    follower_smooth_move_to(robot, cur, home, duration_s=max(1.0, dev / 30.0), fps=FPS)


def save_video(frames, path):
    import av
    oc = av.open(str(path), "w")
    vs = oc.add_stream("libx264", rate=FPS, options={"crf": "23", "preset": "veryfast"})
    vs.width, vs.height, vs.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
    for f in frames:
        for p in vs.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
            oc.mux(p)
    for p in vs.encode():
        oc.mux(p)
    oc.close()


def connect_robot(dry_run=False, scene="b8_t01_sponge_bowl"):
    if dry_run:
        return FakeRobot(scene)
    robot = make_robot()
    robot.connect(calibrate=False)
    if not robot.is_calibrated:
        robot.disconnect()
        sys.exit("the calibration stored in the follower's motors differs from the calibration file. Do not recalibrate (the calibration is frozen); find the cause first: was a motor or the driver board replaced?")
    return robot


class FakeRobot:
    def __init__(self, scene="b8_t01_sponge_bowl"):
        import to_slova as tb
        d = os.path.join(tb.ROOT, scene)
        e = tb.episodes_of(d).iloc[0]
        self.top = tb.frames_rgb(d, e, "top", size=None)[0]
        self.wrist = tb.frames_rgb(d, e, "wrist", size=None)[0]
        self.home = json.load(open(HERE / "home_pose.json"))
        self.bus, self.is_calibrated = self, True
        print("[dry-run] no robot: a recorded frame replaces the cameras and actions are not sent to the motors")

    def sync_read(self, _):
        return {k[:-4]: v for k, v in self.home.items()}

    def get_observation(self):
        return {**self.home, "top": self.top, "wrist": self.wrist}

    def send_action(self, action):
        return dict(action)

    def disconnect(self):
        pass


def brightness(chw):
    return float((0.299 * chw[0] + 0.587 * chw[1] + 0.114 * chw[2]).mean())


def check_light(robot, data_dir, tasks):
    import h5py
    ref = []
    for t in tasks:
        with h5py.File(Path(data_dir) / f"{t}.h5", "r") as h:
            ref += [brightness(h[k]["pixels"][0].transpose(2, 0, 1)) for k in h if k.startswith("demo_")]
    cur = brightness(prep(robot.get_observation()["top"]))
    dev = cur / np.mean(ref) - 1
    print(f"top-camera brightness {cur:.1f}; at the start of the recorded episodes {np.mean(ref):.1f} ± {np.std(ref):.1f} (difference {dev * 100:+.1f}%)")
    if abs(dev) > 0.05 and input("!! the lighting differs from the recordings by more than 5% (are the curtains and lights as during recording?). Type y to continue anyway: ").strip().lower() != "y":
        raise SystemExit("stopped: match the lighting to the recordings first")


def flush_stdin():
    if sys.stdin.isatty():
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)


def rollout(robot, cli, policy, task, nm, n, stop_on_enter=False):
    cli.call({"cmd": "reset", "policy": policy, "task": task})
    r = dict(frames=[], loop=[], infer=[], clamps=0, ended="time limit", top0=float("nan"))
    seg_from = seg_to = None
    if stop_on_enter:
        flush_stdin()
    try:
        for t in range(n):
            t0 = time.perf_counter()
            obs = robot.get_observation()
            st = np.array([obs[f"{j}.pos"] for j in nm.joints])
            top, wri = prep(obs["top"]), prep(obs["wrist"])
            if t == 0:
                r["top0"] = brightness(top)
            if t % nm.every == 0:
                m, out = cli.call({"cmd": "act", "policy": policy}, {"top": top, "wrist": wri, "state": nm.norm(st)})
                seg_from = st if seg_to is None else seg_to
                seg_to = nm.denorm(out["action"])
                r["infer"].append(m["ms"])
            tau = (t % nm.every + 1) / nm.every
            p = seg_from + (seg_to - seg_from) * (10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5)
            goal = {f"{j}.pos": float(v) for j, v in zip(nm.joints, p)}
            sent = robot.send_action(goal)
            r["clamps"] += any(abs(sent[k] - goal[k]) > 1e-3 for k in goal)
            r["frames"].append(np.hstack([cv2.resize(obs["top"], (320, 240)), cv2.resize(obs["wrist"], (320, 240))]))
            if stop_on_enter and select.select([sys.stdin], [], [], 0)[0]:
                sys.stdin.readline()
                r["ended"] = "stopped early with Enter"
                break
            dt = time.perf_counter() - t0
            r["loop"].append(dt * 1e3)
            time.sleep(max(0.0, 1 / FPS - dt))
    except KeyboardInterrupt:
        r["ended"] = "Ctrl+C emergency stop"
        cli.connect()
    r["steps"] = len(r["frames"])
    return r


def timing(r):
    if not r["loop"]:
        return "(no step completed)"
    lp, inf = np.array(r["loop"]), np.array(r["infer"])
    s = (f"{np.median(lp):.1f} ms per step (p95 {np.percentile(lp, 95):.1f}, max {lp.max():.0f}), "
         f"inference {np.median(inf):.1f} ms, {r['clamps']} clamped steps")
    if np.median(lp) > 1000 / FPS:
        s += "\n  !! the control loop missed 30 Hz: is another process using the GPU? (run_policy.sh pauses training automatically)"
    return s


def steps_for(seconds, pairs):
    n = int(round(seconds * FPS))
    for info, nm in pairs:
        if -(-n // nm.every) > info["max_steps"]:
            sys.exit(f"too long: the policy server allows at most {info['max_steps']} steps ({info['max_steps'] / nm.fps:.0f} s at {nm.fps} Hz). "
                     "For longer runs start the server with --max-steps")
    return n


def try_run(cli, a):
    info = cli.policy(a.policy)
    if a.task not in info["tasks"]:
        sys.exit(f"no task {a.task}; available: {info['tasks']}")
    nm = Norm(info["run"])
    seconds = a.seconds or 20.0
    n = steps_for(seconds, [(info, nm)])
    print(f"policy {a.policy}: {Path(info['snapshot']).name} (step {info['step']}, EMA={'on' if info['ema'] else 'off'}, "
          f"{nm.fps} Hz{', minimum-jerk interpolation in between' if nm.every > 1 else ''})")
    robot = connect_robot(a.dry_run, scene=a.task)
    try:
        print("homing the arm…")
        go_home(robot)
        input(f"\nset up the scene for task '{a.task}'. Press Enter to start (runs {seconds:.0f} s; Ctrl+C stops at any time)…")
        r = rollout(robot, cli, a.policy, a.task, nm, n)
        print(f"\n{r['ended']}; the arm holds its current pose. {timing(r)}")
        if r["frames"]:
            out_dir = HERE / "rollouts"
            out_dir.mkdir(exist_ok=True)
            path = out_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{a.policy}_{a.task}.mp4"
            save_video(r["frames"], path)
            print(f"video (left: top camera, right: wrist camera): {path}")
        input("\nPress Enter to home the arm (check that its path is clear first)…")
        go_home(robot)
    finally:
        robot.disconnect()


def new_session(d, a, pols):
    if not a.policies:
        sys.exit("a new evaluation needs --policies with the policies to evaluate (their names in the policy server), e.g. --policies plus base")
    missing = [p for p in a.policies if p not in pols]
    if missing:
        sys.exit(f"the policy server has no {missing}; it has: {list(pols)}")
    tasks = pols[a.policies[0]]["tasks"]
    if any(pols[p]["tasks"] != tasks for p in a.policies):
        sys.exit("the evaluated policies have different task lists")
    if a.tasks:
        tasks = [t for t in tasks if any(x in t for x in a.tasks)]
    if a.exclude:
        tasks = [t for t in tasks if not any(x in t for x in a.exclude)]
    if not tasks:
        sys.exit("no task left after --tasks / --exclude")
    if len({is_bowl(t) for t in tasks}) > 1:
        sys.exit("this evaluation mixes bowl-stacking and scene-1 tasks, which would mean switching scenes back and forth. Create two evaluations:\n"
                 "  scene 1         --exclude bowl_on\n  bowl stacking   --tasks bowl_on")
    print(f"tasks to evaluate ({len(tasks)}): {tasks}")
    rng = np.random.default_rng(a.seed)
    labels = [chr(ord("A") + i) for i in range(len(a.policies))]
    key = {lab: a.policies[i] for lab, i in zip(labels, rng.permutation(len(a.policies)))}
    perms = list(itertools.permutations(labels))
    orders = {}
    for task in tasks:
        start = int(rng.integers(len(perms)))
        seq = [perms[(start + i) % len(perms)] for i in range(a.trials)]
        rng.shuffle(seq)
        orders[task] = seq
    places = {t: draw_placements(t, a.trials, a.seed) for t in tasks}
    if a.no_hints:
        places = {t: [dict(perm=p["perm"]) if p and "perm" in p else None for p in v] for t, v in places.items()}
    rows = []
    for rd in range(1, a.trials + 1):
        for task in rng.permutation(tasks):
            pl = places[str(task)][rd - 1]
            for lab in orders[str(task)][rd - 1]:
                rows.append(dict(trial=len(rows) + 1, round=rd, task=str(task), label=str(lab),
                                 placement=json.dumps(pl, ensure_ascii=False) if pl else ""))
    d.mkdir(parents=True, exist_ok=True)
    meta = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), seed=a.seed, trials_per_task=a.trials,
                seconds=a.seconds or 30.0, labels=labels, blind=not a.no_blind, hints=not a.no_hints, dry_run=a.dry_run, tasks=tasks,
                policies={p: {k: pols[p][k] for k in ("run", "snapshot", "step", "ema")} for p in a.policies})
    json.dump(meta, open(d / "session.json", "w"), indent=1, ensure_ascii=False)
    json.dump(key, open(d / "blind_key.json", "w"), indent=1)
    with open(d / "schedule.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["trial", "round", "task", "label", "placement"])
        w.writeheader()
        w.writerows(rows)
    print(f"new evaluation {d}: {len(a.policies)} policies × {len(tasks)} tasks × {a.trials} trials each = {len(rows)} trials")


def ask_outcome():
    menu = "  ".join(f"{k}={v.split(' (')[0]}" for k, v in OUTCOMES.items())
    while True:
        x = input(f"outcome? {menu}: ").strip().lower()
        if x in OUTCOMES:
            print(f"  recorded as: {OUTCOMES[x]}")
            return x
        print("  type one of the letters listed above")


def eval_run(cli, a):
    d = Path(a.session)
    pols = cli.call({"cmd": "info"})[0]["policies"]
    if not (d / "session.json").exists():
        new_session(d, a, pols)
    elif a.policies:
        print(f"({d} exists; continuing with the settings it was started with; --policies / --trials / --seconds / --seed given now are ignored)")
    meta = json.load(open(d / "session.json"))
    key = json.load(open(d / "blind_key.json"))
    if meta["dry_run"] != a.dry_run:
        sys.exit(f"{d} is a {'dry-run' if meta['dry_run'] else 'real-robot'} evaluation, but this run is "
                 f"{'with' if a.dry_run else 'without'} --dry-run: the two kinds of results cannot share a directory")
    for p, v in meta["policies"].items():
        if p not in pols:
            sys.exit(f"the policy server has no {p}. Start it with the settings the evaluation began with: "
                     + " ".join(f"{q}={Path(w['run']).relative_to(HERE)}" for q, w in meta["policies"].items()))
        if pols[p]["snapshot"] != v["snapshot"]:
            sys.exit(f"the checkpoint of {p} differs from the one the evaluation began with: then {v['snapshot']}, now {pols[p]['snapshot']}")
    rows = list(csv.DictReader(open(d / "schedule.csv")))
    res_p, vid_d = d / "results.csv", d / "videos"
    vid_d.mkdir(exist_ok=True)
    done = {int(r["trial"]) for r in csv.DictReader(open(res_p)) if r["outcome"] != "r"} if res_p.exists() else set()
    todo = [r for r in rows if int(r["trial"]) not in done]
    print(f"evaluation {d}: {len(rows)} trials, {len(done)} done, {len(todo)} left.")
    blind = meta.get("blind", True)
    if blind:
        print(f"only the arm labels {'/'.join(meta['labels'])} are shown; which is which is in {d / 'blind_key.json'}, to be opened after the whole evaluation.")
    else:
        print("not blind: the screen shows which policy is running.")
    if not todo:
        print("all done.")
        return
    if a.until_round:
        todo = [r for r in todo if int(r["round"]) <= a.until_round]
        print(f"evaluating up to round {a.until_round} only: {len(todo)} trials left. Run again without --until-round to continue with the later rounds.")
        if not todo:
            return
    norms = {p: Norm(pols[p]["run"]) for p in meta["policies"]}
    n = steps_for(meta["seconds"], [(pols[p], norms[p]) for p in meta["policies"]])
    first = next(iter(meta["policies"]))
    instr = json.load(open(Path(pols[first]["run"]) / "tasks.json"))
    robot = connect_robot(a.dry_run, scene=rows[0]["task"])
    sr = Scene1Arrangement() if any(r["task"].startswith("r8_") and not is_bowl(r["task"]) for r in rows) else None

    def range_check(task, pl):
        if sr is None or not task.startswith("r8_") or is_bowl(task):
            return None
        return sr.check(robot.get_observation()["top"], pl["perm"])
    try:
        print("homing the arm…")
        go_home(robot)
        check_light(robot, pols[first]["data"], sorted({r["task"] for r in rows}))
        if meta.get("hints", True) and any(r.get("placement") for r in rows):
            print(f"\nplacement table (shared by both arms): {PLACE_LEGEND}")
        prev = None
        for r in todo:
            k, lab, task = int(r["trial"]), r["label"], r["task"]
            pol = key[lab]
            pl = json.loads(r["placement"]) if r.get("placement") else None
            while True:
                arm = f"arm {lab}" if blind else NAMES.get(pol, pol)
                print(f"\n──────── trial {k}/{len(rows)} (round {r['round']}) · {arm} ────────")
                print(f"task {task}: '{instr[task]}'")
                if pl is None:
                    print("put any moved objects back on their tape markers; the two face washes must look alike and stand upright." if task.startswith("b8_")
                          else "put the two bowls back near their markers with random offsets of your choice.")
                else:
                    same = prev is not None and prev["task"] == task and prev["round"] == r["round"]
                    if "bowls" in pl or "offsets" in pl:
                        head = "placement (same as the previous trial; repeat the same offsets):" if same else "placement:"
                    else:
                        head = ("arrangement same as the previous trial" if same else "arrangement") + " (offsets of your choice):"
                    print(head + ("\n" if "perm" in pl else "") + placement_text(pl))
                prompt = "Press Enter when set up to start (q and Enter quits; the next run resumes from this trial): "
                while True:
                    x = input(prompt).strip().lower()
                    if x == "q":
                        print("stopped; run the same command again to resume.")
                        return
                    got = range_check(task, pl)
                    if got is None:
                        chk = None
                        break
                    inside, msg, chk = got
                    if inside:
                        print("  arrangement correct")
                        break
                    if x == "y" and prompt.startswith("  Press Enter when set up"):
                        chk["forced"] = True
                        print("  !! running with the current setup (the check failed; recorded as forced in results.csv)")
                        break
                    print(f"  !! {msg}")
                    prompt = "  Press Enter when set up to check again (q quits; type y if the check is wrong and you want to run with the current setup): "
                print(f"  running... once the arm has settled, Enter ends early; Ctrl+C is an emergency stop (at most {meta['seconds']:.0f} s)")
                res = rollout(robot, cli, pol, task, norms[pol], n, stop_on_enter=True)
                ok = res["loop"] and np.median(res["loop"]) <= 1000 / FPS and not res["clamps"]
                print(f"  {res['ended']}: {res['steps'] / FPS:.1f} s. " + ("control loop OK" if ok and blind else timing(res)))
                if is_bowl(task):
                    print(bowl_hint(task))
                outcome = ask_outcome()
                note = input("note (optional, Enter to skip): ").strip()
                video = ""
                if res["frames"]:
                    video = vid_d / f"trial{k:03d}_{lab}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
                    save_video(res["frames"], video)
                lp = np.array(res["loop"] or [np.nan])
                row = dict(trial=k, round=r["round"], task=task, label=lab, outcome=outcome,
                           outcome_text=OUTCOMES[outcome], note=note, seconds=round(res["steps"] / FPS, 2),
                           steps=res["steps"], ended_by=res["ended"], loop_med_ms=round(float(np.median(lp)), 2),
                           loop_p95_ms=round(float(np.percentile(lp, 95)), 2), loop_max_ms=round(float(lp.max()), 1),
                           infer_med_ms=round(float(np.median(res["infer"] or [np.nan])), 2),
                           clamped_steps=res["clamps"], top_brightness=round(res["top0"], 2), video=str(video),
                           finished_at=time.strftime("%Y-%m-%d %H:%M:%S"), placement=r.get("placement", ""),
                           bowl_check=json.dumps(chk, ensure_ascii=False) if chk else "")
                new = not res_p.exists()
                fields = FIELDS if new else next(csv.reader(open(res_p)))
                with open(res_p, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                    if new:
                        w.writeheader()
                    w.writerow(row)
                input("Press Enter to home the arm (check that the gripper is empty and the path is clear): ")
                go_home(robot)
                if outcome != "r":
                    break
            prev = r
        if a.until_round and any(int(r["round"]) > a.until_round for r in rows):
            print(f"\nrounds 1-{a.until_round} done. Results in {res_p}; run again without --until-round to continue with the later rounds.")
            return
        print(f"\nall {len(rows)} trials done. Results in {res_p}")
    finally:
        robot.disconnect()


def main():
    ap = argparse.ArgumentParser(description="Run a trained policy on the SO-101: offline (replay a recorded episode, no robot), try (one run on the robot), eval (blind A/B evaluation)")
    ap.add_argument("mode", choices=["offline", "try", "eval"])
    ap.add_argument("--policy", help="offline / try: which policy of the policy server to use")
    ap.add_argument("--task", help="offline / try: task name, e.g. r8_t01_sponge_bowl")
    ap.add_argument("--episode", type=int, default=0, help="offline: index of the demonstration to replay")
    ap.add_argument("--seconds", type=float, default=None, help="maximum seconds per run: try defaults to 20; eval defaults to 30 when created and is fixed afterwards")
    ap.add_argument("--session", help="eval: evaluation directory, e.g. evals/main; running again with the same directory resumes it")
    ap.add_argument("--policies", nargs="+", help="new eval: policies to evaluate (their names in the policy server), e.g. plus base")
    ap.add_argument("--trials", type=int, default=15, help="new eval: trials per task and arm")
    ap.add_argument("--seed", type=int, default=0, help="new eval: random seed for the trial order and the A/B assignment")
    ap.add_argument("--tasks", nargs="+", help="new eval: only tasks whose names contain these strings, e.g. --tasks bowl_on (bowl stacking)")
    ap.add_argument("--exclude", nargs="+", help="new eval: skip tasks whose names contain these strings, e.g. --exclude bowl_on (scene 1)")
    ap.add_argument("--no-blind", action="store_true", help="new eval: not blind; the screen shows which policy is running")
    ap.add_argument("--no-hints", action="store_true", help="new eval: do not print offsets; the operator places objects at random (scene 1 still prints the arrangement)")
    ap.add_argument("--until-round", type=int, help="eval: stop after this round this time (e.g. the first 10 rounds of a 20-round evaluation)")
    ap.add_argument("--dry-run", action="store_true", help="try / eval: no robot (a recorded frame stands in for the cameras); tests the workflow only")
    a = ap.parse_args()
    if a.mode in ("offline", "try") and not (a.policy and a.task):
        ap.error(f"{a.mode} needs --policy and --task")
    if a.mode == "eval" and not a.session:
        ap.error("eval needs --session")
    cli = Client()
    {"offline": offline, "try": try_run, "eval": eval_run}[a.mode](cli, a)


if __name__ == "__main__":
    main()
