import glob, json, os, random, sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_view as ev
from placement import OBJ, PERMS, TASK_OBJ
from qc_demos import biggest, skin, video_path, ncc

HERE = os.path.dirname(os.path.abspath(__file__))
FPS, PER, PX = 30, 5, 11.5
NAMES = sorted(TASK_OBJ)
CONT = {n: ("bowl" if n.endswith("bowl") else "basket") for n in NAMES}
REG = {"bowl": (10, 30, 190, 210), "basket": (365, 40, 620, 190)}
SLOT_X = {1: (400, 640), 2: (190, 400), 3: (0, 190)}
BAND_Y = 215
CENTER = np.array([320.0, 240.0])


def not_mat(f):
    h, s, v = cv2.split(cv2.cvtColor(f, cv2.COLOR_BGR2HSV))
    mat = (h >= 70) & (h <= 100) & (s >= 50)
    m = (~mat).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0


def object_point(mask, kind):
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n < 2:
        return None
    i = 1 + st[1:, 4].argmax()
    if st[i, 4] < 150:
        return None
    if kind == "sponge":
        return cen[i]
    ys, xs = np.nonzero(lab == i)
    p = np.column_stack([xs, ys]).astype(float)
    d = np.hypot(*(p - CENTER).T)
    return p[np.argsort(d)[:60]].mean(0)


def object_mask(f, bg):
    d = np.abs((f.astype(np.float32) - f[BAND_Y:].mean((0, 1))) - (bg - bg[BAND_Y:].mean((0, 1)))).max(2)
    m = (d > 45).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    m[:BAND_Y] = False
    return m


def object_colors(f, m, slot):
    x0, x1 = SLOT_X[slot]
    sub = np.zeros(m.shape, np.uint8)
    sub[:, x0:x1] = m[:, x0:x1]
    n, lab, st, _ = cv2.connectedComponentsWithStats(sub, 8)
    if n < 2:
        return None
    px = f[lab == 1 + st[1:, 4].argmax()]
    h = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    sat = h[:, 1] >= 60
    return (float(((h[:, 0] >= 18) & (h[:, 0] <= 35) & (h[:, 1] >= 100)).mean()),
            float((sat & (h[:, 0] >= 40) & (h[:, 0] <= 75)).mean()),
            float((sat & (h[:, 0] >= 100) & (h[:, 0] <= 130)).mean()))


def arrangement(f, bg):
    m = object_mask(f, bg)
    c = {s: object_colors(f, m, s) for s in SLOT_X}
    if any(v is None for v in c.values()):
        return None
    sp = max(c, key=lambda s: c[s][0])
    if c[sp][0] < 0.05:
        return None
    rest = [s for s in c if s != sp]
    wa = max(rest, key=lambda s: c[s][2] - c[s][1])
    got = {sp: "sponge", wa: "wash", next(s for s in rest if s != wa): "paste"}
    return tuple(got[s] for s in sorted(got))


def order_of(rnd):
    o = list(range(len(NAMES))); random.Random(rnd).shuffle(o)
    return o


def main(rounds):
    home = json.load(open(os.path.join(HERE, "home_pose.json")))
    H = np.array([home[f"{j}.pos"] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")])
    eps = []
    for ti, name in enumerate(NAMES):
        d = os.path.join(ev.ROOT, name)
        files = sorted(glob.glob(f"{d}/meta/episodes/chunk-*/file-*.parquet"))
        if not files:
            continue
        E = pd.concat(pd.read_parquet(f) for f in files).sort_values("episode_index")
        dat = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{d}/data/chunk-*/file-*.parquet")))
        for _, e in E.iterrows():
            k = int(e.episode_index); r = k // PER + 1
            if rounds and r not in rounds:
                continue
            eps.append(dict(key=(r, order_of(r).index(ti), k), ti=ti, name=name, k=k, r=r, d=d, e=e,
                            g=dat[dat.episode_index == k].sort_values("index")))
    eps.sort(key=lambda x: x["key"])
    for x in eps:
        S = np.stack(x["g"]["observation.state"]); A = np.stack(x["g"]["action"])
        moved = np.where(np.abs(A[:, :5] - A[0, :5]).max(axis=1) > 2.0)[0]
        x.update(duration=len(S) / FPS, start_dev=float(np.abs(S[0, :5] - H).max()), start_jump=float(np.abs(A[0, :5] - S[0, :5]).max()),
                 idle=(moved[0] / FPS) if len(moved) else len(S) / FPS, gripper_open=float(A[:, 5].max()))
        F = L = static = None; head = []; hand = 0.0
        for i, f in enumerate(ev.episode_frames(*video_path(x["d"], x["e"], "top"), FPS)):
            if F is None: F = f
            L = f
            sm = cv2.resize(f, (160, 120), interpolation=cv2.INTER_AREA)
            if static is None:
                head.append(sm)
                if len(head) == 3:
                    st = np.zeros((120, 160), bool)
                    for h_ in head: st |= skin(h_)
                    static = cv2.dilate(st.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                continue
            hand = max(hand, biggest(skin(sm) & ~static))
        x.update(F=F, L=L, hand_in_view=hand)
    actual = {}
    for r in sorted({x["r"] for x in eps}):
        slot_of = {}
        for o in OBJ:
            xs = [x for x in eps if x["r"] == r and TASK_OBJ[x["name"]] == o and x["duration"] > 2]
            if not xs:
                continue
            gone = {sl: np.mean([(not_mat(x["F"])[BAND_Y:, a:b].mean() - not_mat(x["L"])[BAND_Y:, a:b].mean()) for x in xs])
                    for sl, (a, b) in SLOT_X.items()}
            slot_of[o] = max(gone, key=gone.get)
        plan = PERMS[(r - 1) % 6]
        if len(slot_of) == 3 and len(set(slot_of.values())) == 3:
            actual[r] = tuple(sorted(slot_of, key=slot_of.get))
        else:
            actual[r] = plan
            print(f"  !! round {r}: arrangement not recoverable from the data, using the plan")
        if actual[r] != plan:
            print(f"  !! round {r}: actual arrangement {'/'.join(OBJ[o] for o in actual[r])} (slots 1/2/3), "
                  f"planned {'/'.join(OBJ[o] for o in plan)}")
    for x in eps:
        x["perm"] = actual[x["r"]]
    bg = np.zeros((480, 640, 3), np.float32)
    for slot, (x0, x1) in SLOT_X.items():
        ls = [x["L"][:, x0:x1].astype(np.float32) for x in eps if x["perm"].index(TASK_OBJ[x["name"]]) + 1 == slot
              and x["duration"] > 2]
        if ls:
            bg[:, x0:x1] = np.median(ls, axis=0)

    obj_mask = lambda f: object_mask(f, bg)
    rows = []
    for x in eps:
        perm = x["perm"]
        m = obj_mask(x["F"])
        row = dict(rnd=x["r"], task=f"T{x['ti'] + 1}", ep=x["k"], target=OBJ[TASK_OBJ[x["name"]]],
                   **{c: x[c] for c in ("duration", "start_dev", "start_jump", "idle", "gripper_open", "hand_in_view")})
        for slot, o in enumerate(perm, 1):
            x0, x1 = SLOT_X[slot]
            sub = np.zeros_like(m); sub[:, x0:x1] = m[:, x0:x1]
            p = object_point(sub, o)
            row[f"{o}_x"], row[f"{o}_y"] = (p[0], p[1]) if p is not None else (np.nan, np.nan)
            row[f"{o}_slot"] = slot
        tgt = TASK_OBJ[x["name"]]; slot = perm.index(tgt) + 1; x0, x1 = SLOT_X[slot]
        lm = obj_mask(x["L"])
        row["target_slot_left"] = float(lm[BAND_Y:, x0:x1].mean() / max(m[BAND_Y:, x0:x1].mean(), 1e-6))
        c = CONT[x["name"]]; oc = "basket" if c == "bowl" else "bowl"
        cr = lambda im, r: im[r[1]:r[3], r[0]:r[2]]
        row["target_cont_change"] = 1 - ncc(cr(x["F"], REG[c]), cr(x["L"], REG[c]))
        row["other_cont_change"] = 1 - ncc(cr(x["F"], REG[oc]), cr(x["L"], REG[oc]))
        rows.append(row)
    return pd.DataFrame(rows), eps, bg


def placement_report(df):
    own = {o: [f"T{i + 1}" for i, n in enumerate(NAMES) if TASK_OBJ[n] == o] for o in OBJ}
    recs = []
    for r, g in df.groupby("rnd", sort=True):
        tasks = g["task"].to_numpy()
        for o in OBJ:
            xy = g[[f"{o}_x", f"{o}_y"]].to_numpy() / PX
            ok = ~np.isnan(xy).any(1)
            idx = [i for i in range(len(xy)) if ok[i] and (i == 0 or not ok[i - 1] or np.hypot(*(xy[i] - xy[i - 1])) > 0.4)]
            if not idx:
                continue
            med = np.median(xy[idx], 0)
            for i in idx:
                recs.append(dict(rnd=r, object=OBJ[o], slot=int(g[f"{o}_slot"].iloc[0]), dx=xy[i, 0] - med[0], dy=xy[i, 1] - med[1],
                                 known_target=bool(i > 0 and tasks[i] in own[o] and tasks[i - 1] in own[o])))
    p = pd.DataFrame(recs)
    if p.empty:
        return p
    p["from_center"] = np.hypot(p.dx, p.dy)
    q = lambda v: f"{v.quantile(.05):+.1f}..{v.quantile(.95):+.1f}"
    rep = p.groupby(["rnd", "object", "slot"], sort=True).agg(n_placements=("dx", "size"), lr_5_95=("dx", q), fn_5_95=("dy", q),
                                                      lr_sd=("dx", "std"), fn_sd=("dy", "std")).reset_index()
    print("\nplacements (cm, relative to each object's median placement in its round; left/right from the arm's view, mirrored in the image; target ±3 / ±2):")
    print(rep.round(2).to_string(index=False))
    print(f"\n{len(p)} distinct placements: left/right {q(p.dx)} cm, far/near {q(p.dy)} cm; "
          f"within 1 cm of the centre {100 * (p.from_center < 1).mean():.0f}% (about 13% for uniform ±3×±2)")
    for k, g in p.groupby("known_target"):
        print(f"  {'placed knowing it was the next target' if k else 'placed at the start of a round or after a task'}: {len(g)}, mean distance from the centre {g.from_center.mean():.2f} cm, "
              f"left/right sd {g.dx.std():.2f}, far/near sd {g.dy.std():.2f}")
    return p


def sheets(df, eps, out):
    tiles_f, tiles_l = [], []
    for (_, row), x in zip(df.iterrows(), eps):
        f = x["F"].copy()
        for o, col in (("sponge", (0, 255, 255)), ("paste", (255, 0, 255)), ("wash", (0, 0, 255))):
            if not np.isnan(row[f"{o}_x"]):
                cv2.circle(f, (int(row[f"{o}_x"]), int(row[f"{o}_y"])), 7, col, 3)
        for im, lst in ((f, tiles_f), (x["L"].copy(), tiles_l)):
            t = cv2.resize(im, (320, 240))
            cv2.putText(t, f"R{row.rnd} {row.task} e{row.ep} {row.duration:.1f}s", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 2)
            lst.append(t)
    for tiles, fn in ((tiles_f, "qc_r8_first.png"), (tiles_l, "qc_r8_last.png")):
        while len(tiles) % 5:
            tiles.append(np.full((240, 320, 3), 40, np.uint8))
        cv2.imwrite(os.path.join(out, fn), np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]))


if __name__ == "__main__":
    rounds = [int(a) for a in sys.argv[1:]]
    df, eps, bg = main(rounds)
    out = os.path.join(HERE, "check")
    os.makedirs(out, exist_ok=True)
    if not rounds:
        cv2.imwrite(os.path.join(out, "r8_scene1_bg.png"), np.clip(bg, 0, 255).astype(np.uint8))
    df.to_csv(os.path.join(out, "qc_r8.csv"), index=False)
    fl = pd.DataFrame(index=df.index)
    fl["duration_odd"] = (df.duration < 3) | (df.duration > 20)
    fl["start_dev_high"] = df.start_dev > 4
    fl["idle"] = df.idle > 1.0
    fl["gripper_not_open"] = df.gripper_open < 30
    fl["hand_in_view"] = df.hand_in_view > 0.02
    fl["target_not_taken"] = df.target_slot_left > 0.3
    fl["cont_unchanged"] = df.target_cont_change < 0.05
    fl["maybe_wrong_cont"] = (df.target_cont_change < 0.1) & (df.other_cont_change > 0.1)
    df["issues"] = [" ".join(c for c in fl.columns if fl.loc[i, c]) for i in df.index]
    print(f"{len(df)} episodes")
    for c in ("duration", "start_dev", "start_jump", "idle", "gripper_open", "hand_in_view", "target_slot_left", "target_cont_change"):
        v = df[c]; print(f"  {c:18s} median {v.median():7.3f}  min {v.min():7.3f}  max {v.max():7.3f}")
    bad = df[df.issues != ""]
    print(f"\nflagged episodes: {len(bad)}")
    for _, r in bad.iterrows():
        print(f"  round {r.rnd} {r.task} e{r.ep}: {r.issues}")
    placement_report(df)
    sheets(df, eps, out)
    print("\nfigures: check/qc_r8_first.png (first frames, measured positions circled: yellow=sponge purple=toothpaste red=face wash)  check/qc_r8_last.png (last frames)")
