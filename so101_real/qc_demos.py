import glob, json, os, random, sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_view as ev

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["b8_t01_sponge_bowl", "b8_t02_sponge_basket", "b8_t03_paste_bowl", "b8_t04_paste_basket",
         "b8_t05_washp_bowl", "b8_t06_washp_basket", "b8_t07_washs_bowl", "b8_t08_washs_basket"]
TGT = {1: ("sponge", "bowl"), 2: ("sponge", "basket"), 3: ("paste", "bowl"), 4: ("paste", "basket"),
       5: ("washL", "bowl"), 6: ("washL", "basket"), 7: ("washR", "bowl"), 8: ("washR", "basket")}
REG = {"washL": (5, 225, 140, 355), "paste": (160, 230, 250, 345), "sponge": (300, 240, 375, 415),
       "washR": (400, 225, 520, 355), "bowl": (10, 30, 190, 210), "basket": (365, 40, 620, 190)}
SOURCES = ("washL", "paste", "sponge", "washR")
EDGES = [(0, 108, 160, 120)]
FPS = 30


def skin(img):
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    return ((h <= 18) | (h >= 172)) & (s >= 60) & (s <= 160) & (v >= 90)


def biggest(mask):
    n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return st[1:, 4].max() / mask.size if n > 1 else 0.0


def ncc(a, b):
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(float); b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(float)
    a -= a.mean(); b -= b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def crop(im, r):
    return im[r[1]:r[3], r[0]:r[2]]


def video_path(d, e, cam):
    key = f"videos/observation.images.{cam}"
    return (f"{d}/{key}/chunk-{int(e[key + '/chunk_index']):03d}/file-{int(e[key + '/file_index']):03d}.mp4",
            float(e[key + "/from_timestamp"]), float(e[key + "/to_timestamp"]))


def main(rounds):
    home = json.load(open(os.path.join(HERE, "home_pose.json")))
    H = np.array([home[f"{j}.pos"] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")])
    seq = []
    for i, name in enumerate(NAMES):
        d = os.path.join(ev.ROOT, name)
        files = sorted(glob.glob(f"{d}/meta/episodes/chunk-*/file-*.parquet"))
        if not files:
            continue
        eps = pd.concat(pd.read_parquet(f) for f in files).sort_values("episode_index")
        dat = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{d}/data/chunk-*/file-*.parquet")))
        for _, e in eps.iterrows():
            k = int(e["episode_index"]); r = k // 5 + 1
            o = list(range(8)); random.Random(r).shuffle(o)
            seq.append(((r, o.index(i), k), i + 1, k, r, name, d, e, dat[dat.episode_index == k].sort_values("index")))
    seq.sort(key=lambda x: x[0])
    ref = None
    rows, shots = [], []
    for (_, t, k, r, name, d, e, g) in seq:
        if ref is None:
            f0 = next(ev.episode_frames(*video_path(d, e, "top"), FPS))
            ref = {o: crop(f0, REG[o]).copy() for o in SOURCES}
        if rounds and r not in rounds:
            continue
        S = np.stack(g["observation.state"]); A = np.stack(g["action"])
        moved = np.where(np.abs(A[:, :5] - A[0, :5]).max(axis=1) > 2.0)[0]
        row = dict(task=f"T{t}", ep=k, rnd=r, duration=len(S) / FPS,
                   start_dev=np.abs(S[0, :5] - H).max(), start_jump=np.abs(A[0, :5] - S[0, :5]).max(),
                   idle=(moved[0] / FPS) if len(moved) else len(S) / FPS, gripper_open=A[:, 5].max())
        F = L = None; head = []; static = None; base = None
        ns_max, ns_i, ns_f, ed_max, ed_i, ed_f = -1, 0, None, -1, 0, None
        def top_metrics(i, f, sm):
            nonlocal ns_max, ns_i, ns_f, ed_max, ed_i, ed_f
            v = biggest(skin(sm) & ~static)
            if v > ns_max: ns_max, ns_i, ns_f = v, i, cv2.resize(f, (320, 240))
            ev_ = max(np.abs((sm[y0:y1, x0:x1].astype(float) - sm[y0:y1, x0:x1].mean())
                             - (base[y0:y1, x0:x1] - base[y0:y1, x0:x1].mean())).mean() for x0, y0, x1, y1 in EDGES)
            if ev_ > ed_max: ed_max, ed_i, ed_f = ev_, i, cv2.resize(f, (320, 240))
        for i, f in enumerate(ev.episode_frames(*video_path(d, e, "top"), FPS)):
            if F is None: F = f
            L = f
            sm = cv2.resize(f, (160, 120), interpolation=cv2.INTER_AREA)
            if static is None:
                head.append((i, f, sm))
                if len(head) == 3:
                    st = np.zeros((120, 160), bool)
                    for _, _, h in head: st |= skin(h)
                    static = cv2.dilate(st.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    base = head[0][2].astype(float)
                    for hi, hf, hs in head: top_metrics(hi, hf, hs)
                continue
            top_metrics(i, f, sm)
        n_top = i + 1
        wb_max, wb_i, wb_f = -1, 0, None
        for i, f in enumerate(ev.episode_frames(*video_path(d, e, "wrist"), FPS)):
            hs = cv2.cvtColor(cv2.resize(f, (160, 120), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
            v = 1 - ((hs[:, :, 0] > 40) & (hs[:, :, 0] < 95) & (hs[:, :, 1] > 40)).mean()
            if v > wb_max: wb_max, wb_i, wb_f = v, i, cv2.resize(f, (320, 240))
        obj, cont = TGT[t]; other = "basket" if cont == "bowl" else "bowl"
        for o in SOURCES:
            row[f"orient_{o}"] = ncc(crop(F, REG[o]), ref[o])
        row["target_moved"] = ncc(crop(F, REG[obj]), crop(L, REG[obj]))
        row["target_cont"] = ncc(crop(F, REG[cont]), crop(L, REG[cont]))
        row["other_cont"] = ncc(crop(F, REG[other]), crop(L, REG[other]))
        row["others"] = min(ncc(crop(F, REG[o]), crop(L, REG[o])) for o in SOURCES if o != obj)
        row.update(top_skin=ns_max, top_edge=ed_max, wrist_far=wb_max,
                   _top_skin_frame=ns_i, _top_edge_frame=ed_i, _wrist_skin_frame=wb_i, _n_frames=n_top)
        rows.append(row)
        shots.append((f"T{t}e{k}", row, {"top_hand": ns_f, "edge_intrusion": ed_f, "wrist_hand": wb_f,
                                          "knocked_other": cv2.resize(L, (320, 240))}))
        print(f"  T{t} ep{k:2d}  new skin {ns_max*100:5.2f}%  edge {ed_max:5.1f}  wrist skin {wb_max*100:5.1f}%", flush=True)
    return pd.DataFrame(rows), shots


def flag(df):
    f = pd.DataFrame(index=df.index)
    f["start_dev_high"] = df.start_dev > 4
    f["idle"] = df.idle > 1.0
    f["gripper_not_open"] = df.gripper_open < 30
    f["duration_odd"] = (df.duration < 5) | (df.duration > 20)
    f["orient_odd"] = df[[f"orient_{o}" for o in SOURCES]].min(axis=1) < 0.80
    f["target_not_moved"] = df.target_moved > 0.85
    f["knocked_other"] = df.others < 0.90
    f["top_hand"] = df.top_skin > 0.02
    f["edge_intrusion"] = df.top_edge > 16
    return f


if __name__ == "__main__":
    rounds = [int(a) for a in sys.argv[1:]]
    df, shots = main(rounds)
    fl = flag(df)
    df["issues"] = [" ".join(c for c in fl.columns if fl.loc[i, c]) for i in df.index]
    out = os.path.join(HERE, "check")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "qc_demos.csv"), index=False)
    print(f"\nchecked {len(df)} episodes. Metric distributions:")
    for c in ["start_dev", "start_jump", "idle", "gripper_open", "duration", "others", "top_skin", "top_edge", "wrist_far"]:
        v = df[c]; print(f"  {c:14s} median {v.median():7.3f}  p95 {v.quantile(.95):7.3f}  max {v.max():7.3f}")
    bad = df[df.issues != ""]
    print(f"\nflagged episodes: {len(bad)}")
    for _, r in bad.iterrows():
        print(f"  {r.task} ep{r.ep:2d} (round {r.rnd}): {r.issues}")
    tiles = []
    for lab, row, imgs in shots:
        why = [c for c in fl.columns if fl.loc[df.index[(df.task + 'e' + df.ep.astype(str)) == lab][0], c]]
        for reason, key in (("top_hand", "_top_skin_frame"), ("edge_intrusion", "_top_edge_frame"),
                            ("wrist_hand", "_wrist_skin_frame"), ("knocked_other", None)):
            if reason in why:
                fi = row["_n_frames"] - 1 if key is None else row[key]
                t = imgs[reason].copy()
                txt = f"{lab} {fi/FPS:.1f}s"
                for th, c in ((3, (255, 255, 255)), (1, (0, 0, 0))):
                    cv2.putText(t, txt, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, c, th, cv2.LINE_AA)
                cv2.putText(t, {"top_hand": "TOP skin", "edge_intrusion": "TOP edge", "wrist_hand": "WRIST skin",
                                "knocked_other": "knocked"}[reason], (4, 232), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2, cv2.LINE_AA)
                tiles.append(t)
    if tiles:
        C = 4
        while len(tiles) % C:
            tiles.append(np.full((240, 320, 3), 40, np.uint8))
        cv2.imwrite(os.path.join(out, "qc_flagged.png"),
                    np.vstack([np.hstack(tiles[i * C:(i + 1) * C]) for i in range(len(tiles) // C)]))
        print(f"\nsuspicious frames: check/qc_flagged.png ({len([x for x in tiles if x.mean() > 41])} tiles)")
    for key, fname, label in (("knocked_other", "qc_last", "last frames"), ("wrist_hand", "qc_wrist_far", "wrist camera, far view")):
        wt = []
        for lab, row, imgs in shots:
            t = cv2.resize(imgs[key], (240, 180))
            for th, c in ((3, (255, 255, 255)), (1, (0, 0, 0))):
                cv2.putText(t, lab, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, c, th, cv2.LINE_AA)
            wt.append(t)
        C = 8
        while len(wt) % C:
            wt.append(np.full((180, 240, 3), 40, np.uint8))
        rows_ = [np.hstack(wt[i * C:(i + 1) * C]) for i in range(len(wt) // C)]
        for old_ in glob.glob(os.path.join(out, f"{fname}_*.png")):
            os.remove(old_)
        for j in range(0, len(rows_), 8):
            cv2.imwrite(os.path.join(out, f"{fname}_{j // 8 + 1}.png"), np.vstack(rows_[j:j + 8]))
        print(f"{label}: check/{fname}_*.png ({len(shots)} episodes, 64 per sheet)")
