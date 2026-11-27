import argparse, glob, json, os, subprocess, sys

import av
import cv2
import h5py
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser("~/.cache/huggingface/lerobot/local")
PREFIX = "b8_"
SRC_FPS = 30
IMG = 128
MARGIN = 0.05
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
EMBED_PY = os.path.expanduser("~/miniconda3/envs/mode/bin/python")
EMBED_SRC = r'''
import json, sys, numpy as np
texts, which = json.load(sys.stdin), sys.argv[1]
if which == "minilm":
    from sentence_transformers import SentenceTransformer
    e = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").encode(texts, convert_to_numpy=True)
else:
    import torch
    from transformers import CLIPTokenizer, CLIPTextModel
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    mdl = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    with torch.no_grad():
        b = tok(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        e = mdl(**b).pooler_output.numpy()
json.dump(np.asarray(e, dtype=np.float32).tolist(), sys.stdout)
'''


def embed(texts, which):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_VERBOSITY="error")
    r = subprocess.run([EMBED_PY, "-I", "-c", EMBED_SRC, which], input=json.dumps(texts),
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        sys.exit(f"computing the task embeddings failed:\n{r.stderr[-2000:]}")
    return np.array(json.loads(r.stdout), dtype=np.float32)


def episodes_of(d):
    files = sorted(glob.glob(f"{d}/meta/episodes/chunk-*/file-*.parquet"))
    return pd.concat(pd.read_parquet(f) for f in files).sort_values("episode_index") if files else None


def data_of(d):
    return pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{d}/data/chunk-*/file-*.parquet")))


def frames_rgb(d, e, cam, size=IMG):
    key = f"videos/observation.images.{cam}"
    path = f"{d}/{key}/chunk-{int(e[key + '/chunk_index']):03d}/file-{int(e[key + '/file_index']):03d}.mp4"
    t0, t1 = float(e[key + "/from_timestamp"]), float(e[key + "/to_timestamp"])
    c = av.open(path)
    s = c.streams.video[0]
    c.seek(int(t0 / s.time_base), stream=s, backward=True)
    n, out = round((t1 - t0) * SRC_FPS), []
    for fr in c.decode(s):
        if float(fr.pts * s.time_base) < t0 - 0.5 / SRC_FPS:
            continue
        if len(out) >= n:
            break
        rgb = fr.to_ndarray(format="rgb24")
        out.append(rgb if size is None else cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA))
    c.close()
    return np.stack(out)


def recording_now():
    r = subprocess.run(["pgrep", "-af", "lerobot-record"], capture_output=True, text=True)
    return {a.split("/")[-1] for line in r.stdout.splitlines() for a in line.split()
            if a.startswith("--dataset.repo_id=")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=int, default=30, choices=[30, 15, 10])
    ap.add_argument("--encoder", default="clip", choices=["clip", "minilm"])
    ap.add_argument("--action-pad", type=int, default=30, help="frames of the last action appended at the end; must be >= num_queries-1")
    ap.add_argument("--out", default=os.path.join(HERE, "slova_data"))
    ap.add_argument("--prefix", default="r8_", help="convert only datasets whose names start with this prefix (b8_ = the earlier fixed-position version)")
    a = ap.parse_args()
    step = SRC_FPS // a.fps
    busy = recording_now()
    names = sorted(n for n in os.listdir(ROOT) if n.startswith(a.prefix))
    skip = [n for n in names if n in busy]
    names = [n for n in names if n not in busy]
    if skip:
        print(f"!! still being recorded, skipped: {skip} (convert again once recording is done)")

    meta, allv = {}, []
    for n in names:
        d = os.path.join(ROOT, n)
        eps = episodes_of(d)
        if eps is None:
            continue
        tasks = {t for ts in eps["tasks"] for t in ts}
        assert len(tasks) == 1, f"{n} contains more than one instruction: {tasks}"
        dat = data_of(d)
        meta[n] = (d, eps, dat, tasks.pop())
        allv += [np.stack(dat["observation.state"]), np.stack(dat["action"])]
    allv = np.concatenate(allv)
    lo, hi = allv.min(0), allv.max(0)
    lo, hi = lo - MARGIN * (hi - lo), hi + MARGIN * (hi - lo)
    norm = lambda x: (2 * (np.asarray(x, np.float64) - lo) / (hi - lo) - 1).astype(np.float32)

    names = list(meta)
    instr = [meta[n][3] for n in names]
    embs = embed(instr, a.encoder)
    tag = f"b{len(names)}" if a.prefix == PREFIX else a.prefix.rstrip("_")
    out = os.path.join(a.out, f"so101_{tag}_{a.fps}hz_{a.encoder}")
    print(f"{len(names)} tasks: {names}")
    os.makedirs(out, exist_ok=True)
    stats = dict(joints=JOINTS, low=lo.tolist(), high=hi.tolist(), margin=MARGIN,
                 formula="x_norm = 2*(x - low)/(high - low) - 1 ; x = (x_norm + 1)/2*(high - low) + low",
                 units="joints in degrees (LeRobot use_degrees=True), gripper 0-100",
                 fps=a.fps, image=f"{IMG}x{IMG} cv2.INTER_AREA squash from 640x480, RGB",
                 pixels="top camera (C920)", pixels_egocentric="wrist camera (Innomaker)",
                 encoder=a.encoder, action_pad=a.action_pad,
                 n_episodes={n: int(len(meta[n][1])) for n in names})
    json.dump(stats, open(os.path.join(out, "norm_stats.json"), "w"), indent=1, ensure_ascii=False)
    json.dump({n: t for n, t in zip(names, instr)}, open(os.path.join(out, "tasks.json"), "w"), indent=1)
    print(f"normalisation ranges (including a 5% margin):")
    for j, l, h in zip(JOINTS, lo, hi):
        print(f"  {j:14s} [{l:8.2f}, {h:8.2f}]")

    for n, emb in zip(names, embs):
        d, eps, dat, text = meta[n]
        path = os.path.join(out, f"{n}.h5")
        tmp = path + ".tmp"
        with h5py.File(tmp, "w") as f:
            f.create_dataset("task_emb", data=emb)
            f.attrs.update(instruction=text, source=d, fps=a.fps, encoder=a.encoder, action_pad=a.action_pad)
            for i, (_, e) in enumerate(eps.iterrows()):
                g = dat[dat.episode_index == e.episode_index].sort_values("frame_index")
                S, A = np.stack(g["observation.state"]), np.stack(g["action"])
                top, wri = frames_rgb(d, e, "top"), frames_rgb(d, e, "wrist")
                T = min(len(S), len(top), len(wri))
                if not (len(S) == len(top) == len(wri)):
                    print(f"  !! {n} ep{e.episode_index}: frame counts differ, state {len(S)} top {len(top)} wrist {len(wri)}; truncated to {T}")
                sel = slice(0, T, step)
                S, A, top, wri = norm(S[sel]), norm(A[sel]), top[sel], wri[sel]
                A = np.concatenate([A, np.repeat(A[-1:], a.action_pad, 0)])
                grp = f.create_group(f"demo_{i}")
                grp.create_dataset("pixels", data=top)
                grp.create_dataset("pixels_egocentric", data=wri)
                grp.create_dataset("joint_states", data=S[:, :5])
                grp.create_dataset("gripper_states", data=S[:, 5:])
                grp.create_dataset("eef_states", data=np.zeros((len(S), 7), np.float32))
                grp.create_dataset("states", data=S)
                grp.create_dataset("actions", data=A)
                grp.attrs.update(source_episode=int(e.episode_index), frames=len(S))
        os.replace(tmp, path)
        print(f"  {n}: {len(eps)} episodes -> {path}  ({os.path.getsize(path) / 1e9:.2f} GB)  '{text}'", flush=True)
    print(f"\ndone: {out}")


if __name__ == "__main__":
    main()
