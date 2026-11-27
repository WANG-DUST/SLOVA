import glob, json, os, sys

import av
import cv2
import numpy as np
import pandas as pd

ROOT = os.path.expanduser("~/.cache/huggingface/lerobot/local")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "view")
CAMS = ("top", "wrist")
PREFIX = "b8_"


def episode_frames(path, t0, t1, fps):
    c = av.open(path)
    s = c.streams.video[0]
    c.seek(int(t0 / s.time_base), stream=s, backward=True)
    n, got = round((t1 - t0) * fps), 0
    for fr in c.decode(s):
        if float(fr.pts * s.time_base) < t0 - 0.5 / fps:
            continue
        if got >= n:
            break
        got += 1
        yield fr.to_ndarray(format="bgr24")
    c.close()


def export(name):
    d = os.path.join(ROOT, name)
    fps = json.load(open(f"{d}/meta/info.json"))["fps"]
    files = sorted(glob.glob(f"{d}/meta/episodes/chunk-*/file-*.parquet"))
    if not files:
        print(f"  {name}: no demonstrations yet, skipped")
        return
    eps = pd.concat(pd.read_parquet(f) for f in files).sort_values("episode_index")
    task = eps["tasks"].iloc[0][0]
    tag = name.split("_")[1].upper()
    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, f"{name}.mp4")
    oc = av.open(out_path, "w")
    vs = oc.add_stream("libx264", rate=fps, options={"crf": "23", "preset": "veryfast"})
    vs.width, vs.height, vs.pix_fmt = 1280, 480, "yuv420p"
    for _, e in eps.iterrows():
        k = int(e["episode_index"])
        srcs = []
        for cam in CAMS:
            key = f"videos/observation.images.{cam}"
            path = (f"{d}/{key}/chunk-{int(e[key + '/chunk_index']):03d}"
                    f"/file-{int(e[key + '/file_index']):03d}.mp4")
            srcs.append(episode_frames(path, float(e[key + "/from_timestamp"]),
                                       float(e[key + "/to_timestamp"]), fps))
        for i, (top, wrist) in enumerate(zip(*srcs)):
            img = np.hstack([top, wrist])
            lab = f"{tag} ep{k} ({k + 1}/{len(eps)})  {i / fps:4.1f}s   {task}"
            cv2.putText(img, lab, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, lab, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
            for pkt in vs.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
                oc.mux(pkt)
    for pkt in vs.encode():
        oc.mux(pkt)
    oc.close()
    print(f"  {out_path}   ({len(eps)} episodes)")


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(n for n in os.listdir(ROOT) if n.startswith(PREFIX))
    for n in names:
        export(n)
