import argparse, json, os, random, time

HERE = os.path.dirname(os.path.abspath(__file__))
OBJ = {"sponge": "sponge", "paste": "toothpaste", "wash": "face wash"}
PERMS = [("sponge", "paste", "wash"), ("paste", "sponge", "wash"), ("wash", "sponge", "paste"),
         ("sponge", "wash", "paste"), ("wash", "paste", "sponge"), ("paste", "wash", "sponge")]
TASK_OBJ = {"r8_t01_sponge_bowl": "sponge", "r8_t02_sponge_basket": "sponge",
            "r8_t03_paste_bowl": "paste", "r8_t04_paste_basket": "paste",
            "r8_t05_wash_bowl": "wash", "r8_t06_wash_basket": "wash"}
DX, DY, YAW = range(-3, 4), range(-2, 3), (0,)
BOWL_D = range(-2, 3)
LEGEND = "left/right = the arm's left/right (mirrored in the camera image)  far/near = away from/toward the arm  distances in cm  orientation unchanged (long side along the grid)"


def offset_text(dx, dy, yaw=0):
    parts = []
    if dx: parts.append(f"{'left' if dx > 0 else 'right'} {abs(dx)} cm")
    if dy: parts.append(f"{'far' if dy > 0 else 'near'} {abs(dy)} cm")
    if yaw: parts.append(f"{'clockwise' if yaw > 0 else 'counterclockwise'} {abs(yaw)}°")
    return ", ".join(parts) or "on the marker"


def perm(rnd):
    return PERMS[(rnd - 1) % len(PERMS)]


def draw_obj(r):
    return dict(dx=r.choice(DX), dy=r.choice(DY), yaw=r.choice(YAW))


def draw_bowls(r):
    return {side: dict(dx=r.choice(BOWL_D), dy=r.choice(BOWL_D)) for side in ("left", "right")}


def bowls_text(b):
    return (f"put both bowls back at their markers: bowl on the arm's left: {offset_text(b['left']['dx'], b['left']['dy'])}; "
            f"bowl on the arm's right: {offset_text(b['right']['dx'], b['right']['dy'])}")


DRY = False


def log(scene, recs):
    if DRY:
        return
    os.makedirs(os.path.join(HERE, "check", "placements"), exist_ok=True)
    with open(os.path.join(HERE, "check", "placements", f"{scene}.jsonl"), "a", encoding="utf-8") as f:
        for x in recs:
            f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), set=scene, **x), ensure_ascii=False) + "\n")


def setup(scene, rnd, offsets=True):
    r = random.Random(f"{scene}|{rnd}|setup")
    if offsets:
        print(f"  {LEGEND}")
    if scene == "r8":
        recs = []
        for slot, o in enumerate(perm(rnd), 1):
            p = draw_obj(r)
            print(f"   slot {slot}: {OBJ[o]}" + (f"  {offset_text(**p)}" if offsets else ""))
            recs.append(dict(round=rnd, what="setup", object=o, slot=slot, **p))
        log(scene, recs)
    else:
        b = draw_bowls(r)
        if offsets:
            print(f"   {bowls_text(b)}")
        log(scene, [dict(round=rnd, what="setup", bowls=b)])


def hints(scene, rnd, task, start, n, out):
    r = random.Random(f"{scene}|{rnd}|{task}|{start}")
    texts, recs = [], []
    for k in range(n):
        if scene == "r8":
            o = TASK_OBJ[task]
            slot = perm(rnd).index(o) + 1
            p = draw_obj(r)
            texts.append(f"put the {OBJ[o]} back in slot {slot}: {offset_text(**p)}    (leave the other objects in place)")
            recs.append(dict(round=rnd, what="reset", task=task, start=start, k=k, object=o, slot=slot, **p))
        else:
            b = draw_bowls(r)
            texts.append(bowls_text(b))
            recs.append(dict(round=rnd, what="reset", task=task, start=start, k=k, bowls=b))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False)
    log(scene, recs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["setup", "hints"])
    ap.add_argument("--set", required=True, choices=["r8", "r8bowls"])
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--task")
    ap.add_argument("--start", type=int, default=0, help="episodes already in this dataset (sets the seed)")
    ap.add_argument("--n", type=int, default=10, help="number of resets to write hints for (episodes to record plus a margin for re-recordings)")
    ap.add_argument("--out")
    ap.add_argument("--dry", action="store_true", help="print only; do not log to check/placements/")
    ap.add_argument("--no-offsets", action="store_true", help="setup prints only the arrangement; the operator chooses the offsets (nothing is logged)")
    a = ap.parse_args()
    DRY = a.dry or a.no_offsets
    if a.cmd == "setup":
        setup(a.set, a.round, offsets=not a.no_offsets)
    else:
        hints(a.set, a.round, a.task, a.start, a.n, a.out)
