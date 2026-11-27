import datetime, os, sys, time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CAMS = {"top": os.environ["CAM_TOP"], "wrist": os.environ["CAM_WRIST"]}
WIN = "SO-101 cameras (q: quit, s: snapshot)"


def open_cam(path):
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def brightness(bgr):
    small = cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float64)
    return float((0.114 * small[..., 0] + 0.587 * small[..., 1] + 0.299 * small[..., 2]).mean())


REF_PATH = os.path.join(HERE, "check", "cam_ref_top.png")
REF = cv2.imread(REF_PATH) if os.path.exists(REF_PATH) else None
SIFT = cv2.SIFT_create(nfeatures=4000)
MASK = np.zeros((480, 640), np.uint8)
MASK[20:215, :] = 255
MASK[:200, 200:440] = 0
MASK[420:, :] = 255
if REF is not None:
    REF_KP, REF_DES = SIFT.detectAndCompute(cv2.cvtColor(REF, cv2.COLOR_BGR2GRAY), MASK)


def measure(bgr):
    kp, des = SIFT.detectAndCompute(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), MASK)
    if des is None or len(kp) < 20:
        return None
    good = [m[0] for m in cv2.BFMatcher().knnMatch(REF_DES, des, k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 20:
        return None
    p1 = np.float32([REF_KP[m.queryIdx].pt for m in good])
    p2 = np.float32([kp[m.trainIdx].pt for m in good])
    cv2.setRNGSeed(0)
    M, inl = cv2.estimateAffine2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=5000)
    if M is None or inl.sum() < 15:
        return None
    xs, ys = np.linspace(40, 600, 5), np.linspace(40, 440, 4)
    grid = np.float32([[x, y] for y in ys for x in xs])
    mag = np.linalg.norm(grid @ M[:, :2].T + M[:, 2] - grid, axis=1).reshape(4, 5)
    if mag.max() > 50:
        return None
    c = M[:, :2] @ np.float32([320, 240]) + M[:, 2] - [320, 240]
    return dict(top=mag[0].max(), mid=mag[1:3].max(), bottom=mag[3].max(), max=mag.max(), dx=c[0], dy=c[1])


def label(img, text, y, color=(255, 255, 255)):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)


caps = {k: open_cam(v) for k, v in CAMS.items()}
bad = [k for k, c in caps.items() if not c.isOpened()]
if bad:
    sys.exit(f"cannot open camera {bad}: is recording, a trial run, an evaluation or another preview window using it?")
cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN, 1280, 480)
print("Preview open: press q or Esc to close, s to save a screenshot.", flush=True)
t_prev, fps = time.time(), 0.0
n_frame, align, ghost, hist = 0, None, False, []
try:
    while True:
        frames = {}
        for k, c in caps.items():
            ok, f = c.read()
            if not ok:
                sys.exit(f"no frames from the {k} camera (unplugged?)")
            frames[k] = f
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
        t_prev = now
        n_frame += 1
        if REF is not None and n_frame % 10 == 1:
            r = measure(frames["top"])
            hist = (hist + [r])[-5:]
            ok = [h for h in hist if h is not None]
            align = {key: float(np.median([h[key] for h in ok])) for key in ok[0]} if ok else None
        top = frames["top"]
        if ghost and REF is not None:
            g_ref, g_now = cv2.cvtColor(REF, cv2.COLOR_BGR2GRAY), cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
            top = cv2.merge([g_now, g_now, g_ref])
        view = np.hstack([top, frames["wrist"]])
        label(view, f"top   brightness {brightness(frames['top']):.1f}  (8-task demos: 116.3 +- 1.1)", 25)
        label(view, f"{fps:.0f} fps", 50)
        if REF is not None:
            if align is None:
                label(view, "vs training frame: no match (hand or object in the way?)", 75, (0, 200, 255))
            else:
                col = (0, 220, 0) if align["max"] <= 1.5 else (0, 200, 255) if align["max"] <= 5 else (0, 0, 255)
                label(view, f"vs training frame: max {align['max']:.1f}px  top {align['top']:.1f} mid {align['mid']:.1f} "
                            f"bottom {align['bottom']:.1f}  center ({align['dx']:+.1f},{align['dy']:+.1f})", 75, col)
            label(view, "g: overlay " + ("ON (red = training, cyan = now)" if ghost else "off"), 100)
        cv2.putText(view, "wrist", (650, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WIN, view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("g"):
            ghost = not ghost
        if key == ord("s"):
            os.makedirs(os.path.join(HERE, "check"), exist_ok=True)
            p = os.path.join(HERE, "check", f"live_{datetime.datetime.now():%Y%m%d_%H%M%S}.jpg")
            cv2.imwrite(p, view)
            print(f"screenshot: {p}", flush=True)
finally:
    for c in caps.values():
        c.release()
    cv2.destroyAllWindows()
    print("Preview closed, cameras released.", flush=True)
