"""Optional live scene segmentation for the world view (`eyetrack validate --segment`), a demo feature.

A background thread runs YOLOE on the newest scene frame and keeps only the latest result. The main loop never
waits for it: it draws whatever result is newest over the current frame. Masks are resized to the frame once per
result, in the worker thread, not once per draw.

torch and ultralytics are not in the project venv. They are imported only when a Segmenter is built, so
nothing changes without --segment.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
DEFAULT_WEIGHTS = str(REPO / "data/analysis/20261201_scene_segmentation/weights/yoloe-11m-seg-room.pt")
SEGENV_PYTHON = "data/analysis/20261201_scene_segmentation/segenv/bin/python"
IMGSZ = 480
CONF = 0.25
NEAR_PX = 40            # about the gaze error: the nearest mask within this many px counts as looked at
HOLD_FRAMES = 5         # keep the caption this many draws after the object is lost, so a miss doesn't flash
ALPHA = 0.35


@dataclass
class SegResult:
    """masks: (n, h, w) bool at the model's mask resolution. size: the scene frame's (W, H), which classes,
    boxes (n, 4 xyxy, frame px) and names (class id -> label) refer to. layer, union, contours and areas are
    precomputed once per result, so drawing a frame is cheap."""
    masks: np.ndarray
    classes: np.ndarray
    boxes: np.ndarray
    names: dict
    size: tuple
    areas: np.ndarray
    layer: np.ndarray | None = None       # BGR colour image (frame size) with every mask filled in
    union: np.ndarray | None = None       # (H, W) bool, any mask
    contours: list | None = None          # per mask, in frame px
    colours: dict | None = None


def _colour(i: int):
    rng = np.random.default_rng(1000 + int(i))
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def build_result(masks, classes, boxes, names: dict, size: tuple[int, int]) -> SegResult:
    """masks: (n, h, w) model output; size=(W, H) of the scene frame. Does the per-result work, once."""
    W, H = size
    classes = np.asarray(classes, int)
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    m = (np.asarray(masks) > 0.5) if len(masks) else np.zeros((0, 1, 1), bool)
    colours = {int(c): _colour(c) for c in set(classes.tolist())}
    if not len(m):
        return SegResult(m, classes, boxes, names, size, np.zeros(0), np.zeros((H, W, 3), np.uint8),
                         np.zeros((H, W), bool), [], colours)
    n, h, w = m.shape
    # one label map at mask resolution (later masks win), scaled up once
    lab = np.zeros((h, w), np.uint8)
    lut = np.zeros((n + 1, 3), np.uint8)
    for k in range(n):
        lab[m[k]] = k + 1
        lut[k + 1] = colours[int(classes[k])]
    big = cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST)
    kx, ky = W / w, H / h
    contours = []
    for k in range(n):
        cs = cv2.findContours(m[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        contours.append([(c * np.array([kx, ky])).astype(np.int32) for c in cs])
    return SegResult(m, classes, boxes, names, size, m.reshape(n, -1).sum(1), lut[big], big > 0, contours, colours)


def pick_object(res: SegResult | None, gaze, near: int = NEAR_PX):
    """Index of the object under the gaze: the smallest mask containing the point, else the nearest mask within
    `near` px, else None. gaze is (x, y) in scene frame px."""
    if res is None or gaze is None or not len(res.masks):
        return None
    W, H = res.size
    h, w = res.masks.shape[1:]
    kx, ky = W / w, H / h
    gx = int(np.clip(gaze[0] / kx, 0, w - 1))
    gy = int(np.clip(gaze[1] / ky, 0, h - 1))
    inside = [k for k in range(len(res.masks)) if res.masks[k][gy, gx]]
    if inside:
        return min(inside, key=lambda k: res.areas[k])
    rx, ry = int(np.ceil(near / kx)), int(np.ceil(near / ky))
    x0, y0 = max(gx - rx, 0), max(gy - ry, 0)
    best = None
    for k in range(len(res.masks)):
        ys, xs = np.nonzero(res.masks[k][y0:gy + ry + 1, x0:gx + rx + 1])
        if len(xs):
            d = float(np.hypot((xs + x0 - gx) * kx, (ys + y0 - gy) * ky).min())
            if d <= near and (best is None or d < best[0]):
                best = (d, k)
    return best[1] if best else None


def draw_masks(img: np.ndarray, res: SegResult | None, pick: int | None = None) -> np.ndarray:
    """img with the masks tinted, outlined and labelled. The picked object gets a thick white outline.
    A result from a different frame size is ignored."""
    if res is None or not len(res.masks) or tuple(res.size) != (img.shape[1], img.shape[0]):
        return img
    blended = cv2.addWeighted(img, 1 - ALPHA, res.layer, ALPHA, 0)
    out = np.where(res.union[..., None], blended, img)
    for k, cs in enumerate(res.contours):
        hot = k == pick
        col = res.colours[int(res.classes[k])]
        cv2.drawContours(out, cs, -1, (255, 255, 255) if hot else col, 4 if hot else 1)
        x1, y1 = res.boxes[k][:2].astype(int)
        cv2.putText(out, str(res.names[int(res.classes[k])]), (x1 + 4, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9 if hot else 0.6, (255, 255, 255) if hot else col, 2 if hot else 1, cv2.LINE_AA)
    return out


def draw_caption(img: np.ndarray, label: str | None) -> np.ndarray:
    H, W = img.shape[:2]
    cv2.rectangle(img, (0, H - 50), (W, H), (0, 0, 0), -1)
    cv2.putText(img, f"Looking at: {label or '-'}", (16, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                (255, 255, 255), 3, cv2.LINE_AA)
    return img


class Segmenter:
    """Latest-frame-only background segmentation.

    predict(image) -> (small masks (n, h, w), class ids, xyxy boxes in image px, names dict). The default loads
    YOLOE from `weights`; tests pass a fake.
    """

    def __init__(self, weights: str | Path = DEFAULT_WEIGHTS, predict=None):
        self.predict = predict or self._load(weights)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._pending = None
        self._result: SegResult | None = None
        self.last_ms = 0.0
        self._caption, self._hold = None, 0
        threading.Thread(target=self._run, daemon=True, name="segmenter").start()

    @staticmethod
    def _load(weights):
        w = Path(weights)
        if not w.exists():
            raise SystemExit(f"--segment: weights not found at {w}. Pass --segment-weights.")
        check_available()
        from ultralytics import YOLOE
        import torch
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = YOLOE(str(w))
        model.predict(np.zeros((IMGSZ, IMGSZ, 3), np.uint8), imgsz=IMGSZ, device=device, verbose=False)  # warm up

        def predict(img):
            r = model.predict(img, imgsz=IMGSZ, device=device, verbose=False, conf=CONF)[0]
            if r.masks is None or not len(r.masks):
                return np.zeros((0, 1, 1)), [], np.zeros((0, 4)), model.names
            return (r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                    r.boxes.xyxy.cpu().numpy(), model.names)
        return predict

    def submit(self, image: np.ndarray):
        """Offer the newest frame. An older frame that hasn't started is dropped. Never blocks on inference."""
        with self._lock:
            self._pending = image
        self._wake.set()

    def result(self) -> SegResult | None:
        return self._result

    def _run(self):
        while not self._stop:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                img, self._pending = self._pending, None
            if img is None:
                continue
            t0 = time.perf_counter()
            try:
                masks, cls, boxes, names = self.predict(img)
                self._result = build_result(masks, cls, boxes, names, (img.shape[1], img.shape[0]))
            except Exception as e:      # a bad frame shouldn't kill the demo
                print(f"segmenter: {e}", flush=True)
            self.last_ms = (time.perf_counter() - t0) * 1000

    def annotate(self, world: np.ndarray, gaze) -> np.ndarray:
        """Masks, the picked object highlighted, and the "Looking at" caption. gaze: (x, y) in world px or None."""
        res = self.result()
        pick = pick_object(res, gaze)
        label = str(res.names[int(res.classes[pick])]) if pick is not None else None
        if label:
            self._caption, self._hold = label, HOLD_FRAMES
        elif self._hold:
            self._hold -= 1
        else:
            self._caption = None
        return draw_caption(draw_masks(world, res, pick), self._caption)

    def close(self):
        self._stop = True
        self._wake.set()


def check_available():
    """Exit with a clear message when torch/ultralytics can't be imported."""
    try:
        import torch  # noqa: F401
        import ultralytics  # noqa: F401
    except ImportError:
        raise SystemExit("--segment needs torch and ultralytics, which the project venv doesn't have. Run the "
                         f"same command as `{SEGENV_PYTHON} -m eyetrack.cli ...` instead of `eyetrack ...`.")
