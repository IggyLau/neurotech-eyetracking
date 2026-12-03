"""A second window with the live scene camera and the live gaze point, for `eyetrack validate --world-view`.

The gaze comes from the real-time worker's latest pupil position, mapped to scene pixels with a calibration.json
from `eyetrack calibrate`. Without a calibration the window shows the scene and says so.
"""

from __future__ import annotations

import functools
import time
from types import SimpleNamespace

import cv2
import numpy as np

from .multiview import draw_scene_gaze, eye_gaze

WINDOW = "eyetrack world view"
NOTE = "not calibrated yet"


def _put_note(img: np.ndarray, text: str) -> np.ndarray:
    cv2.putText(img, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    return img


def render_world(scene: np.ndarray, row, cal, min_confidence: float, role: str = "eye", underlay=None):
    """Scene frame with the gaze point drawn. Returns (image, (x, y) in this image's px, or None).

    row: the live pupil row (needs found, cx, cy, confidence), or None. cal: a Calibration, or None, which
    gives the plain scene with a "not calibrated yet" note. No dot when the pupil isn't trusted.
    underlay: optional f(img, gaze_px or None) -> img, applied before the dot is drawn (the segmentation masks
    go there, so the dot stays on top).
    """
    img = scene.copy()
    under = underlay or (lambda im, g: im)
    if cal is None:
        return _put_note(under(img, None), NOTE), None
    if row is None:
        return under(img, None), None
    r = SimpleNamespace(found=bool(row["found"]), cx=float(row["cx"]), cy=float(row["cy"]),
                        confidence=float(row["confidence"]))
    gx, gy = eye_gaze(cal, role, r, min_confidence, 0)      # the live row is on the unmirrored eye image
    if not (np.isfinite(gx) and np.isfinite(gy)):
        return under(img, None), None
    h, w = img.shape[:2]
    sx, sy = (w / cal.scene_size[0], h / cal.scene_size[1]) if cal.scene_size else (1.0, 1.0)
    img = under(img, (gx * sx, gy * sy))
    img = draw_scene_gaze(img, {role: (gx, gy)}, cal.scene_size)
    return img, (gx * sx, gy * sy)


EYE_ONLY_PREFIX = "light"     # light-response steps (light_intro, lights_off, lights_on): the eye alone
PANEL_H = 540


def _fit_h(img: np.ndarray, h: int) -> np.ndarray:
    return cv2.resize(img, (int(round(img.shape[1] * h / img.shape[0])), h))


def compose(label: str | None, world: np.ndarray | None, eye: np.ndarray | None) -> np.ndarray | None:
    """The demo window's layout for the current protocol step.

    Light test (label starts with "light"): the eye camera alone, for the pupil's reaction. Every other step,
    reading included: the world view (scene + gaze) and the eye side by side. A missing image is left out.
    """
    eye_only = bool(label) and label.startswith(EYE_ONLY_PREFIX)
    panels = [p for p in ([eye] if eye_only else [world, eye]) if p is not None]
    if not panels:
        return None
    return np.hstack([_fit_h(p, PANEL_H) for p in panels])


class WorldView:
    """Owns the window. Call update() every loop iteration; it shows at most `fps` frames a second."""

    def __init__(self, cal, min_confidence: float, screen_w: int | None = None, fps: float = 30.0,
                 segmenter=None):
        self.cal, self.min_conf, self.period = cal, min_confidence, 1.0 / fps
        self.segmenter = segmenter      # capture.segment.Segmenter or None; only the world panel uses it
        self.last = -1e9
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 960, 540)
        cv2.moveWindow(WINDOW, screen_w if _second_display(screen_w) else 0, 0)

    def update(self, scene_cam, proc, label: str | None = None, mirror: bool = False):
        now = time.perf_counter()
        if now - self.last < self.period:
            return
        self.last = now
        pf, row = proc.latest() if proc is not None else (None, None)
        f = scene_cam.latest() if scene_cam is not None else None
        world = None
        if f is not None:
            seg = self.segmenter
            if seg is not None:
                seg.submit(f.image)
            world = render_world(f.image, row, self.cal, self.min_conf,
                                 underlay=seg.annotate if seg is not None else None)[0]
        eye = None
        if pf is not None:
            from ..realtime.replay import draw_live
            eye = draw_live(pf.image, row, mirror)
        img = compose(label, world, eye)
        if img is not None:
            cv2.imshow(WINDOW, img)

    def close(self):
        if self.segmenter is not None:
            self.segmenter.close()
        try:
            cv2.destroyWindow(WINDOW)
        except cv2.error:
            pass


@functools.lru_cache(maxsize=None)
def _second_display(screen_w) -> bool:
    """True when the desktop is wider than the main screen, i.e. another display sits to its right."""
    if not screen_w:
        return False
    try:
        import subprocess
        out = subprocess.run(["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True,
                             timeout=10).stdout
        return out.count("Resolution:") > 1
    except Exception:
        return False


def open_world_view(cfg: dict, calibration_path, screen_w: int | None, cams: dict | None = None,
                    segment_weights: str | None = None) -> WorldView:
    """Load the calibration and open the window. Raises SystemExit with a clear message on a missing piece."""
    from pathlib import Path
    from ..calibration.scene import Calibration
    if cams is not None and "scene" not in cams:
        raise SystemExit("--world-view needs a scene camera. Pick one on the camera screen or pass --scene-index.")
    p = Path(calibration_path)
    if not p.exists():
        raise SystemExit(f"--world-view: {p} not found. Run `eyetrack calibrate --mode 2` first, or use --calibrate-first.")
    cal = Calibration.load(p)
    if "eye" not in cal.eyes:
        print(f"World view: {p} has no mapping for the eye camera, so no gaze will be drawn.")
    segmenter = None
    if segment_weights:
        from .segment import Segmenter
        segmenter = Segmenter(segment_weights)
    wv = WorldView(cal, cfg["pupil"]["min_confidence"], screen_w, segmenter=segmenter)
    if not _second_display(screen_w):
        print("World view: only one display found, so the window sits at the top-left, under the fullscreen test. "
              "Move it with the mouse or use a second screen.")
    return wv
