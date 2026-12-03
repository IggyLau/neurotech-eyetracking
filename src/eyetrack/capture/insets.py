"""Live camera views on the calibration screen: the scene camera and both eye cameras in a strip.

So the wearer can see during `eyetrack calibrate` that the eyes are tracked and the scene camera sees the target.
The strip goes along the bottom of the screen, scene camera on the left of it and the eye cameras on the right,
and moves to the top while the target is below the middle, so it never covers a target.

The scene camera films the screen, so the scene view would show the target marker a second time. Each marker
the scene camera finds is painted over in the scene view (a green box: "target seen"), so the copy can't be
detected as a second marker.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from ..calibration.targets import detect_markers
from ..pupil.detector import DetectorParams, detect_pupil, draw_result

SCENE_W, EYE_W, MARGIN, GAP = 320, 240, 20, 10
EDGE = (120, 120, 120)


def scene_view(img: np.ndarray, detector, width: int = SCENE_W) -> np.ndarray:
    """Scene frame shrunk to width, every ArUco marker in it covered by a filled green box."""
    corners, ids, _ = detect_markers(detector, img)
    vis = img.copy()
    found = ids is not None and len(ids) > 0
    if found:
        for c in corners:
            cv2.fillConvexPoly(vis, c[0].astype(np.int32), (60, 200, 60))
    vis = cv2.resize(vis, (width, int(width * img.shape[0] / img.shape[1])))
    cv2.putText(vis, "scene: target seen" if found else "scene: no target", (6, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (60, 200, 60) if found else (0, 0, 255), 1, cv2.LINE_AA)
    return vis


def eye_view(img: np.ndarray, label: str, params: DetectorParams | None, width: int = EYE_W) -> np.ndarray:
    vis = draw_result(img, detect_pupil(img, params)) if params is not None else img.copy()
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    vis = cv2.resize(vis, (width, int(width * img.shape[0] / img.shape[1])))
    cv2.putText(vis, label, (6, vis.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return vis


def place_strip(screen: np.ndarray, views: list[np.ndarray | None], top: bool) -> np.ndarray:
    """Draw views on the screen: views[0] (scene) at the left, the rest packed against the right edge."""
    out = screen.copy()
    H, W = out.shape[:2]
    def put(v, x):
        y = MARGIN if top else H - MARGIN - v.shape[0]
        if x < 0 or x + v.shape[1] > W or y < 0 or y + v.shape[0] > H:
            return
        out[y:y + v.shape[0], x:x + v.shape[1]] = v
        cv2.rectangle(out, (x - 1, y - 1), (x + v.shape[1], y + v.shape[0]), EDGE, 1)
    if views and views[0] is not None:
        put(views[0], MARGIN)
    x = W - MARGIN
    for v in reversed([v for v in views[1:] if v is not None]):
        x -= v.shape[1]
        put(v, x)
        x -= GAP
    return out


class CameraInsets:
    """Builds the strip from the cameras' latest frames, refreshed at most `rate` times a second."""

    def __init__(self, cams: dict, cfg: dict, rate: float = 15.0):
        self.cams, self.period = cams, 1.0 / rate
        self.params = DetectorParams.from_config(cfg["pupil"])
        dict_name = cfg.get("calibration", {}).get("aruco_dict", "DICT_4X4_50")
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name)),
                                                cv2.aruco.DetectorParameters())
        self.views: list = [None, None, None]
        self.last = 0.0

    def update(self):
        now = time.perf_counter()
        if now - self.last < self.period:
            return
        self.last = now
        for i, role in enumerate(("scene", "eye", "eye2")):
            cam = self.cams.get(role)
            f = cam.latest() if cam is not None else None
            if f is None:
                continue
            self.views[i] = scene_view(f.image, self.detector) if role == "scene" else \
                eye_view(f.image, "left eye" if role == "eye" else "right eye", self.params)

    def draw(self, screen: np.ndarray, target_y: float | None) -> np.ndarray:
        """target_y: the current target's height as a fraction of the screen (None before the first target)."""
        self.update()
        return place_strip(screen, self.views, top=target_y is not None and target_y > 0.5)
