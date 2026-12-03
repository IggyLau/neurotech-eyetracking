"""Record raw eye + scene video with per-frame timestamps.

Session layout (data/<session>/):
    eye.avi, eye_ts.csv        frame_index, t_ns   (the left eye in two-eye mode)
    eye2.avi, eye2_ts.csv      second eye camera (two-eye modes only)
    scene.avi, scene_ts.csv    forward-facing camera
    markers.csv                t_ns, label   (keys pressed during recording)
    meta.json                  config + actual camera settings
    live_pupil.csv             real-time per-frame results (realtime.enabled; see realtime/worker.py)
    live_blinks.csv            blink / dropout events found live
    live_summary.json          live processing stats: dropped frames, latency percentiles
    tracker_status.csv         t_ns, level, text: each change of the on-screen tracker indicator

Raw video is kept so every metric can be recomputed later with better settings.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import platform
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ..pupil.detector import DetectorParams, detect_pupil, draw_result
from ..viz.live import PupilTrace, with_trace
from ..realtime.replay import draw_live, live_stats_text
from ..realtime.status import TrackerStatus, draw_status
from .camera import Camera, Frame

# Keys that drop a labelled marker into markers.csv, for test protocols
MARKER_KEYS = {
    ord("1"): "lights_off", ord("2"): "lights_on",
    ord("3"): "task_start", ord("4"): "task_end",
    ord("b"): "blink_cue", ord("m"): "marker",
    ord(" "): "solved",          # arithmetic: pressed the moment a problem is solved
}
# Camera modes: which cameras a recording uses. Every stream is stamped on the same clock (camera.py).
MODES = {
    "1": ("eye",),                      # one eye camera
    "2": ("eye", "scene"),              # one eye + scene camera
    "2eyes": ("eye", "eye2"),           # both eyes, no scene camera
    "3": ("eye", "eye2", "scene"),      # both eyes + scene camera
}
MODE_NAMES = {"1": "1 camera: eye", "2": "2 cameras: eye + scene", "2eyes": "2 cameras: both eyes",
              "3": "3 cameras: both eyes + scene"}


def mode_roles(mode: str | None, use_scene: bool = True) -> tuple[str, ...]:
    if mode is None:
        return MODES["2"] if use_scene else MODES["1"]
    if mode not in MODES:
        raise ValueError(f"Unknown camera mode {mode!r}; choose one of {', '.join(MODES)}")
    return MODES[mode]


# A held key auto-repeats every ~0.1 s; presses of the same key closer than this count once.
KEY_DEBOUNCE_S = 1.0


class StreamWriter:
    def __init__(self, path: Path, ts_path: Path, codec: str, fps: float):
        self.path, self.codec, self.fps = path, codec, fps
        self.writer: cv2.VideoWriter | None = None
        self.ts_file = open(ts_path, "w", newline="")
        self.ts = csv.writer(self.ts_file)
        self.ts.writerow(["frame_index", "t_ns"])
        self.n = 0
        self.size = None
        self.mismatched = 0     # frames whose size differs from the video's: VideoWriter silently drops them
        self.lock = threading.Lock()

    def write(self, frame: Frame):
        with self.lock:
            if self.writer is None:
                h, w = frame.image.shape[:2]
                self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*self.codec),
                                              self.fps, (w, h))
                self.size = (h, w)
            if frame.image.shape[:2] != self.size:
                self.mismatched += 1
            self.writer.write(frame.image)
            self.ts.writerow([self.n, frame.t_ns])
            self.n += 1

    def close(self):
        with self.lock:
            if self.writer is not None:
                self.writer.release()
            self.ts_file.close()


def new_session_dir(root: str | Path, name: str | None = None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(root) / (f"{stamp}_{name}" if name else stamp)
    path.mkdir(parents=True, exist_ok=False)
    return path


def record(cfg: dict, name: str | None = None, duration: float | None = None,
           use_scene: bool = True, preview: bool = True, display=None, realtime: bool | None = None,
           cameras: dict | None = None, eye_model=None, backend: str | None = None,
           block_when_full: bool = False, write_video: bool = True, mode: str | None = None,
           world_view=None) -> Path:
    """Record until q / duration / display finishes (or a replayed video ends).

    display: optional object with .frame(elapsed_s) -> (image, label) | None, shown
    full-screen instead of the preview (calibration targets). A marker is written
    every time its label changes.
    realtime: run detection + causal metrics on every eye frame and save live_pupil.csv
    (default: config realtime.enabled). cameras: {"eye": ..., "scene": ...} sources to use instead
    of opening the configured cameras (e.g. realtime.replay.ReplayCamera). block_when_full: make the
    eye source wait for the worker instead of dropping (as-fast-as-possible replays only).
    mode: camera mode from MODES ("1", "2", "2eyes", "3"); default is eye (+ scene if use_scene).
    The real-time worker runs on the first eye camera; a second eye gets preview-only detection.
    world_view: optional capture.worldview.WorldView, updated every loop with the scene frame and live gaze.
    """
    session = new_session_dir(cfg["recording"]["output_dir"], name)
    rec = cfg["recording"]
    if cameras is not None:
        cams = dict(cameras)
    else:
        cams = {}
        try:
            for role in mode_roles(mode, use_scene):
                cams[role] = Camera.from_config(cfg[f"{role}_camera"], role)
        except Exception:
            for c in cams.values():
                c.cap.release()
            raise

    if realtime is None:
        realtime = cfg.get("realtime", {}).get("enabled", False)
    proc = None
    if realtime:
        from ..realtime.worker import RealtimeProcessor
        if eye_model is None and cfg.get("realtime", {}).get("eye_model"):
            from ..realtime.online import load_eye_model
            eye_model = load_eye_model(cfg["realtime"]["eye_model"])
        proc = RealtimeProcessor(cfg, session, backend=backend, eye_model=eye_model,
                                 fps=cfg["eye_camera"]["fps"]).start()

    writers = {}
    for key, cam in cams.items():
        fps = cfg[f"{key}_camera"]["fps"]
        if write_video:
            writers[key] = StreamWriter(session / f"{key}.avi", session / f"{key}_ts.csv",
                                        rec.get(f"{key}_codec", rec["eye_codec"]), fps)
        write = writers[key].write if write_video else None
        if key == "eye" and proc is not None:
            def on_eye(frame, write=write):
                proc.submit(frame, block=block_when_full)   # hand off first: the encode below takes ~1 ms
                if write is not None:
                    write(frame)
            cam.on_frame = on_eye
        else:
            cam.on_frame = write

    markers_file = open(session / "markers.csv", "w", newline="")
    markers = csv.writer(markers_file)
    markers.writerow(["t_ns", "label"])

    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "mode": next((m for m, r in MODES.items() if r == tuple(cams)), None),
        "platform": platform.platform(),
        "clock": "time.perf_counter_ns",
        "config": cfg,
        "cameras": {k: c.actual for k, c in cams.items()},
        "camera_indices": {k: cfg[f"{k}_camera"].get("index") for k in cams if f"{k}_camera" in cfg},
    }
    if "eye2" in cams:
        from ..pipeline import eye_sides
        meta["sides"] = eye_sides(cfg)          # which eye each eye camera sees: {"eye": "left", "eye2": "right"}
    if display is not None and getattr(display, "meta", None):
        meta["calibration"] = display.meta      # which marker each calibration target is (calibration/board.py)

    # Without the real-time worker: preview-only pupil detection on the main thread, on the newest
    # frame at preview rate. With it, the preview just shows the worker's latest result.
    params = DetectorParams.from_config(cfg["pupil"])
    trace = PupilTrace(min_confidence=cfg["pupil"]["min_confidence"],
                       baseline_s=cfg["pupil_size"]["baseline_ms"] / 1000)
    last_eye_index, eye_vis = -1, None
    eye2_state = {"index": -1, "vis": None}     # preview-only detection on the second eye camera
    mirror = cfg["eye_camera"].get("mirror_preview", False)
    if mirror and params.search_zone:       # preview detection runs on the mirrored image
        x0, y0, x1, y1 = params.search_zone
        params = dataclasses.replace(params, search_zone=(1 - x1, y0, 1 - x0, y1))
    # On-screen tracker indicator (needs the real-time worker); changes are logged to tracker_status.csv
    tracker = TrackerStatus((cfg["eye_camera"]["height"], cfg["eye_camera"]["width"]),
                            min_fps=0.8 * cfg["eye_camera"]["fps"]) if proc is not None else None
    status_file = open(session / "tracker_status.csv", "w", newline="") if tracker else None
    status_log = csv.writer(status_file) if status_file else None
    if status_log:
        status_log.writerow(["t_ns", "level", "text"])
    last_status = None

    def current_status():
        nonlocal last_status
        tracker.add(proc.drain() if display is not None else [])
        st = tracker.status(video_ok=not (writers.get("eye") and writers["eye"].mismatched))
        if last_status is None or st.level != last_status.level:
            status_log.writerow([time.perf_counter_ns(), st.level, st.text])
            status_file.flush()
            if last_status is not None or st.level != "ok":
                print(f"  tracker: {st.text}")
        last_status = st
        return st

    print(f"Recording to {session}")
    print("Keys: q=stop  1=lights off  2=lights on  3=task start  4=task end  b=blink cue  m=marker")
    for cam in cams.values():
        cam.start()
    side_views = SideViews(cfg)
    insets = None
    if display is not None and getattr(display, "camera_insets", False):
        from .insets import CameraInsets
        insets = CameraInsets(cams, cfg)
    if display is not None:
        cv2.namedWindow("eyetrack targets", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("eyetrack targets", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    t0 = time.perf_counter()
    last_label = None
    last_press: dict[int, float] = {}
    try:
        while True:
            if duration and time.perf_counter() - t0 >= duration:
                break
            if getattr(cams["eye"], "finished", False):      # replayed video ended
                break
            key = -1
            if display is not None:
                out = display.frame(time.perf_counter() - t0)
                if out is None:
                    break
                img, label = out
                if label != last_label and label is not None:
                    markers.writerow([time.perf_counter_ns(), label])
                    markers_file.flush()
                last_label = label
                if insets is not None:
                    img = insets.draw(img, getattr(display, "target_y", None))
                if tracker is not None:
                    img = draw_status(img.copy(), current_status())
                if getattr(display, "inset_zone", None) and label not in getattr(display, "inset_hidden", ()):
                    views = []
                    for role in ("scene", "eye2"):          # left to right; the first eye goes in the corner
                        if role in cams:
                            v = side_views.get(role, cams[role])
                            if v is not None:
                                views.append(v)
                    if proc is not None:
                        pf, row = proc.latest()
                        if pf is not None:
                            zone = display.inset_zone
                            if mirror:      # draw_live mirrors the eye view, so the box flips with it
                                zone = (1 - zone[2], zone[1], 1 - zone[0], zone[3])
                            views.append(inset_view(draw_live(pf.image, row, mirror), zone))
                    img = place_insets(img, views)
                cv2.imshow("eyetrack targets", img)
                if world_view is not None:
                    world_view.update(cams.get("scene"), proc, label=last_label, mirror=mirror)
                key = cv2.waitKey(5) & 0xFF
            elif preview:
                tiles = []
                for k, cam in cams.items():
                    f = cam.latest()
                    if f is None:
                        continue
                    if k == "eye" and proc is not None:
                        rows = proc.drain()
                        tracker.add(rows)
                        for row in rows:
                            trace.add(row["t_capture_ns"] / 1e9, _as_result(row))
                        pf, row = proc.latest()
                        if pf is not None and pf.index != last_eye_index:
                            last_eye_index = pf.index
                            eye_vis = draw_live(pf.image, row, mirror)
                        if eye_vis is None:
                            continue
                        src = eye_vis
                    elif k == "eye":
                        if f.index != last_eye_index:
                            last_eye_index = f.index
                            img = cv2.flip(f.image, 1) if mirror else f.image   # preview only
                            r = detect_pupil(img, params)
                            trace.add(f.t_ns / 1e9, r)
                            eye_vis = draw_result(img, r)
                        src = eye_vis
                    elif k == "eye2":
                        if f.index != eye2_state["index"]:
                            eye2_state["index"] = f.index
                            m2 = cfg["eye2_camera"].get("mirror_preview", False)
                            img = cv2.flip(f.image, 1) if m2 else f.image
                            eye2_state["vis"] = draw_result(img, detect_pupil(img, DetectorParams.from_config(cfg["pupil"])))
                        src = eye2_state["vis"]
                    else:
                        src = f.image
                    img = cv2.resize(src, (480, int(480 * src.shape[0] / src.shape[1])))
                    label = live_stats_text(proc, cam) if (k == "eye" and proc is not None) else f"{k}: {cam.frame_count}"
                    cv2.putText(img, label, (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    if k == "eye" and tracker is not None:
                        img = draw_status(img, current_status(), scale=0.4)
                    tiles.append(with_trace(img, trace) if k == "eye" else img)
                if tiles:
                    h = max(t.shape[0] for t in tiles)
                    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
                    cv2.imshow("eyetrack record", np.hstack(tiles))
                if world_view is not None:
                    world_view.update(cams.get("scene"), proc, label="worldview", mirror=mirror)
                key = cv2.waitKey(15) & 0xFF
            else:
                time.sleep(0.05)
            if key == ord("q"):
                break
            if key in MARKER_KEYS:
                now = time.perf_counter()
                repeat = now - last_press.get(key, -1e9) < KEY_DEBOUNCE_S
                last_press[key] = now        # keeps a held key suppressed for as long as it repeats
                if repeat:
                    continue
                t_ns = time.perf_counter_ns()
                markers.writerow([t_ns, MARKER_KEYS[key]])
                markers_file.flush()
                trace.mark(t_ns / 1e9, MARKER_KEYS[key])
                print(f"  marker: {MARKER_KEYS[key]}")
                if display is not None and hasattr(display, "on_key"):
                    display.on_key(MARKER_KEYS[key], now - t0)
    finally:
        elapsed = time.perf_counter() - t0
        for cam in cams.values():
            cam.stop()
        if proc is not None:
            live = proc.stop()           # finishes every queued frame before returning
            meta["realtime"] = live
            print(f"Live processing: {live.get('processed')} frames at {live.get('processing_fps')} fps, "
                  f"dropped {live['dropped']}, latency p50 {live.get('latency_ms', {}).get('p50')} ms "
                  f"p95 {live.get('latency_ms', {}).get('p95')} ms")
        for w in writers.values():
            w.close()
        markers_file.close()
        if status_file:
            status_file.close()
        if preview or display is not None:
            cv2.destroyAllWindows()
        meta["duration_s"] = round(elapsed, 3)
        meta["frames"] = {k: w.n for k, w in writers.items()} or {k: c.frame_count for k, c in cams.items()}
        meta["fps_measured"] = {k: round(n / elapsed, 2) for k, n in meta["frames"].items()}
        meta["camera_recoveries"] = {k: c.recoveries for k, c in cams.items() if getattr(c, "recoveries", None)}
        (session / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"Saved {meta['frames']} frames in {elapsed:.1f}s -> fps {meta['fps_measured']}")
    return session


INSET_W = 320


def _small(img: np.ndarray, width: int = INSET_W) -> np.ndarray:
    vis = cv2.resize(img, (width, int(width * img.shape[0] / img.shape[1])))
    return cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR) if vis.ndim == 2 else vis


def inset_view(eye_vis: np.ndarray, zone, width: int = INSET_W) -> np.ndarray:
    """Small live eye view with the alignment box drawn on it."""
    vis = _small(eye_vis, width)
    vh, vw = vis.shape[:2]
    x0, y0, x1, y1 = zone
    cv2.rectangle(vis, (int(x0 * vw), int(y0 * vh)), (int(x1 * vw), int(y1 * vh)), (80, 200, 80), 1)
    return vis


def place_insets(screen_img: np.ndarray, views: list[np.ndarray], margin: int = 20, gap: int = 10) -> np.ndarray:
    """Views in a row along the bottom edge, the last one in the bottom-right corner. A view that doesn't
    fit on the screen is left out, along with every view to the left of it."""
    out = screen_img if screen_img.ndim == 3 else cv2.cvtColor(screen_img, cv2.COLOR_GRAY2BGR)
    out = out.copy()
    H, W = out.shape[:2]
    x = W - margin
    for v in reversed(views):
        vh, vw = v.shape[:2]
        if vh + margin > H or x - vw < 0:
            break
        out[H - margin - vh:H - margin, x - vw:x] = v
        cv2.rectangle(out, (x - vw - 1, H - margin - vh - 1), (x, H - margin), (120, 120, 120), 1)
        x -= vw + gap
    return out


def draw_inset(screen_img: np.ndarray, eye_vis: np.ndarray, zone, width: int = INSET_W,
               margin: int = 20) -> np.ndarray:
    """Small live eye view with the alignment box in the bottom-right corner of a protocol screen."""
    return place_insets(screen_img, [inset_view(eye_vis, zone, width)], margin)


class SideViews:
    """Small live views of the scene camera and the second eye camera for the protocol screen's corner,
    rebuilt at most `rate` times a second (the second eye's pupil detection runs here, off the recording path)."""

    def __init__(self, cfg: dict, rate: float = 15.0):
        self.cfg, self.period = cfg, 1.0 / rate
        self.params = DetectorParams.from_config(cfg["pupil"])
        self.views: dict[str, np.ndarray] = {}
        self.last: dict[str, float] = {}

    def get(self, role: str, cam) -> np.ndarray | None:
        now = time.perf_counter()
        if now - self.last.get(role, -1e9) >= self.period:
            f = cam.latest()
            if f is not None:
                self.last[role] = now
                img = f.image
                if role == "eye2":
                    if self.cfg.get("eye2_camera", {}).get("mirror_preview", False):
                        img = cv2.flip(img, 1)
                    img = draw_result(img, detect_pupil(img, self.params))
                vis = _small(img)
                cv2.putText(vis, "scene" if role == "scene" else "eye 2", (6, 18), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 0), 1, cv2.LINE_AA)
                self.views[role] = vis
        return self.views.get(role)


def _as_result(row: dict):
    """Live row -> PupilResult, for the PupilTrace strip."""
    from ..pupil.detector import PupilResult
    return PupilResult(found=bool(row["found"]), axis_minor=row["axis_minor"], axis_major=row["axis_major"],
                       confidence=row["confidence"] if row["valid"] else 0.0)
