"""Command-line entry point: eyetrack ui | probe | preview | live | record | board | calibrate | process | check | benchmark."""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import yaml

from .capture.recorder import MODES
from .config import load_config


def cmd_probe(args, cfg):
    from .capture.probe import probe
    probe(args.index, args.seconds)


def _eye_model_arg(args, cfg):
    from .realtime.online import load_eye_model
    path = getattr(args, "eye_model", None) or cfg.get("realtime", {}).get("eye_model")
    model = load_eye_model(path)
    if model is not None:
        print(f"Live gaze angles from eye model {path} (re-fit if the camera has moved)")
    return model


def cmd_live(args, cfg):
    """Live pupil-detection preview for positioning the camera and tuning LEDs/exposure.

    Every camera frame is processed by the real-time worker; the window shows the newest result
    (~60 Hz). Nothing is saved. --replay plays a recorded session/video through the same path.
    """
    import cv2
    import numpy as np
    from .capture.camera import Camera
    from .capture.recorder import MARKER_KEYS, _as_result
    from .realtime.replay import ReplayCamera, draw_live, resolve_video
    from .realtime.worker import RealtimeProcessor
    from .viz.live import PupilTrace, with_trace

    params_roi = cfg["pupil"].get("roi")
    zone = cfg["pupil"].get("search_zone")
    trace = PupilTrace(min_confidence=cfg["pupil"]["min_confidence"],
                       baseline_s=cfg["pupil_size"]["baseline_ms"] / 1000)
    mirror = cfg["eye_camera"].get("mirror_preview", False)
    if args.replay:
        video, ts = resolve_video(args.replay)
        cam = ReplayCamera(video, ts, speed=args.speed)
    else:
        cam = Camera.from_config(cfg["eye_camera"], "eye")
    eye_model = _eye_model_arg(args, cfg)
    proc = RealtimeProcessor(cfg, None, backend=args.backend, eye_model=eye_model,
                             fps=cfg["eye_camera"]["fps"]).start()
    cam.on_frame = proc.submit
    cam.start()
    print("Live view. Keys: q=quit, m (or 1-4, b) = mark the trace (not saved). "
          "Aim for a dark round pupil, small glints, confidence > 0.8.")
    t_last, n_last, p_last, fps, pfps = time.perf_counter(), 0, 0, 0.0, 0.0
    n_done, lat = 0, []
    try:
        while not getattr(cam, "finished", False):
            for row in proc.drain():
                trace.add(row["t_capture_ns"] / 1e9, _as_result(row))
                lat.append(row["latency_ms"])
                n_done += 1
            f, row = proc.latest()
            if f is None:
                if cv2.waitKey(5) & 0xFF == ord("q"):
                    break
                continue
            vis = draw_live(f.image, row, mirror, eye_model)
            now = time.perf_counter()
            if now - t_last >= 1:
                fps = (cam.frame_count - n_last) / (now - t_last)
                pfps = (n_done - p_last) / (now - t_last)
                t_last, n_last, p_last = now, cam.frame_count, n_done
                lat = lat[-int(max(pfps, 1)):]
            p95 = float(np.percentile(lat, 95)) if lat else float("nan")
            cv2.putText(vis, f"camera {fps:.0f} fps  processed {pfps:.0f} fps  latency p95 {p95:.1f} ms  "
                             f"dropped {proc.dropped}", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 2)
            if zone:            # pupil.search_zone: the detector only accepts a pupil centred in here
                zx0, zy0, zx1, zy1 = zone
                if mirror:
                    zx0, zx1 = 1 - zx1, 1 - zx0
                vh, vw = vis.shape[:2]
                cv2.rectangle(vis, (int(zx0 * vw), int(zy0 * vh)), (int(zx1 * vw), int(zy1 * vh)), (80, 200, 80), 1)
            if params_roi:
                x, y, w, h = params_roi
                x = vis.shape[1] - x - w if mirror else x
                cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 255), 1)
            cv2.imshow("eyetrack live", with_trace(vis, trace))
            key = cv2.waitKey(15) & 0xFF          # display ~50 Hz; processing runs at the camera rate
            if key == ord("q"):
                break
            if key in MARKER_KEYS:
                trace.mark(time.perf_counter(), MARKER_KEYS[key])
    finally:
        cam.stop()
        s = proc.stop()
        cv2.destroyAllWindows()
        print(f"Processed {s['processed']} frames at {s['processing_fps']} fps, dropped {s['dropped']}, "
              f"latency p50 {s['latency_ms']['p50']} ms p95 {s['latency_ms']['p95']} ms")


def cmd_record(args, cfg):
    from .capture.recorder import record
    record(cfg, args.name, args.duration, use_scene=not args.eye_only, preview=not args.no_preview,
           realtime=False if args.no_realtime else None, eye_model=_eye_model_arg(args, cfg),
           backend=args.backend, mode=args.mode)


def pick_into_cfg(cfg, screen, eyes: int, need_scene: bool, scene_uvc: dict | None = None):
    """Camera picker screen; writes the chosen indices into cfg. Exits if the user quits.
    scene_uvc: settings sent to the scene camera while the picker is open (calibration exposure)."""
    from .protocol import pick_cameras
    picks = pick_cameras(cfg, screen, eyes=eyes, need_scene=need_scene, scene_uvc=scene_uvc)
    if picks is None:
        raise SystemExit("Cancelled.")
    for role, idx in picks.items():
        cfg[f"{role}_camera"]["index"] = idx
    print("Cameras: " + ", ".join(f"{r} = index {i}" for r, i in picks.items()), flush=True)


def cmd_preview(args, cfg):
    from .capture.multiview import preview
    if not args.no_pick:
        pick_into_cfg(cfg, tuple(args.screen), eyes=2 if args.mode in ("2eyes", "3") else 1,
                      need_scene=args.mode in ("2", "3"))
    preview(cfg, args.mode, calibration=args.calibration)


def cmd_dashboard(args, cfg):
    from .capture.dashboard import run_dashboard
    run_dashboard(cfg, use_scan=not args.no_scan)


def cmd_board(args, cfg):
    from .calibration.board import write_board_pdf
    b = cfg["calibration"]["board"]
    out = Path(args.out or Path(cfg["recording"]["output_dir"]) / "calibration_board.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    d = args.distance_cm or b["distance_cm"]
    write_board_pdf(out, d, args.spread_deg or b["spread_deg"], args.marker_cm or b["marker_cm"],
                    cfg["calibration"]["aruco_dict"])
    print(f"Wrote {out}. Print at 100% scale and follow the layout on page 1.")


def cmd_ui(args, cfg):
    from .ui import run_ui
    run_ui(args.config)


def cmd_realtime_bench(args, cfg):
    """Replay a recorded eye video through record() + the real-time worker and report throughput."""
    from .capture.recorder import record
    from .realtime.replay import ReplayCamera, compare_with_offline, resolve_video

    video, ts = resolve_video(args.path)
    speed = 0.0 if args.fast else args.speed
    cam = ReplayCamera(video, ts, speed=speed, max_frames=args.max_frames, start_frame=args.start_frame)
    if args.out:
        cfg["recording"]["output_dir"] = args.out
    session = record(cfg, name="realtime_bench", cameras={"eye": cam}, preview=args.display, realtime=True,
                     eye_model=_eye_model_arg(args, cfg), backend=args.backend, block_when_full=args.fast,
                     write_video=not args.no_video)
    live = json.loads((session / "live_summary.json").read_text())
    meta = json.loads((session / "meta.json").read_text())
    report = {"source": str(video), "speed": "fast (blocking)" if args.fast else speed,
              "session": str(session), "source_frames_delivered": cam.frame_count,
              "delivery_fps": meta["fps_measured"].get("eye"), **live,
              "worker_cpu_per_frame_ms": round(1000 * live["worker_cpu_s"] / max(live["processed"], 1), 3)
              if "worker_cpu_s" in live else None,
              "worker_core_utilisation": round(live["worker_cpu_s"] / live["wall_s"], 3)
              if "worker_cpu_s" in live and live["wall_s"] else None}
    offline = Path(args.path) / "pupil.csv" if Path(args.path).is_dir() else None
    if offline is not None and offline.exists():
        report["vs_offline"] = compare_with_offline(session / "live_pupil.csv", offline, args.start_frame)
    (session / "realtime_bench.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


def cmd_calibrate(args, cfg):
    from .calibration.targets import CALIBRATION_POINTS, VALIDATION_POINTS, TargetSequence
    from .capture.recorder import record
    from .pipeline import calibrate_from_session

    if args.session:
        session = Path(args.session)
    else:
        if args.mode in ("1", "2eyes"):
            raise SystemExit("Calibration needs the scene camera: use --mode 2 or --mode 3.")
        if not args.no_pick:
            pick_into_cfg(cfg, tuple(args.screen), eyes=2 if args.mode == "3" else 1, need_scene=True,
                          scene_uvc=calibration_exposure(cfg)["scene_camera"].get("uvc"))
        if args.board:
            from .calibration.board import BoardSequence
            b = cfg["calibration"]["board"]
            seq = BoardSequence(dwell_s=args.dwell or b["dwell_s"], screen=tuple(args.screen), speak=not args.quiet,
                                distance_cm=args.distance_cm or b["distance_cm"], spread_deg=b["spread_deg"])
        else:
            labels = ([f"cal_{i}" for i in range(len(CALIBRATION_POINTS))] +
                      [f"val_{i}" for i in range(len(VALIDATION_POINTS))])
            seq = TargetSequence(CALIBRATION_POINTS + VALIDATION_POINTS, labels, tuple(args.screen), args.dwell or 2.0,
                                 dict_name=cfg["calibration"]["aruco_dict"], camera_insets=not args.no_views)
        name = "calibration_check" if args.check_with else "calibration"
        session = record(calibration_exposure(cfg), name=name, display=seq, mode=args.mode or "2")
    calibrate_from_session(session, cfg, check_with=args.check_with)


def cmd_process(args, cfg):
    from .pipeline import process
    aois = None
    if args.aois:
        aois = (yaml.safe_load if args.aois.endswith((".yaml", ".yml")) else json.loads)(Path(args.aois).read_text())
    process(args.path, cfg, args.calibration, aois, args.annotate, args.overlay, args.max_frames)


def cmd_benchmark(args, cfg):
    import pandas as pd
    pd.set_option("display.width", 200)
    pd.set_option("display.precision", 3)
    if args.dataset == "lund":
        from .benchmark import lund
        root = args.root or "data/datasets/lund2013"
        print("Expert vs expert saccade agreement (ceiling):", lund.human_ceiling(Path(root)))
        df = lund.run(root, cfg, rates=args.rates, noises=args.noise, loss=args.loss)
        print(lund.summarise(df).to_string())
    elif args.dataset == "compare":
        from .benchmark import compare
        root = args.root or "data/datasets/lund2013"
        rate = 120 if args.rates == [500, 120, 60, 24] else args.rates[0]
        print(compare.run(root, cfg, rate=rate, noises=args.noise).to_string(index=False))
    else:
        from .benchmark import lpw
        from .pupil.detector import DetectorParams
        root = args.root or "data/datasets/lpw"
        params = dataclasses.replace(DetectorParams.from_config(cfg["pupil"]), search_zone=None)  # not aligned to it
        df = lpw.run(root, params, step=args.step)
        print(json.dumps(lpw.summarise(df, cfg["pupil"]["min_confidence"]), indent=2))


def cmd_check(args, cfg):
    from .validation import check, format_report
    test, checks = check(args.path, args.test, nominal_fps=cfg["eye_camera"]["fps"],
                         expected_saccades=args.expected_saccades)
    print(format_report(args.path, test, checks))


CALIBRATION_EXPOSURE_MS = 6   # scene camera, calibration only; scene_camera.uvc.calibration_exposure_ms overrides
# Calibration runs on a low fixed exposure with the screen brightness turned up, so the bright screen and its markers
# don't wash out. Auto exposure meters the whole room and missed the marker in about half the frames (2026-12-02:
# auto 54%, fixed 1-8 ms 100%). 8 ms still looked bright, so the default is 6 ms.


def calibration_exposure(cfg: dict) -> dict:
    """Copy of cfg whose scene camera uses the fixed calibration exposure. Use it only for calibration recordings."""
    import copy
    uvc = (cfg.get("scene_camera") or {}).get("uvc")
    if not uvc:
        return cfg              # no UVC control for this camera: nothing to set
    out = copy.deepcopy(cfg)
    u = out["scene_camera"]["uvc"]
    u["exposure_ms"] = u.get("calibration_exposure_ms") or CALIBRATION_EXPOSURE_MS
    u["auto_exposure"] = False
    print(f"Calibration: scene camera exposure fixed at {u['exposure_ms']} ms. Turn your screen brightness up.",
          flush=True)
    return out


def normal_exposure(cfg: dict) -> dict:
    """Copy of cfg with the scene camera on auto exposure. Every command except calibration runs this way.

    The camera keeps the last UVC setting until it is replugged, so auto is sent explicitly. Otherwise the fixed
    calibration exposure would carry over into the light test, reading and the world view.
    """
    import copy
    if not (cfg.get("scene_camera") or {}).get("uvc"):
        return cfg
    out = copy.deepcopy(cfg)
    out["scene_camera"]["uvc"].pop("exposure_ms", None)
    out["scene_camera"]["uvc"]["auto_exposure"] = True
    return out


CAL_MIN_TARGETS = 7        # of 9 calibration targets found in the scene camera, for --calibrate-first to go on
CAL_MAX_ERROR_DEG = 5.0    # mean error on the held-out targets; good runs on this build gave 0.8-3.3 deg


def calibration_check(result: dict, n_targets: int) -> tuple[bool, str]:
    """Did a calibration find enough targets and land close enough on the held-out ones?

    Also switches calibration.json to whichever mapping (jeo or poly) did better on the held-out targets.
    Returns (passed, one-line summary).
    """
    eye = (result.get("eyes") or {}).get("eye") or {}
    found = int(eye.get("calibration_targets") or 0)
    acc = [e for e in result.get("mean_errors", []) if e["role"] == "eye" and e["kind"] == "accuracy"
           and e["error_deg"] == e["error_deg"]]
    best = min(acc, key=lambda e: e["error_deg"]) if acc else None
    path = result.get("calibration_file")
    if best is not None and path:
        d = json.loads(Path(path).read_text())
        if d.get("method") != best["method"]:
            d["method"] = best["method"]
            Path(path).write_text(json.dumps(d, indent=2))
    err = f"{best['error_deg']:.1f} deg ({best['method']})" if best else "not measured"
    ok = bool(path) and found >= CAL_MIN_TARGETS and best is not None and best["error_deg"] <= CAL_MAX_ERROR_DEG
    return ok, (f"Calibration {'passed' if ok else 'not good enough'}: found {found} of {n_targets} targets, "
                f"error on held-out targets {err}. Needs {CAL_MIN_TARGETS}+ targets and under "
                f"{CAL_MAX_ERROR_DEG:.0f} deg.")


def calibration_gate_screen(screen, ok: bool, text: str) -> bool:
    """Fullscreen result after --calibrate-first. Passed: shows it for 3 s and returns True. Not passed: waits
    for R (redo, returns False) or Q / Esc (quit)."""
    import cv2
    import numpy as np
    w, h = screen
    img = np.full((h, w, 3), 40, np.uint8)
    lines = text.replace(". Needs", ".\nNeeds").split("\n")
    if ok:
        lines += ["", "Starting the test..."]
    else:
        lines += ["", "Keep your head still, hands off the laptop, eyes on each red dot.",
                  "R = redo the calibration     Q = quit"]
    for i, line in enumerate(lines):
        cv2.putText(img, line, (60, h // 3 + 50 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (120, 230, 120) if ok and i == 0 else (255, 255, 255) if i else (80, 160, 255), 2, cv2.LINE_AA)
    win = "eyetrack calibration result"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow(win, img)
    t0 = time.time()
    try:
        while True:
            key = cv2.waitKey(50) & 0xFF
            if ok and time.time() - t0 > 3:
                return True
            if not ok and key in (ord("r"), ord("R")):
                return False
            if key in (ord("q"), ord("Q"), 27):
                raise SystemExit("Quit after calibration; validate was not started.")
    finally:
        cv2.destroyWindow(win)
        cv2.waitKey(1)


def cmd_validate(args, cfg):
    from .protocol import run
    world_view = args.world_view
    segment_weights = None
    if args.segment:
        from .capture import segment
        if not (world_view or args.calibrate_first):
            raise SystemExit("--segment draws on the world view: add --calibrate-first or --world-view FILE.")
        segment.check_available()       # before the calibration, not after it
        segment_weights = args.segment_weights or segment.DEFAULT_WEIGHTS
        if not Path(segment_weights).exists():
            raise SystemExit(f"--segment: weights not found at {segment_weights}. Pass --segment-weights.")
    eyes, eye_index, scene_index, scan = args.eyes, args.eye_index, args.scene_index, not args.no_scan
    if args.roam and not (args.calibrate_first or world_view):
        raise SystemExit("--roam draws gaze on the world view: add --calibrate-first or --world-view FILE.")
    if args.record and not args.calibrate_first:
        raise SystemExit("--record follows a calibration: add --calibrate-first.")
    if args.calibrate_first:
        if args.eyes == 2:
            raise SystemExit("--calibrate-first calibrates one eye plus the scene camera; drop --eyes 2.")
        if world_view:
            raise SystemExit("Use either --calibrate-first or --world-view FILE, not both.")
        from .calibration.targets import CALIBRATION_POINTS, VALIDATION_POINTS, TargetSequence
        from .capture.recorder import record
        from .pipeline import calibrate_from_session
        if scan:   # the camera screen already runs on the calibration exposure, so it has settled before the targets
            pick_into_cfg(cfg, tuple(args.screen), eyes=1, need_scene=True,
                          scene_uvc=calibration_exposure(cfg)["scene_camera"].get("uvc"))
        labels = ([f"cal_{i}" for i in range(len(CALIBRATION_POINTS))] +
                  [f"val_{i}" for i in range(len(VALIDATION_POINTS))])
        while True:
            seq = TargetSequence(CALIBRATION_POINTS + VALIDATION_POINTS, labels, tuple(args.screen), 2.0,
                                 dict_name=cfg["calibration"]["aruco_dict"], camera_insets=True)
            session = record(calibration_exposure(cfg), name="calibration", display=seq, mode="2")
            try:
                result = calibrate_from_session(session, cfg)   # prints the errors, held-out ones included
            except SystemExit as e:                             # no target found at all
                print(e)
                result = {}
            ok, text = calibration_check(result, len(CALIBRATION_POINTS))
            print(text, flush=True)
            if calibration_gate_screen(tuple(args.screen), ok, text):
                break
        world_view = result["calibration_file"]
        print(f"Calibration saved to {world_view}. Scene camera back on auto exposure: you can turn the screen "
              "brightness back down. Starting validate with the world view.", flush=True)
        # the cameras are now chosen, so validate doesn't ask again
        eyes, eye_index, scene_index, scan = 1, cfg["eye_camera"]["index"], cfg["scene_camera"]["index"], False
        if args.record:
            # Free recording instead of the test: the world view (scene + gaze, eye beside it) for args.record seconds,
            # on auto exposure, with the cameras just picked. Segment it afterwards offline.
            from .capture.worldview import open_world_view
            wv = open_world_view(cfg, world_view, args.screen[0], segment_weights=segment_weights)
            print(f"Recording the world view for {args.record:g} s. Look around; q stops early.", flush=True)
            session = record(cfg, name="worldview", duration=args.record, mode="2", world_view=wv)
            print(f"World view recording saved to {session}", flush=True)
            return
    run(cfg, tuple(args.screen), align=not args.skip_align, short=args.short, process_after=not args.no_process,
        parts=args.only or None, trials_per_level=args.trials_per_level, seed=args.seed, use_mic=not args.no_mic,
        inset=not args.no_inset, effort=args.effort, eyes=eyes, eye_index=eye_index,
        eye2_index=args.eye2_index, scan_cameras=scan, scene_index=scene_index, world_view=world_view,
        segment_weights=segment_weights, light_flashes=args.light_flashes)
    if args.roam:
        # Free roam after the test: the world view (scene + gaze, eye beside it) until q, on auto exposure.
        from .capture.recorder import record
        from .capture.worldview import open_world_view
        wv = open_world_view(cfg, world_view, args.screen[0], segment_weights=segment_weights)
        print("Free roam: look around. Press q in the record window to stop.", flush=True)
        session = record(cfg, name="freeroam", duration=None, mode="2", world_view=wv)
        print(f"Free roam saved to {session}", flush=True)


DEMO_STEPS = ["validate", "--calibrate-first", "--only", "light", "reading", "--light-flashes", "2", "--roam",
              "--skip-align", "--no-process"]


def cmd_demo(args, cfg):
    """The fixed live-demo run. Same order every time, no options that change it:
    camera screen -> calibration (fixed low exposure, redo until it passes) -> light test (eye only) ->
    reading (world view beside the eye) -> free roam with the world view until q. Sessions are processed afterwards."""
    argv = (["--config", args.config] if args.config else []) + DEMO_STEPS + ["--screen", *map(str, args.screen)]
    if args.segment:
        argv += ["--segment"] + (["--segment-weights", args.segment_weights] if args.segment_weights else [])
    print("Demo: camera screen -> calibration -> light test -> reading -> free roam (q to stop)", flush=True)
    main(argv)


def cmd_answer_test(args, cfg):
    from .answers import run_answer_test, score_answer_test
    if args.rescore:
        score_answer_test(args.rescore)
    else:
        run_answer_test(args.n, cfg["recording"]["output_dir"], seed=args.seed)


def cmd_viewer(args, cfg):
    from .viz.viewer import make_viewer
    path = make_viewer(args.path, args.part, cfg=cfg)
    print(f"Open {path} (double-click it, or `open {path}`)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="eyetrack", description=__doc__)
    p.add_argument("--config", help="YAML file overriding config/default.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("probe", help="list cameras; with --index, measure real fps per mode")
    s.add_argument("--index", type=int)
    s.add_argument("--seconds", type=float, default=3.0)
    s.set_defaults(func=cmd_probe)

    s = sub.add_parser("live", help="live pupil-detection preview on the eye camera (every frame processed)")
    s.add_argument("--replay", metavar="SESSION", help="play a recorded session folder / eye video instead of the camera")
    s.add_argument("--speed", type=float, default=1.0, help="--replay speed (1 = real time)")
    s.add_argument("--backend", choices=["thread", "process"], help="real-time worker (default: config realtime.backend)")
    s.add_argument("--eye-model", help="session folder / metrics_summary.json with a fitted eye model: live yaw/pitch")
    s.set_defaults(func=cmd_live)

    s = sub.add_parser("record", help="record raw eye (+scene) video with timestamps")
    s.add_argument("--name", help="label appended to the session folder name")
    s.add_argument("--duration", type=float, help="seconds; default: until q")
    s.add_argument("--eye-only", action="store_true")
    s.add_argument("--no-preview", action="store_true")
    s.add_argument("--no-realtime", action="store_true", help="don't process frames live (no live_pupil.csv)")
    s.add_argument("--backend", choices=["thread", "process"], help="real-time worker (default: config realtime.backend)")
    s.add_argument("--eye-model", help="session folder / metrics_summary.json with a fitted eye model: live yaw/pitch")
    s.add_argument("--mode", choices=list(MODES), help="cameras: 1 = eye, 2 = eye + scene, 2eyes = both eyes, "
                                                        "3 = both eyes + scene (default: 2, or 1 with --eye-only)")
    s.set_defaults(func=cmd_record)

    s = sub.add_parser("preview", help="live view of every camera in a mode, with pupil detection on the eyes")
    s.add_argument("--mode", choices=list(MODES), default="3")
    s.add_argument("--calibration", metavar="CALIBRATION_JSON",
                   help="draw each eye's eyeball and gaze ray, using the eye models in this calibration.json")
    s.add_argument("--screen", type=int, nargs=2, default=[1440, 900], metavar=("W", "H"))
    s.add_argument("--no-pick", action="store_true",
                   help="skip the camera picker and use the camera indices in the config")
    s.set_defaults(func=cmd_preview)

    s = sub.add_parser("dashboard", help="live camera health: frame rate, drops, brightness; pupil, confidence "
                                         "and precision on the NIR eye cameras")
    s.add_argument("--no-scan", action="store_true",
                   help="use the configured camera indices instead of finding the NIR cameras")
    s.set_defaults(func=cmd_dashboard)

    s = sub.add_parser("board", help="write a printable calibration board (PDF) for `calibrate --board`")
    s.add_argument("--out", help="PDF path (default: <recording.output_dir>/calibration_board.pdf)")
    s.add_argument("--distance-cm", type=float, help="eye to board (default: calibration.board.distance_cm)")
    s.add_argument("--spread-deg", type=float, help="outer targets' angle from the centre")
    s.add_argument("--marker-cm", type=float, help="printed marker width")
    s.set_defaults(func=cmd_board)

    s = sub.add_parser("ui", help="window for choosing the camera mode and running preview, record, calibrate "
                                  "and process")
    s.set_defaults(func=cmd_ui)

    s = sub.add_parser("realtime-bench", help="replay a recorded eye video through the live pipeline; report fps, "
                                              "dropped frames and latency")
    s.add_argument("path", help="session folder (eye.avi + eye_ts.csv) or an eye video")
    s.add_argument("--speed", type=float, default=1.0, help="replay speed, 1 = the original frame timing")
    s.add_argument("--fast", action="store_true", help="as fast as possible (the replay waits for the worker)")
    s.add_argument("--max-frames", type=int)
    s.add_argument("--start-frame", type=int, default=0)
    s.add_argument("--backend", choices=["thread", "process"])
    s.add_argument("--display", action="store_true", help="show the record preview window during the replay")
    s.add_argument("--no-video", action="store_true", help="don't re-encode eye.avi (measures processing alone)")
    s.add_argument("--eye-model", help="session folder / metrics_summary.json with a fitted eye model")
    s.add_argument("--out", help="output root (default: recording.output_dir)")
    s.set_defaults(func=cmd_realtime_bench)

    s = sub.add_parser("calibrate", help="record gaze at known targets and fit gaze -> scene-camera mapping per eye")
    s.add_argument("--session", help="re-fit from an existing calibration recording instead of recording")
    s.add_argument("--mode", choices=["2", "3"], help="2 = one eye + scene (default), 3 = both eyes + scene")
    s.add_argument("--board", action="store_true", help="use the printed board (`eyetrack board`) instead of "
                                                        "targets on the laptop screen")
    s.add_argument("--distance-cm", type=float, help="--board: eye to board (default calibration.board.distance_cm)")
    s.add_argument("--quiet", action="store_true", help="--board: don't speak the marker numbers")
    s.add_argument("--check-with", metavar="CALIBRATION_JSON",
                   help="score an existing calibration on this session instead of fitting (parallax check)")
    s.add_argument("--screen", type=int, nargs=2, default=[1440, 900], metavar=("W", "H"))
    s.add_argument("--dwell", type=float, help="seconds per target (default 2 on screen, calibration.board.dwell_s)")
    s.add_argument("--no-pick", action="store_true",
                   help="skip the camera screen and use the indices in the config")
    s.add_argument("--no-views", action="store_true",
                   help="screen targets: hide the live scene and eye camera views along the screen edge")
    s.set_defaults(func=cmd_calibrate)

    s = sub.add_parser("process", help="compute pupil, blink, saccade/fixation (and gaze) metrics")
    s.add_argument("path", help="session folder or an eye video file")
    s.add_argument("--calibration", help="calibration.json from `eyetrack calibrate`")
    s.add_argument("--aois", help="YAML/JSON {name: [x, y, w, h]} in scene px (needs --calibration)")
    s.add_argument("--annotate", action="store_true", help="also write eye_annotated.mp4")
    s.add_argument("--overlay", action="store_true", help="also write overlay.mp4 (gaze on scene)")
    s.add_argument("--max-frames", type=int)
    s.set_defaults(func=cmd_process)

    s = sub.add_parser("benchmark", help="score detectors against labelled datasets in data/datasets/")
    s.add_argument("dataset", choices=["lund", "lpw", "compare"],
                   help="compare: this package's saccade detectors vs pymovements and REMoDNaV on Lund2013")
    s.add_argument("--root", help="dataset folder (default data/datasets/lund2013 or data/datasets/lpw)")
    s.add_argument("--rates", type=float, nargs="+", default=[500, 120, 60, 24], help="lund: simulated Hz")
    s.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.2, 0.5], help="lund: added noise, deg")
    s.add_argument("--loss", choices=["none", "random", "saccade"], default="none",
                   help="lund: simulate lost frames (random 1-4 frame runs, or tracking lost during saccades)")
    s.add_argument("--step", type=int, default=10, help="lpw: evaluate every Nth frame")
    s.set_defaults(func=cmd_benchmark)

    s = sub.add_parser("check", help="grade a processed session against docs/validation_protocol.md")
    s.add_argument("path", help="processed session folder")
    s.add_argument("--test", choices=["t1_fixation", "t2_ninepoint", "t3_blinks", "t4_saccades", "t5_light",
                                      "t6_arithmetic"], help="default: taken from the folder name")
    s.add_argument("--expected-saccades", type=int, default=30, help="t4: number of target jumps")
    s.set_defaults(func=cmd_check)

    s = sub.add_parser("demo", help="the fixed live demo: camera screen, calibration, light test, reading, then free "
                                    "roam with the world view until q")
    s.add_argument("--screen", type=int, nargs=2, default=[1440, 900], metavar=("W", "H"))
    s.add_argument("--segment", action="store_true", help="live object segmentation in the world view (needs the "
                                                          "segmentation python, see README)")
    s.add_argument("--segment-weights", metavar="PT", default=None)
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("validate", help="guided session: align the camera, then an on-screen pupil/blink/reading "
                                        "protocol, then a report")
    s.add_argument("--screen", type=int, nargs=2, default=[1440, 900], metavar=("W", "H"))
    s.add_argument("--skip-align", action="store_true", help="go straight to the protocol")
    s.add_argument("--eyes", type=int, choices=[1, 2],
                   help="1 = one eye camera, 2 = both (eye camera left, eye2 camera right); default: ask on the start screen")
    s.add_argument("--eye-index", type=int, help="camera index of the (left) eye camera; skips the camera picker")
    s.add_argument("--eye2-index", type=int, help="camera index of the right eye camera")
    s.add_argument("--scene-index", type=int,
                   help="also record this scene camera (the picker can choose one too); saved, not analysed")
    s.add_argument("--no-scan", action="store_true",
                   help="don't scan for cameras; use the indices in the config")
    s.add_argument("--no-inset", action="store_true",
                   help="hide the live camera views in the bottom-right corner (always hidden during the light test)")
    s.add_argument("--short", action="store_true", help="fewer repetitions (~2.5 min) for a quick try")
    s.add_argument("--no-process", action="store_true", help="only record")
    s.add_argument("--effort", choices=["digit_span", "arithmetic"], default="digit_span",
                   help="mental-effort task in a full run (default digit_span)")
    s.add_argument("--only", nargs="+", choices=["baseline", "targets", "blinks", "light", "reading", "digit_span", "arithmetic"],
                   help="run only these parts, e.g. --only digit_span")
    s.add_argument("--trials-per-level", type=int,
                   help="digit lists per length (default 4) and arithmetic problems per difficulty (default 2)")
    s.add_argument("--seed", type=int, help="fix the digit lists and arithmetic problems, to repeat the same set")
    s.add_argument("--no-mic", action="store_true", help="don't record or score spoken answers")
    s.add_argument("--world-view", metavar="CALIBRATION_JSON",
                   help="also show a window with the live scene camera and the gaze point (needs a scene camera "
                        "and a calibration.json from `eyetrack calibrate --mode 2`)")
    s.add_argument("--light-flashes", type=int, metavar="N",
                   help="white flashes in the light test (default 1 with --short, else 3; the demo uses 2)")
    s.add_argument("--roam", action="store_true",
                   help="after the test, record a free-roam world view until q (needs --calibrate-first or --world-view)")
    s.add_argument("--record", type=float, metavar="SECONDS",
                   help="with --calibrate-first: after calibration passes, record the world view for SECONDS "
                        "instead of running the test")
    s.add_argument("--calibrate-first", action="store_true",
                   help="run the on-screen calibration (one eye + scene) first, then validate with the world view")
    s.add_argument("--segment", action="store_true",
                   help="demo: live object segmentation and 'Looking at: <object>' in the world view. Needs torch and "
                        "ultralytics, so run it with the segenv python (see README)")
    s.add_argument("--segment-weights", metavar="PT", default=None,
                   help="YOLOE weights for --segment (default: the room-vocabulary yoloe-11m-seg in data/analysis)")
    s.set_defaults(func=cmd_validate)

    s = sub.add_parser("answer-test", help="check SPACE timing, microphone and number transcription")
    s.add_argument("-n", type=int, default=6, help="numbers to say")
    s.add_argument("--seed", type=int)
    s.add_argument("--rescore", metavar="SESSION", help="re-score a saved answer-test session")
    s.set_defaults(func=cmd_answer_test)

    s = sub.add_parser("viewer", help="frame-by-frame video viewer for a processed validate session")
    s.add_argument("path", help="processed session folder")
    s.add_argument("--part", default="all", help="'all' (whole session, default) or one protocol part",
                   choices=["all", "baseline", "targets", "blinks", "light", "reading", "digit_span", "arithmetic"])
    s.set_defaults(func=cmd_viewer)

    args = p.parse_args(argv)
    cfg = normal_exposure(load_config(args.config))   # auto everywhere; calibration_exposure() overrides it
    args.func(args, cfg)


if __name__ == "__main__":
    main()
