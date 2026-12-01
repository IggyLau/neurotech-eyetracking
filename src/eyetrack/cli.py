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


def pick_into_cfg(cfg, screen, eyes: int, need_scene: bool):
    """Camera picker screen; writes the chosen indices into cfg. Exits if the user quits."""
    from .protocol import pick_cameras
    picks = pick_cameras(cfg, screen, eyes=eyes, need_scene=need_scene)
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
            pick_into_cfg(cfg, tuple(args.screen), eyes=2 if args.mode == "3" else 1, need_scene=True)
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
        session = record(cfg, name=name, display=seq, mode=args.mode or "2")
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


def cmd_validate(args, cfg):
    from .protocol import run
    run(cfg, tuple(args.screen), align=not args.skip_align, short=args.short, process_after=not args.no_process,
        parts=args.only or None, trials_per_level=args.trials_per_level, seed=args.seed, use_mic=not args.no_mic,
        inset=not args.no_inset, effort=args.effort, eyes=args.eyes, eye_index=args.eye_index,
        eye2_index=args.eye2_index, scan_cameras=not args.no_scan, scene_index=args.scene_index)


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
    cfg = load_config(args.config)
    args.func(args, cfg)


if __name__ == "__main__":
    main()
