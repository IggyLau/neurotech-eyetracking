"""The live world view's drawing step, on synthetic data (no cameras)."""

import numpy as np

from eyetrack.capture.worldview import render_world


class FakeCal:
    """Maps pupil px to scene px by a fixed scale and offset."""
    scene_size = (1280, 720)
    eyes = {"eye": {}}

    def predict(self, role, px, py, method=None):
        return 2.0 * np.asarray(px) + 100, 1.5 * np.asarray(py) + 50


SCENE = np.full((720, 1280, 3), 120, np.uint8)


def _row(cx=300.0, cy=200.0, conf=0.9, found=True):
    return {"found": found, "cx": cx, "cy": cy, "confidence": conf}


def test_dot_lands_where_the_calibration_says():
    img, gaze = render_world(SCENE, _row(), FakeCal(), 0.5)
    assert gaze == (700.0, 350.0)
    assert (img[350, 700] != 120).any() or (img[345:356, 695:706] != 120).any()
    assert (SCENE == 120).all()                      # the input frame isn't drawn on


def test_dot_scales_with_the_scene_size():
    half = np.full((360, 640, 3), 120, np.uint8)
    img, gaze = render_world(half, _row(), FakeCal(), 0.5)
    assert gaze == (350.0, 175.0)
    assert (img != 120).any()


def test_no_dot_for_low_confidence_nan_or_not_found():
    for row in (_row(conf=0.2), _row(cx=np.nan), _row(found=False), None):
        img, gaze = render_world(SCENE, row, FakeCal(), 0.5)
        assert gaze is None
        assert (img == 120).all()


def test_not_calibrated_note_when_there_is_no_calibration():
    img, gaze = render_world(SCENE, _row(), None, 0.5)
    assert gaze is None
    assert (img != 120).any()                        # the note is drawn
    assert (img[200:] == 120).all()                  # and nothing else


def test_eye_missing_from_calibration_gives_no_dot():
    cal = FakeCal()
    cal.eyes = {"eye2": {}}
    _, gaze = render_world(SCENE, _row(), cal, 0.5)
    assert gaze is None


def test_light_test_shows_the_eye_only_and_reading_shows_both():
    from eyetrack.capture.worldview import PANEL_H, compose
    world = np.zeros((720, 1280, 3), np.uint8)
    eye = np.zeros((400, 640, 3), np.uint8)
    light = compose("lights_off", world, eye)
    assert light.shape[:2] == (PANEL_H, 864)                  # eye alone, scaled to the panel height
    both = compose("reading", world, eye)
    assert both.shape[:2] == (PANEL_H, 960 + 864)             # world then eye
    assert compose("reading", None, eye).shape[1] == 864      # no scene frame yet: the eye alone
    assert compose("reading", None, None) is None


def test_calibration_check_needs_targets_and_low_held_out_error(tmp_path):
    import json
    from eyetrack.cli import calibration_check
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"version": 2, "method": "jeo", "eyes": {"eye": {"jeo": {}, "poly": {}}}}))
    def result(found, jeo, poly):
        return {"eyes": {"eye": {"calibration_targets": found}}, "calibration_file": str(path),
                "mean_errors": [{"role": "eye", "method": "jeo", "kind": "accuracy", "error_deg": jeo},
                                {"role": "eye", "method": "poly", "kind": "accuracy", "error_deg": poly}]}
    ok, _ = calibration_check(result(9, 3.3, 2.1), 9)
    assert ok and json.loads(path.read_text())["method"] == "poly"     # switched to the better mapping
    assert not calibration_check(result(6, 1.0, 1.0), 9)[0]            # too few targets
    assert not calibration_check(result(9, 13.7, 11.0), 9)[0]          # too far off
    assert not calibration_check({}, 9)[0]                             # nothing found at all


def test_fixed_exposure_only_for_calibration():
    from eyetrack.cli import CALIBRATION_EXPOSURE_MS, calibration_exposure, normal_exposure
    cfg = {"scene_camera": {"uvc": {"auto_exposure": True, "calibration_exposure_ms": 8}}}
    cal = calibration_exposure(cfg)
    assert cal["scene_camera"]["uvc"]["exposure_ms"] == 8
    assert cal["scene_camera"]["uvc"]["auto_exposure"] is False
    assert "exposure_ms" not in cfg["scene_camera"]["uvc"]          # the caller's cfg is untouched
    default = calibration_exposure({"scene_camera": {"uvc": {"auto_exposure": True}}})
    assert default["scene_camera"]["uvc"]["exposure_ms"] == CALIBRATION_EXPOSURE_MS
    plain = {"scene_camera": {}}
    assert calibration_exposure(plain) is plain                      # no UVC block: nothing to set
    back = normal_exposure(cal)                                      # everything after calibration
    assert "exposure_ms" not in back["scene_camera"]["uvc"]
    assert back["scene_camera"]["uvc"]["auto_exposure"] is True


# ---- live segmentation (fake model, no torch) ----

import time

from eyetrack.capture.segment import Segmenter, build_result, draw_masks, pick_object

NAMES = {0: "table", 1: "cup"}


def _result():
    big = np.zeros((72, 128), np.uint8); big[10:60, 10:100] = 1       # table, a big box
    small = np.zeros((72, 128), np.uint8); small[30:40, 50:60] = 1    # cup on the table
    boxes = [[100, 100, 1000, 600], [500, 300, 600, 400]]
    return build_result(np.stack([big, small]), [0, 1], boxes, NAMES, (1280, 720))


def test_smallest_mask_containing_the_gaze_wins():
    res = _result()
    assert pick_object(res, (550, 350)) == 1       # cup is inside the table
    assert pick_object(res, (300, 200)) == 0       # table only


def test_near_rule_and_miss():
    res = _result()
    assert pick_object(res, (1010, 350)) == 0      # 10 px right of the table edge
    assert pick_object(res, (1200, 700)) is None   # far from everything
    assert pick_object(None, (5, 5)) is None and pick_object(res, None) is None


def test_draw_masks_tints_inside_only_and_checks_size():
    res = _result()
    img = np.full((720, 1280, 3), 100, np.uint8)
    out = draw_masks(img, res, pick=1)
    assert (out[200, 300] != 100).any()            # inside the table
    assert (out[700, 1250] == 100).all()           # outside every mask
    assert (img == 100).all()                      # input untouched
    assert draw_masks(img[:360], res) is not None and (draw_masks(img[:360], res) == 100).all()


def test_segmenter_keeps_newest_and_annotates():
    seen = []

    def fake(img):
        seen.append(int(img[0, 0, 0]))
        time.sleep(0.05)
        return np.stack([np.ones((72, 128))]), [1], [[0, 0, 100, 100]], NAMES

    seg = Segmenter(predict=fake)
    for v in range(10):                            # a burst: only the newest should survive the wait
        seg.submit(np.full((720, 1280, 3), v, np.uint8))
    for _ in range(100):
        if seg.result() is not None and seen[-1] == 9:
            break
        time.sleep(0.02)
    seg.close()
    assert seen[-1] == 9 and len(seen) < 10
    out = seg.annotate(np.full((720, 1280, 3), 100, np.uint8), (640, 300))
    assert seg._caption == "cup"
    assert (out[-5:, -50:] == 0).all()   # caption bar is black along the bottom edge


def test_demo_runs_the_fixed_steps(monkeypatch):
    # `eyetrack demo` always means: calibrate first, light + reading only, then free roam; nothing processed live
    import eyetrack.cli as cli
    seen = {}
    monkeypatch.setattr(cli, "cmd_validate", lambda args, cfg: seen.update(vars(args)))
    cli.main(["demo"])
    assert seen["calibrate_first"] and seen["roam"] and seen["skip_align"] and seen["no_process"]
    assert seen["only"] == ["light", "reading"] and not seen["segment"] and not seen["record"]
    assert seen["light_flashes"] == 2
    from eyetrack.protocol import build_steps
    steps = build_steps((1440, 900), parts=["light"], light_flashes=2, done_text="Done")
    assert [st.label for st in steps].count("lights_on") == 2
    assert sum(st.duration for st in steps if st.label not in ("intro", "done")) == 5 + 8 + 2 * (3 + 7)
    cfg = {"scene_camera": {"uvc": {"exposure_ms": 6, "auto_exposure": False}}}
    assert "exposure_ms" not in cli.normal_exposure(cfg)["scene_camera"]["uvc"]   # roam runs on auto
