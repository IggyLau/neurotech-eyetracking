"""Spike: where should the eye camera sit? Checked on Iggy's face scan.

Question: with the measured field of view (57 x 37 deg), where should the camera sit so the eye fills the
frame with margin, and how far off head-on does it have to be to stay out of the wearer's view?

Face scan: hardware/spikes/face.stl by default, or pass a path (never committed, it's a person). Eyes are closed in the scan, so the iris is
drawn as a 12 mm circle on the closed lid.

Coordinates: the glasses' own (x wearer's right, y up, z toward the wearer, plate back face z = 2).

Outputs (out/):
    camera_views.png   what the right eye camera sees from each candidate position
    mockup.png         face + frame + camera bodies, side and three-quarter views
    mockup_sweep.png      the built parts from eye_arm_led_spike.py out/worn on the face, camera at 15/30/45 deg

    python hardware/spikes/camera_view_spike.py [path/to/face.stl]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh

HERE = Path(__file__).parent
OUT = HERE / "out"
SCAN = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "face.stl"
FRONT = HERE.parent / "frame" / "out" / "front.stl"
CAM = HERE.parent / "vendor" / "innomaker" / "u20cam_stepframe.stl"   # full board from the STEP; frame: optical axis +z
LENS_TIP = 20.74

HFOV, VFOV = 57.0, 37.0          # measured 2026-11-18 with a ruler
SPACER = 5.0                     # nose spacer that worked; the face sits this much further back (+z)
IRIS_R = 6.0
EYE_CENTRE_BEHIND_CORNEA = 13.0  # centre of rotation, for the angle at which the wearer sees the camera
PATCH = (40.0, 25.0)             # eye opening plus gaze margin that should fit in the frame, mm
NOW_LENS = np.array([35.5, -17.3, -2.0])   # printed arm's lens tip (eye_arm_led_spike.py)


def scan_to_glasses(m):
    """Found by hand 2026-11-18: centre on the nose bridge, level the eyes (yaw -8 deg), turn the scan's
    axes (it's upside down, facing -z), centre between the eye apices, then pitch the head -12 deg so the
    ear tops sit level with the hinges (y ~ +4). Without the spacer this puts the cornea 10.8 mm behind
    the frame's back face; the frame was designed for 12, so the fit is believable."""
    T = np.eye(4); T[:3, 3] = -np.array([27.6, -30, 305])
    M = np.diag([-1, -1, 1, 1]) @ trimesh.transformations.rotation_matrix(np.radians(-8), [0, 1, 0]) @ T
    S = np.eye(4); S[0, 3] = -1.35
    P = trimesh.transformations.rotation_matrix(np.radians(-12), [1, 0, 0], point=[0, 3.6, 12.4])
    m = m.copy(); m.apply_transform(S @ M)
    eyes = {sx: eye_apex(m.vertices, sx) for sx in (1, -1)}   # before the pitch, so the brow isn't picked
    m.apply_transform(P)
    return m, {sx: trimesh.transform_points([e], P)[0] for sx, e in eyes.items()}


def eye_apex(v, sx):
    box = (sx * v[:, 0] > 22) & (sx * v[:, 0] < 48) & (v[:, 1] > -8) & (v[:, 1] < 6) & (v[:, 2] < 40)
    p = v[box]
    return p[np.argmin(p[:, 2])]


def cam_axes(cam, target, up=(0, 1, 0)):
    """Rows: image right, image up, forward (a camera's usual left-handed frame)."""
    f = target - cam; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    return np.array([r, np.cross(r, f), f])


def body_pose(cam, target):
    """4x4 placing the InnoMaker model with its lens tip at cam, looking at target."""
    _, u, f = cam_axes(cam, target)
    a = np.cross(u, f)
    T = np.eye(4); T[:3, :3] = np.c_[a, u, f]
    T[:3, 3] = cam - LENS_TIP * f
    return T


def samples(mesh, n, keep=None):
    p, fi = trimesh.sample.sample_surface(mesh, n)
    nrm = mesh.face_normals[fi]
    if keep is not None:
        k = keep(p); p, nrm = p[k], nrm[k]
    return p, nrm


def splat(layers, project, w, h, light_dir):
    """layers: list of (points, normals, rgb). project(p) -> u, v, depth. Two-pixel splats, z-buffered."""
    img = np.ones((h, w, 3)); zb = np.full((h, w), np.inf)
    for pts, nrm, rgb in layers:
        u, v, z = project(pts)
        shade = 0.35 + 0.65 * np.abs(nrm @ light_dir)
        for du in (0, 1):
            for dv in (0, 1):
                uu, vv = u.astype(int) + du, v.astype(int) + dv
                ok = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h) & (z > 0)
                uu, vv, zz, ss = uu[ok], vv[ok], z[ok], shade[ok]
                o = np.argsort(-zz)
                uu, vv, zz, ss = uu[o], vv[o], zz[o], ss[o]
                closer = zz < zb[vv, uu]
                # later (nearer) writes win within this pass; the check keeps earlier nearer layers
                uu, vv, zz, ss = uu[closer], vv[closer], zz[closer], ss[closer]
                zb[vv, uu] = zz
                img[vv, uu] = ss[:, None] * np.array(rgb)[None]
    return img


def perspective(cam, target, w, h, hfov, vfov=None):
    R = cam_axes(cam, target)
    fx = (w / 2) / np.tan(np.radians(hfov / 2))
    fy = fx if vfov is None else (h / 2) / np.tan(np.radians(vfov / 2))
    def proj(p):
        q = (p - cam) @ R.T
        z = np.maximum(q[:, 2], 1e-6)
        return w / 2 + fx * q[:, 0] / z, h / 2 - fy * q[:, 1] / z, q[:, 2]
    return proj, R


def main():
    face, eyes = scan_to_glasses(trimesh.load(SCAN))
    face.apply_translation([0, 0, SPACER])
    eye, eye_l = eyes[1] + [0, 0, SPACER], eyes[-1] + [0, 0, SPACER]
    print(f"right eye apex {eye.round(1)}; left {eye_l.round(1)}; IPD ~{eye[0] - eye_l[0]:.1f} mm "
          f"(CAD assumes 63); cornea {eye[2] - SPACER - 2:.1f} mm behind the frame without the spacer")

    need = max(PATCH[0] / 2 / np.tan(np.radians(HFOV / 2)), PATCH[1] / 2 / np.tan(np.radians(VFOV / 2)))
    print(f"distance to fit {PATCH[0]:.0f} x {PATCH[1]:.0f} mm in {HFOV:.0f} x {VFOV:.0f} deg: {need:.1f} mm")

    region = lambda p: (np.abs(p[:, 0]) < 95) & (p[:, 1] > -70) & (p[:, 1] < 60) & (p[:, 2] < 140)
    fp, fn = samples(face, 2_500_000, region)
    front = trimesh.load(FRONT)
    gp, gn = samples(front, 400_000)
    body = trimesh.load(CAM)

    def lens_for(below, dist, outward=0.0):
        a, b = np.radians(below), np.radians(outward)
        return eye + dist * np.array([np.sin(b) * np.cos(a), -np.sin(a), -np.cos(a) * np.cos(b)])

    cands = [             ("printed arm + 5 mm spacer (today)", NOW_LENS),
             (f"47 deg below, {need:.0f} mm", lens_for(47, need)),
             (f"40 deg below, {need:.0f} mm", lens_for(40, need)),
             (f"30 deg below, {need:.0f} mm", lens_for(30, need)),
             (f"20 deg below, {need:.0f} mm", lens_for(20, need)),
             (f"head-on, {need:.0f} mm", lens_for(0, need))]

    t = np.linspace(0, 2 * np.pi, 80)
    iris = eye + np.c_[IRIS_R * np.cos(t), IRIS_R * np.sin(t), np.zeros_like(t)]
    rot_centre = eye + [0, 0, EYE_CENTRE_BEHIND_CORNEA]
    light = np.array([0.3, 0.4, -0.85]); light /= np.linalg.norm(light)

    fig, axs = plt.subplots(2, 3, figsize=(15, 7.6))
    report = []
    for ax, (name, lens) in zip(axs.flat, cands):
        proj, R = perspective(lens, eye, 320, 208, HFOV, VFOV)
        img = splat([(fp, fn, (0.85, 0.82, 0.78)), (gp, gn, (0.35, 0.55, 0.9))], proj, 320, 208, R[2])
        ax.imshow(img)
        u, v, _ = proj(iris); ax.plot(u, v, color="orange", lw=1.3)
        dist = np.linalg.norm(eye - lens)
        off = np.degrees(np.arccos(np.dot((eye - lens) / dist, [0, 0, 1])))
        # where the wearer sees the camera: angle below straight ahead of the body's highest point
        bv = trimesh.transform_points(body.vertices, body_pose(lens, eye)) - rot_centre
        ahead = bv[:, 2] < 0
        elev = np.degrees(np.arctan2(bv[ahead, 1], -bv[ahead, 2]))
        top = elev.max() if ahead.any() else np.nan
        ax.set_title(f"{name}\n{dist:.0f} mm, {off:.0f} deg off axis; camera top {-top:.0f} deg below your gaze",
                     fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        report.append((name, lens, dist, off, -top))
    fig.suptitle(f"What the right eye camera sees ({HFOV:.0f} x {VFOV:.0f} deg). Face scan with 5 mm spacer; "
                 "blue = frame, orange = 12 mm iris on the closed lid")
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "camera_views.png", dpi=85)
    plt.close(fig)

    # mockup: face + frame + the right camera for three options, side and three-quarter views
    show = [report[0], report[2], report[3]]
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    for col, (name, lens, *_rest) in enumerate(show):
        cp, cn = samples(body.copy().apply_transform(body_pose(lens, eye)), 120_000)
        layers = [(fp, fn, (0.85, 0.82, 0.78)), (gp, gn, (0.35, 0.55, 0.9)), (cp, cn, (0.95, 0.5, 0.1))]
        for row, viewpoint in enumerate([np.array([260.0, 10.0, 5.0]), np.array([150.0, 60.0, -210.0])]):
            target = np.array([30.0, -5.0, 10.0])
            proj, R = perspective(target + viewpoint, target, 520, 400, 30)
            img = splat(layers, proj, 520, 400, R[2])
            ax = axs[row, col]; ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(name, fontsize=11)
    fig.suptitle("Mock-up on the face scan (with 5 mm spacer). Top: from your right side. "
                 "Bottom: three-quarter front. Orange = U20CAM board and lens")
    fig.tight_layout()
    fig.savefig(OUT / "mockup.png", dpi=80)

    # the built design (eye_arm_led_spike.py out/worn), on the face without the spacer
    worn = OUT / "worn"
    if (worn / "arm_R.stl").exists():
        import json
        face0 = face.copy(); face0.apply_translation([0, 0, -SPACER])
        f0p, f0n = samples(face0, 2_500_000, region)
        J = json.loads((worn / "joints.json").read_text())
        pupil = np.array(J["camera"]["pupil"]); below = J["camera"]["below_deg"]; sweep = J["camera"]["sweep_deg"]
        frame_c, arm_c, sled_c, cam_c, led_c = (0.35, 0.55, 0.9), (0.95, 0.5, 0.1), (0.48, 0.36, 0.84), (0.2, 0.65, 0.35), (0.85, 0.2, 0.2)
        names = {"front_spike": frame_c, "scene_sled": frame_c, "arm_R": arm_c, "arm_L": arm_c, "sled_R": sled_c, "sled_L": sled_c,
                 "camera_R": cam_c, "camera_L": cam_c, "camera_S": cam_c, "led_clips_R": led_c, "led_clips_L": led_c,
                 "slot_screws_R": (0.3, 0.3, 0.3), "slot_screws_L": (0.3, 0.3, 0.3)}
        for a_ in sweep:
            names[f"camera_R_{int(a_)}"] = (0.55, 0.85, 0.6); names[f"sled_R_{int(a_)}"] = (0.75, 0.68, 0.95)
        L = {"face": (f0p, f0n, (0.85, 0.82, 0.78))}
        for nm, c in names.items():
            pm = trimesh.load(worn / f"{nm}.stl")
            pp, pn = samples(pm, 250_000 if nm.startswith(("camera", "front")) else 120_000)
            L[nm] = (pp, pn, c)
        T = np.array(J["camera_T"]["R"])
        eye0 = eye - [0, 0, SPACER]
        fig, axs = plt.subplots(2, 3, figsize=(19, 10.5))
        target = np.array([0.0, -8.0, 5.0])
        for ax, (vp, ttl, tg) in zip(axs[0], [(np.array([0.0, 20.0, -260.0]), "front, set to 30 deg", target),
                                              (np.array([260.0, 10.0, 5.0]), "from your right side: 15 / 30 / 45 deg (faded = ends of the slot)", target + [20, -5, 0]),
                                              (np.array([170.0, 70.0, -200.0]), "three-quarter", target)]):
            keep = [k for k in L if ttl.startswith("from") or not k.endswith(("_15", "_45"))]
            proj, R = perspective(tg + vp, tg, 560, 420, 42)
            ax.imshow(splat([L[k] for k in keep], proj, 560, 420, R[2])); ax.set_title(ttl); ax.set_xticks([]); ax.set_yticks([])
        t_ = np.linspace(0, 2 * np.pi, 60)
        iris0 = eye0 + np.c_[IRIS_R * np.cos(t_), IRIS_R * np.sin(t_), np.zeros_like(t_)]
        seen = [L[k] for k in ("face", "front_spike", "arm_R", "led_clips_R")]
        for ax, phi in zip(axs[1], (sweep[0], below, sweep[1])):
            th = np.radians(below - phi); c, s_ = np.cos(th), np.sin(th)
            Rx = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
            lens = pupil + Rx @ (T[:3, 3] + T[:3, 2] * LENS_TIP - pupil)
            proj, R = perspective(lens, eye0, 320, 208, HFOV, VFOV)
            ax.imshow(splat(seen, proj, 320, 208, R[2]))
            u, v, _ = proj(iris0); ax.plot(u, v, color="orange", lw=1.3)
            ax.set_title(f"right camera's view at {phi:.0f} deg ({np.linalg.norm(eye0 - lens):.0f} mm, orange = iris)")
            ax.set_xticks([]); ax.set_yticks([])
            print(f"built design at {phi:.0f} deg: lens {lens.round(1)}, {np.linalg.norm(eye0 - lens):.1f} mm from the cornea")
        fig.suptitle("Arc-slot arm on the face scan (no spacer). Blue = frame, orange = arm, purple = sled, green = camera, "
                     "red = LED clips. Eyes are closed in the scan")
        fig.tight_layout()
        fig.savefig(OUT / "mockup_sweep.png", dpi=80)

    for name, lens, dist, off, top in report:
        print(f"{name:36s} lens {lens.round(1)}  {dist:5.1f} mm  {off:4.0f} deg off axis  top {top:4.0f} deg below gaze")


if __name__ == "__main__":
    main()
