"""Print check for the spike parts: orientation, supports, thin walls, bed fit. Bambu A1, 0.4 mm nozzle.

For each part it tries laying it on the bed each way (the world axes and the camera board's axes) and
estimates the support each orientation needs: every downward face steeper than OVERHANG from vertical,
not on the bed, times its height. It notes which way the toothed faces point (they must face up or sideways,
never down) and measures wall thickness by casting rays inward from points on the surface.

    python hardware/spikes/print_check.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).parent
WORN = HERE / "out" / "worn"
BED = 256.0
OVERHANG = 45.0               # deg from vertical a face can lean before it needs support
NOZZLE = 0.4
SAMPLES = 20000

# which way each part's toothed face points, in worn coords (from eye_arm_led_spike.disc_at)
TEETH = {"arm_R": np.array([-1.0, 0, 0]), "sled_R": np.array([1.0, 0, 0])}


def rot_down(d):
    """4x4 rotation taking direction d to -z (d becomes the face on the bed)."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    return trimesh.geometry.align_vectors(d, [0, 0, -1.0])


def support(m):
    """Rough support volume (mm3) and overhang area (mm2) for a mesh already sitting on z = 0."""
    nz = m.face_normals[:, 2]
    tri_z = m.triangles[:, :, 2]
    over = (nz < -math.cos(math.radians(90 - OVERHANG))) & (tri_z.min(axis=1) > 0.3)
    area = m.area_faces[over]
    proj = area * -nz[over]
    return float((proj * tri_z[over].mean(axis=1)).sum()), float(area.sum())


def walls(m):
    pts, fi = trimesh.sample.sample_surface(m, SAMPLES, seed=2)
    n = m.face_normals[fi]
    origins = pts - n * 1e-3
    locs, ray_i, _ = m.ray.intersects_location(origins, -n, multiple_hits=False)
    d = np.full(len(pts), np.inf)
    d[ray_i] = np.linalg.norm(locs - origins[ray_i], axis=1)
    return d, pts


def orientations(name, cam_T=None):
    cands = {f"{'+-'[s < 0]}{a} down": np.eye(3)[i] * s for i, a in enumerate("xyz") for s in (1, -1)}
    if cam_T is not None:
        for i, a in enumerate(("board x", "board y", "lens axis")):
            for s in (1, -1):
                cands[f"{'+-'[s < 0]}{a} down"] = cam_T[:3, i] * s
    return cands


def check(name, m, fixed=None, cam_T=None):
    rows = []
    for label, d in ({fixed[0]: fixed[1]} if fixed else orientations(name, cam_T)).items():
        R = rot_down(d)                       # 4x4
        mm = m.copy()
        mm.apply_transform(R)
        mm.apply_translation(-mm.bounds[0])
        sv, sa = support(mm)
        teeth = ""
        if name in TEETH:
            up = (R[:3, :3] @ TEETH[name])[2]
            teeth = "up" if up > 0.7 else ("DOWN" if up < -0.7 else "sideways")
        bed_area = float(mm.area_faces[(mm.triangles[:, :, 2].max(axis=1) < 0.05)].sum())
        rows.append(dict(orient=label, support=sv, overhang=sa, teeth=teeth, bed=bed_area,
                         size=mm.extents.round(1).tolist(), fits=bool((mm.extents[:2] <= BED).all())))
    ok = [r for r in rows if r["teeth"] != "DOWN"]
    best = min(ok, key=lambda r: (r["support"], -r["bed"]))
    return rows, best


def main():
    j = json.loads((WORN / "joints.json").read_text())
    camT = np.array(j["camera_T"]["R"])
    sceneT = np.array(j["camera_T"]["S"])
    parts = {
        "front_spike": (trimesh.load(WORN / "front_spike.stl"), ("-z down (front face on the bed)", np.array([0, 0, -1.0])), None),
        "arm_R": (trimesh.load(WORN / "arm_R.stl"), None, None),
        "sled_R": (trimesh.load(WORN / "sled_R.stl"), None, camT),
        "scene_sled": (trimesh.load(WORN / "scene_sled.stl"), None, sceneT),
        "rosette_test_A": (trimesh.load(HERE / "out" / "rosette_test_A.stl"), ("-z down (as exported)", np.array([0, 0, -1.0])), None),
    }
    for f in sorted((HERE / "out").glob("led_clip_R*.stl")):      # the spike picks each clip's pose; check it as exported
        parts[f.stem] = (trimesh.load(f), ("as exported", np.array([0, 0, -1.0])), None)
    for name, (m, fixed, T) in parts.items():
        rows, best = check(name, m, fixed, T)
        d, _ = walls(m)
        thin = d[np.isfinite(d)]
        print(f"\n{name}: {m.extents.round(1).tolist()} mm, {m.volume / 1000:.1f} cm3, watertight {m.is_watertight}")
        print(f"  walls: 1st percentile {np.percentile(thin, 1):.2f} mm, {100 * (thin < 2 * NOZZLE).mean():.1f}% of the surface "
              f"is under {2 * NOZZLE:.1f} mm (two lines), {100 * (thin < NOZZLE).mean():.2f}% under one line")
        for r in sorted(rows, key=lambda r: r["support"])[:4]:
            mark = " <- best" if r is best else ""
            print(f"  {r['orient']:<22} support ~{r['support'] / 1000:5.2f} cm3, overhang {r['overhang']:6.0f} mm2, "
                  f"on bed {r['bed']:5.0f} mm2, teeth {r['teeth'] or '-':<8} {r['size']}{mark}")


if __name__ == "__main__":
    main()
