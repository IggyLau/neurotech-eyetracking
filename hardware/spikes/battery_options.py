"""Battery placement options B2 and B3, modelled roughly to compare them. Display meshes only, not print-ready.

    B2  elastic strap between the two temple tips, battery box in the middle behind the head. Each eye's LED
        wires run down its own temple and along the strap.
    B3  battery box hanging on the outside of the right temple tip, behind the ear, held by a sleeve the tip
        slides through. Driver pod (switch + two LM334s) on the temple just ahead of the ear. The left eye's
        wires cross the back of the top bar to the right side.

    tape  B3 without the box: the battery taped flat to the outside of the right temple just ahead of the ear
          bend, the pod in front of it. The quick version for the spike.

All use one 9 V battery (48.5 x 26.5 x 17.5 mm) and the two-string LED circuit in README.md.

Reads out/worn/ from eye_arm_led_spike.py and the temples from hardware/frame/out/assembly.stl.
Writes out/worn/b2/, b3/ and tape/ (*.stl), and prints each option's wire lengths.

    python hardware/spikes/battery_options.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).parent
WORN = HERE / "out" / "worn"
ASSEMBLY = HERE.parent / "frame" / "out" / "assembly.stl"

BATT = (48.5, 26.5, 17.5)     # standard 9 V: long, wide, thick
SNAP_PITCH = 12.7
WALL = 1.6
FIT = 0.3                     # battery clearance per side
SLEEVE_GAP = 0.3
WIRE_R = 0.8                  # a two-wire bundle
STRAP_W, STRAP_T = 12.0, 1.5
STRAP_DEPTH = 68.0            # temple tips to the back of the head
POD = (9.0, 12.0, 22.0)       # driver pod: out from the temple, tall, long

MIRROR = np.diag([-1.0, 1, 1, 1])


# ---------------------------------------------------------------- helpers
def frame_box(extents, center, R):
    m = trimesh.creation.box(extents=extents)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = center
    m.apply_transform(T)
    return m


def tube(points, r=WIRE_R):
    pts = np.asarray(points, float)
    parts = [trimesh.creation.cylinder(radius=r, segment=[a, b], sections=12) for a, b in zip(pts[:-1], pts[1:])
             if np.linalg.norm(b - a) > 1e-6]
    parts += [trimesh.creation.icosphere(1, r).apply_translation(p) for p in pts]
    return trimesh.util.concatenate(parts)


def length(points):
    p = np.asarray(points, float)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def mirrored(m):
    out = m.copy()
    out.apply_transform(MIRROR)
    return out


def section(t, z):
    s = t.section(plane_origin=(0, 0, z), plane_normal=(0, 0, 1))
    return None if s is None else s.bounds


# ---------------------------------------------------------------- temple
def temple_right():
    a = trimesh.load(ASSEMBLY)
    return [p for p in a.split(only_watertight=False) if p.bounds[0][0] > 40 and abs(p.volume) > 1000][0]


def temple_path(t, z_end, side_y=0.0):
    """Points along the temple's outer face, hinge to z_end, where the cable clips are."""
    pts = []
    for z in np.arange(14.0, z_end + 0.1, 6.0):
        b = section(t, z)
        if b is None:
            continue
        pts.append((b[1][0] + WIRE_R + 0.1, (b[0][1] + b[1][1]) / 2 + side_y, z))
    return pts


def tip_frame(t):
    """Centre, down-the-tip direction d, outward normal n and third axis w of the temple tip behind the ear."""
    c = [np.mean(section(t, z), axis=0) for z in (112.0, 120.0, 128.0, 136.0)]
    d = (c[-1] - c[0]) / np.linalg.norm(c[-1] - c[0])
    n = np.array([1.0, 0, 0]) - d[0] * d
    n /= np.linalg.norm(n)
    w = np.cross(n, d)
    return np.mean(c[1:3], axis=0), d, n, w


def sleeve(t, c, d, n, w, half=7.0, wall=WALL):
    """Rectangular sleeve around a short straight bit of the temple tip."""
    piece = trimesh.intersections.slice_mesh_plane(t, d, c - d * half, cap=True)
    piece = trimesh.intersections.slice_mesh_plane(piece, -d, c + d * half, cap=True)
    v = piece.vertices
    offs = lambda k: np.vstack([v + s * k * a for a in (n, w) for s in (1, -1)])
    outer = trimesh.convex.convex_hull(offs(SLEEVE_GAP + wall))
    inner = trimesh.convex.convex_hull(np.vstack([offs(SLEEVE_GAP) + d * e for e in (-3, 3)]))
    return trimesh.boolean.difference([outer, inner], engine="manifold"), piece


# ---------------------------------------------------------------- battery box
def battery_box(center, R, open_axis, extra_long=0.0):
    """Open-topped shell, battery inside, and the battery itself. R columns: long, wide, thick; open_axis is
    the local axis index (0..2, sign) that opens."""
    inner = np.array(BATT) + 2 * FIT + np.array([extra_long, 0, 0])
    outer = inner + 2 * WALL
    shell = frame_box(outer, center, R)
    ax, sgn = open_axis
    shift = np.zeros(3)
    shift[ax] = sgn * WALL * 2
    cut = frame_box(inner + np.eye(3)[ax] * WALL * 2, center + R @ shift, R)
    shell = trimesh.boolean.difference([shell, cut], engine="manifold")
    off = np.zeros(3)
    off[0] = -extra_long / 2                                  # battery at one end, board at the other
    bc = center + R @ off
    batt = frame_box(BATT, bc, R)
    snaps = []
    top = np.zeros(3)
    top[0] = -BATT[0] / 2
    for s in (-1, 1):
        p = bc + R @ (top + np.array([0, s * SNAP_PITCH / 2, 0]))
        snaps.append(trimesh.creation.cylinder(radius=4.0, segment=[p, p - R[:, 0] * 3], sections=24))
    return shell, trimesh.util.concatenate([batt] + snaps)


# ---------------------------------------------------------------- LED wire runs on the front
def rim_run(s):
    """LED 1 -> 2 -> 3 along the back of the rim, then to the hinge. s = +1 right eye, -1 left."""
    # along the middle of the rim band, on top of the clips' back lips (LEDs in clips at x 16.5 and 52 on the
    # lower rim and y -1 on the outer side, see LED_XY in eye_arm_led_spike.py)
    p = [(16.5, -14.2, 3.9), (32, -18.5, 3.9), (52, -18.5, 3.9), (55, -17.6, 3.9), (59.5, -14.0, 6.9),
         (62.5, -8.0, 6.9), (65.3, -3.5, 3.9), (65.3, -1.0, 3.9), (66.5, 8.0, 4.5)]
    return [(s * x, y, z) for x, y, z in p]


def hinge_cross(side_y=0.0):
    return [(69.0, 11.0, 2.7), (71.5, 14.8 + side_y * 0.3, 4.0), (75.6, 12.0, 11.0)]


def bar_cross():
    """Left LED 3 up the outer side from y -1, across the back of the top bar (over the scene block), down to the right."""
    return [(-65.3, -1.0, 3.9), (-66.5, 8.0, 4.5), (-66.0, 17.8, 2.7), (-28.0, 18.2, 2.7), (-26.0, 18.2, 7.0), (26.0, 18.2, 7.0),
            (28.0, 18.2, 2.7), (66.0, 17.8, 2.7), (69.0, 12.5, 2.7)]


# ---------------------------------------------------------------- options
def option_b3(t):
    c, d, n, w = tip_frame(t)
    sl, piece = sleeve(t, c, d, n, w)
    tip_half = float(np.ptp(piece.vertices @ n)) / 2
    T = BATT[2] + 2 * FIT + 2 * WALL
    R = np.column_stack([d, w, n])
    if np.linalg.det(R) < 0:
        R[:, 1] *= -1
    center = c + n * (tip_half + SLEEVE_GAP + WALL + T / 2 - 0.2) + d * 6.0
    shell, batt = battery_box(center, R, (0, -1))             # opens at the top end (-d): drop the battery in
    box_top = center - d * (BATT[0] / 2 + FIT + WALL)

    zp = 88.0
    b = section(t, zp)
    pod_c = np.array([b[1][0] + POD[0] / 2, (b[0][1] + b[1][1]) / 2, zp])
    pod = frame_box(POD, pod_c, np.eye(3))
    switch = trimesh.creation.cylinder(radius=2.5, segment=[pod_c + (0, POD[1] / 2, 0), pod_c + (0, POD[1] / 2 + 3, 0)])

    along = temple_path(t, 82.0)
    right = rim_run(1) + hinge_cross() + along + [tuple(pod_c + (-POD[0] / 2 - 0.5, 0, -POD[2] / 2))]
    left = (rim_run(-1)[:-1] + bar_cross() + hinge_cross(1.5) + temple_path(t, 82.0, side_y=1.8)
            + [tuple(pod_c + (-POD[0] / 2 - 0.5, 1.8, -POD[2] / 2))])
    feed = [tuple(pod_c + (0, 0, POD[2] / 2))] + temple_path(t, 106.0)[-3:] + [tuple(box_top + n * 2)]
    meshes = dict(temple_R=t, temple_L=mirrored(t), battery_box=trimesh.util.concatenate([shell, sl]), battery=batt,
                  driver_pod=trimesh.util.concatenate([pod, switch]), wires_right_eye=tube(right),
                  wires_left_eye=tube(left), wires_battery=tube(feed))
    lengths = {"right eye": length(right), "left eye": length(left), "battery to pod": length(feed)}
    hits = trimesh.boolean.intersection([shell, t], engine="manifold", check_volume=False).volume
    return meshes, lengths, dict(box_hits_temple=float(hits), box_center=center)


def option_b2(t):
    tip_end = np.mean(section(t, 140.0), axis=0)
    y_s, z0, a = tip_end[1] + 2.0, tip_end[2], tip_end[0] + 2.0
    th = np.linspace(0, math.pi, 121)

    def ring(r_off, y_off=0.0):
        return np.column_stack([(a + r_off) * np.cos(th), np.full_like(th, y_s + y_off), z0 + (STRAP_DEPTH + r_off) * np.sin(th)])

    # strap as a ribbon: four edges swept along the arc
    edges = [ring(-STRAP_T / 2, -STRAP_W / 2), ring(STRAP_T / 2, -STRAP_W / 2), ring(STRAP_T / 2, STRAP_W / 2), ring(-STRAP_T / 2, STRAP_W / 2)]
    v = np.vstack(edges)
    n = len(th)
    f = []
    for e in range(4):
        e2 = (e + 1) % 4
        for i in range(n - 1):
            a0, a1, b0, b1 = e * n + i, e * n + i + 1, e2 * n + i, e2 * n + i + 1
            f += [(a0, b0, b1), (a0, b1, a1)]
    for i in (0, n - 1):
        q = [e * n + i for e in range(4)]
        f += [(q[0], q[2], q[1]), (q[0], q[3], q[2])] if i == 0 else [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    strap = trimesh.Trimesh(v, f, process=True)
    strap.fix_normals()

    c, d, nn, w = tip_frame(t)
    loop_r, _ = sleeve(t, tip_end - d * 4, d, nn, w, half=4.0, wall=1.2)
    T = BATT[2] + 2 * FIT + 2 * WALL
    back = np.array([0.0, y_s, z0 + STRAP_DEPTH + STRAP_T / 2 + T / 2])
    R = np.column_stack([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])   # long across, wide up, thick front-back
    shell, batt = battery_box(back, R, (1, 1), extra_long=14.0)     # opens upward; board at the +x end
    board = frame_box((12.0, 20.0, 6.0), back + (BATT[0] / 2 + 3.0, 0, 0), np.eye(3))
    box_side = lambda s: back + (s * (BATT[0] + 14.0) / 2 * 0.6, 0, -T / 2)

    def run(s):
        out = ring(STRAP_T / 2 + WIRE_R, 3.0)
        k = th <= math.pi / 2 - 0.12 if s > 0 else th >= math.pi / 2 + 0.12
        arc = [tuple(p) for p in out[k]][:: (1 if s > 0 else -1)]
        front = rim_run(s) + [(s * x, y, z) for x, y, z in hinge_cross()] + [
            (s * x, y, z) for x, y, z in temple_path(t, 134.0)]
        return front + arc[::3] + [tuple(box_side(s))]

    right, left = run(1), run(-1)
    meshes = dict(temple_R=t, temple_L=mirrored(t), strap=trimesh.util.concatenate([strap, loop_r, mirrored(loop_r)]),
                  battery_box=shell, battery=batt, driver_pod=board, wires_right_eye=tube(right), wires_left_eye=tube(left))
    return meshes, {"right eye": length(right), "left eye": length(left)}, {}


def option_tape(t, z_back=101.0, z_pod=34.0):
    """B3 without the box: the battery taped flat to the outside of the right temple, ending just before the
    ear bend, snaps facing forward; the driver pod just ahead of it. Two tape bands hold it."""
    def outer(z):
        b = section(t, z)
        return np.array([b[1][0], (b[0][1] + b[1][1]) / 2, z]), b[1][0] - b[0][0], b[1][1] - b[0][1]
    p0, _, _ = outer(z_back - BATT[0])
    p1, thick, tall = outer(z_back)
    u = (p1 - p0) / np.linalg.norm(p1 - p0)                   # along the temple, toward the back
    n = np.array([1.0, 0, 0]) - u[0] * u
    n /= np.linalg.norm(n)
    w = np.cross(n, u)
    R = np.column_stack([u, w, n])
    mid = (p0 + p1) / 2
    rel = t.vertices - mid                                    # the temple bows outward: clear its highest point under the battery
    under = (np.abs(rel @ u) < BATT[0] / 2) & (np.abs(rel @ w) < BATT[1] / 2)
    face = float((rel[under] @ n).max())
    bc = mid + n * (face + BATT[2] / 2 + 0.2)
    batt = frame_box(BATT, bc, R)
    snaps = []
    for sgn in (-1, 1):
        q = bc - u * BATT[0] / 2 + w * sgn * SNAP_PITCH / 2
        snaps.append(trimesh.creation.cylinder(radius=4.0, segment=[q, q - u * 3], sections=24))
    batt = trimesh.util.concatenate([batt] + snaps)

    span_n = BATT[2] + 0.2 + thick + 1.0 + max(face, 0.0)                     # temple inner face to battery outer face
    tape_c = mid + n * (face + BATT[2] + 0.2 - thick - 1.0) / 2
    bands = []
    for off in (-14.0, 14.0):
        c = tape_c + u * off
        outer_b = frame_box((12.0, BATT[1] + 0.8, span_n + 0.8), c, R)
        inner_b = frame_box((14.0, BATT[1] + 0.2, span_n + 0.2), c, R)
        bands.append(trimesh.boolean.difference([outer_b, inner_b], engine="manifold"))

    pc, _, _ = outer(z_pod)
    pod_c = pc + np.array([POD[0] / 2, 0, 0])
    pod = frame_box(POD, pod_c, np.eye(3))
    switch = trimesh.creation.cylinder(radius=2.5, segment=[pod_c + (0, POD[1] / 2, 0), pod_c + (0, POD[1] / 2 + 3, 0)])

    entry = lambda dy: tuple(pod_c + (-POD[0] / 2 - 0.5, dy, -POD[2] / 2))
    z_in = z_pod - POD[2] / 2 - 2
    right = rim_run(1) + hinge_cross() + temple_path(t, z_in) + [entry(0.0)]
    left = rim_run(-1)[:-1] + bar_cross() + hinge_cross(1.5) + temple_path(t, z_in, side_y=1.8) + [entry(1.8)]
    snap_mid = bc - u * (BATT[0] / 2 + 3) + n * 2
    feed = [tuple(pod_c + (0, 0, POD[2] / 2)), tuple(snap_mid - u * 4), tuple(snap_mid)]
    hits = trimesh.boolean.intersection([frame_box(BATT, bc, R), t], engine="manifold", check_volume=False).volume
    meshes = dict(temple_R=t, temple_L=mirrored(t), battery=batt, tape=trimesh.util.concatenate(bands),
                  driver_pod=trimesh.util.concatenate([pod, switch]), wires_right_eye=tube(right),
                  wires_left_eye=tube(left), wires_battery=tube(feed))
    lengths = {"right eye": length(right), "left eye": length(left), "battery to pod": length(feed)}
    return meshes, lengths, dict(battery_hits_temple=float(hits), battery_from_hinge_mm=float(bc[2] - 7.0),
                                 sticks_out_mm=float(face + BATT[2] + 0.2))


def main():
    t = temple_right()
    for name, fn in (("b2", option_b2), ("b3", option_b3), ("tape", option_tape)):
        meshes, lengths, info = fn(t)
        out = WORN / name
        out.mkdir(parents=True, exist_ok=True)
        for k, m in meshes.items():
            m.export(out / f"{k}.stl")
        total = sum(lengths.values())
        print(f"{name.upper()}: " + ", ".join(f"{k} {v / 10:.0f} cm" for k, v in lengths.items()) + f"; total {total / 10:.0f} cm")
        for k, v in info.items():
            print(f"    {k}: {np.round(v, 1) if hasattr(v, '__len__') else round(v, 2)}")


if __name__ == "__main__":
    main()
