"""Does the eye camera see the whole pupil range? Geometry check for the 15-45 deg sweep at 37 mm.

Model (textbook eye, not measured on Iggy):
    cornea apex at the origin, eye looking along -z (toward the scene)
    centre of rotation 13.5 mm behind the cornea apex
    pupil centre 3.6 mm behind the apex, so it swings on a 9.9 mm radius as the eye turns
    pupil up to 8 mm across in the dark (radius 4 mm), iris 12 mm across
    gaze range checked: +-30 deg left/right, +-25 deg up/down (most eye movements without turning the head
    stay inside +-15 deg)

Camera: pinhole, 57 x 37 deg (measured with a ruler), lens tip CAM_DIST from the cornea apex, CAM_BELOW deg
below the straight-ahead axis, aimed at the cornea apex. The image's long side is horizontal.

For each camera angle it projects the pupil's edge (8 mm circle) for every gaze on a grid and checks it lands
inside the frame. The pupil is drawn as a circle facing along the gaze, so it foreshortens as it should.

    python hardware/spikes/coverage_diagram.py      -> out/coverage.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon as MPoly, Rectangle
import numpy as np

OUT = Path(__file__).parent / "out"
HFOV, VFOV = 57.0, 37.0
CAM_DIST = 37.4
ANGLES = (15, 30, 45)
ROT_C = 13.5          # centre of rotation behind the apex
PUPIL_BEHIND = 3.6
PUPIL_R = 4.0         # 8 mm pupil (dark)
IRIS_R = 6.0
GAZE_H, GAZE_V = 30, 25
W, H = 1280, 800


def cam(below):
    a = np.radians(below)
    pos = CAM_DIST * np.array([0, -np.sin(a), -np.cos(a)])
    f = -pos / np.linalg.norm(pos)               # looks at the apex
    r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return pos, np.array([r, u, f])


def project(p, pos, R):
    q = (np.atleast_2d(p) - pos) @ R.T
    fx = (W / 2) / np.tan(np.radians(HFOV / 2)); fy = (H / 2) / np.tan(np.radians(VFOV / 2))
    return np.c_[W / 2 + fx * q[:, 0] / q[:, 2], H / 2 - fy * q[:, 1] / q[:, 2]]


def gaze_dir(h, v):
    """Unit vector the eye looks along, for h deg to the wearer's right and v deg up."""
    h, v = np.radians(h), np.radians(v)
    return np.array([np.sin(h) * np.cos(v), np.sin(v), -np.cos(h) * np.cos(v)])


def ring(centre, normal, r, n=40):
    a = np.cross(normal, [0, 1, 0] if abs(normal[1]) < 0.9 else [1, 0, 0]); a /= np.linalg.norm(a)
    b = np.cross(normal, a)
    t = np.linspace(0, 2 * np.pi, n)
    return centre + r * (np.outer(np.cos(t), a) + np.outer(np.sin(t), b))


def pupil_ring(h, v, r=PUPIL_R):
    c0 = np.array([0, 0, ROT_C])
    g = gaze_dir(h, v)
    return ring(c0 + g * (ROT_C - PUPIL_BEHIND), g, r)


def main():
    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1])

    # ---- side view (y up, z toward the wearer): eye, the three camera positions and their 37 deg wedges
    ax = fig.add_subplot(gs[0, :2])
    ax.add_patch(Circle((ROT_C, 0), 12, fill=False, lw=1.5, color="0.4"))         # eyeball (z, y)
    ax.add_patch(Circle((ROT_C, 0), 1, color="0.4"))
    ax.annotate("centre of rotation", (ROT_C, 0), (ROT_C + 3, -9), fontsize=9, arrowprops=dict(arrowstyle="-", color="0.5"))
    for v in (-GAZE_V, 0, GAZE_V):
        g = gaze_dir(0, v); c = np.array([0, 0, ROT_C]) + g * (ROT_C - PUPIL_BEHIND)
        n = np.array([g[2], g[1]]); perp = np.array([-n[1], n[0]])
        p0, p1 = np.array([c[2], c[1]]) + PUPIL_R * perp, np.array([c[2], c[1]]) - PUPIL_R * perp
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="k", lw=3 if v == 0 else 1.5, alpha=1 if v == 0 else 0.5)
    ax.text(1, 6.5, f"pupil (8 mm) at\n{GAZE_V} deg up / straight / {GAZE_V} deg down", fontsize=9)
    colours = {15: "#1f77b4", 30: "#2ca02c", 45: "#d62728"}
    for a in ANGLES:
        pos, R = cam(a)
        f = R[2]
        for s in (-1, 1):
            d = np.cos(np.radians(VFOV / 2)) * f + s * np.sin(np.radians(VFOV / 2)) * R[1]
            end = pos + d * 70
            ax.plot([pos[2], end[2]], [pos[1], end[1]], color=colours[a], lw=1)
        wedge = [pos] + [pos + 70 * (np.cos(np.radians(t)) * f + np.sin(np.radians(t)) * R[1]) for t in np.linspace(-VFOV / 2, VFOV / 2, 20)]
        ax.add_patch(MPoly([(p[2], p[1]) for p in wedge], closed=True, color=colours[a], alpha=0.08))
        ax.plot(pos[2], pos[1], "s", color=colours[a], ms=8)
        ax.annotate(f"{a} deg", (pos[2], pos[1]), (pos[2] - 9, pos[1] - 4), color=colours[a], fontsize=10, weight="bold")
    ax.plot([0, -45], [0, 0], ls=":", color="0.5"); ax.text(-44, 0.8, "straight ahead", fontsize=9, color="0.4")
    ax.set_aspect("equal"); ax.set_xlim(-48, 28); ax.set_ylim(-36, 18)
    ax.set_xlabel("z, mm (toward the wearer)  - cornea apex at 0"); ax.set_ylabel("y, mm (up)")
    ax.set_title(f"Side view: lens {CAM_DIST:.0f} mm from the cornea, {VFOV:.0f} deg vertical view (shaded)")
    ax.grid(alpha=0.3)

    # ---- the numbers: margin left in the frame for each angle
    ax = fig.add_subplot(gs[0, 2]); ax.axis("off")
    hs, vs = np.arange(-GAZE_H, GAZE_H + 1, 5), np.arange(-GAZE_V, GAZE_V + 1, 5)
    lines = [f"Field covered at the cornea, {CAM_DIST:.0f} mm away:",
             f"  {2 * CAM_DIST * np.tan(np.radians(HFOV / 2)):.0f} x {2 * CAM_DIST * np.tan(np.radians(VFOV / 2)):.0f} mm",
             f"  (eye opening ~30 x 12 mm; iris 12 mm)", "",
             f"Pupil edge (8 mm) over gaze +-{GAZE_H} deg L/R, +-{GAZE_V} deg up/down:", ""]
    results = {}
    for a in ANGLES:
        pos, R = cam(a)
        pts = np.vstack([project(pupil_ring(h, v), pos, R) for h in hs for v in vs])
        mx = min(pts[:, 0].min(), W - pts[:, 0].max()); my = min(pts[:, 1].min(), H - pts[:, 1].max())
        results[a] = pts
        ok = mx > 0 and my > 0
        mm_x = mx / W * 2 * CAM_DIST * np.tan(np.radians(HFOV / 2)); mm_y = my / H * 2 * CAM_DIST * np.tan(np.radians(VFOV / 2))
        lines.append(f"  {a} deg: {'all inside' if ok else 'CUT OFF'}; spare room at the eye:")
        lines.append(f"          {mm_x:.1f} mm left/right, {mm_y:.1f} mm top/bottom")
    lines += ["  The spare room is how far the eye can sit from where", "  the model puts it before the extreme gazes get cut.",
              "", "Pupil size in the image, looking straight ahead:"]
    for a in ANGLES:
        pos, R = cam(a)
        p = project(pupil_ring(0, 0), pos, R)
        lines.append(f"  {a} deg: {np.ptp(p[:, 0]):.0f} x {np.ptp(p[:, 1]):.0f} px (round = equal; 8 mm pupil)")
    ax.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=9.5)

    # ---- what each camera sees: frame, every pupil position, iris straight ahead
    for i, a in enumerate(ANGLES):
        ax = fig.add_subplot(gs[1, i])
        pos, R = cam(a)
        ax.add_patch(Rectangle((0, 0), W, H, fill=False, lw=2, color="k"))
        for h in hs:
            for v in vs:
                p = project(pupil_ring(h, v), pos, R)
                edge = abs(h) == GAZE_H or abs(v) == GAZE_V
                ax.plot(p[:, 0], p[:, 1], color=colours[a], lw=0.8 if edge else 0.3, alpha=0.9 if edge else 0.35)
        p = project(pupil_ring(0, 0, IRIS_R), pos, R); ax.plot(p[:, 0], p[:, 1], color="orange", lw=1.5)
        p = project(pupil_ring(0, 0), pos, R); ax.fill(p[:, 0], p[:, 1], color="k")
        ax.set_xlim(-60, W + 60); ax.set_ylim(H + 60, -60); ax.set_aspect("equal")
        ax.set_title(f"{a} deg below: camera image (1280 x 800)", color=colours[a])
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Pupil coverage, 57 x 37 deg camera at 37 mm. Black = pupil looking straight ahead, orange = iris, "
                 f"thin circles = pupil at every 5 deg of gaze out to +-{GAZE_H} / +-{GAZE_V} deg", fontsize=11)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "coverage.png", dpi=85)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
