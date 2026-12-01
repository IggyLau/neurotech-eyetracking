"""Spike: eye camera in front of the rim on a slide-in arm, and rim LEDs. Throwaway until the test says otherwise.

Questions this print answers (one fitting, one recording):
    1. Does a slide-in printed arm with a toothed (Hirth) tilt joint hold the U20CAM still, where the bent
       wire let the right camera drift up (2026-11-07)?
    2. With the lens resting on the lower rim and looking in through the lens opening, is the eye in the
       middle of the image?
    3. Do three diffused LEDs clipped onto the rim light the eye evenly, without the cheek hot spots and the
       glint on the pupil?

Layout (2026-11-17, after the first version put the camera under the glasses, too close to the face):
    camera  in front of the frame. The lens tip is level with the top of the lower rim, as close in front of
            the frame as the real InnoMaker model allows, aimed at the pupil.
    socket  a block under the lower outer corner of each lens opening, part of the front. It has a
            keyhole dovetail open to the front: a wide pocket at the top, a dovetail below it, a stop at
            the bottom.
    arm     a separate part. Its tongue goes into the pocket from the front, then slides down the dovetail
            onto the stop, so the camera's weight holds it in. An M3 x 10 screw through the arm, self-tapping
            into the socket, locks it.
            The arm carries one toothed disc of the tilt joint.
    sled    holds the camera board on four screws and carries the other toothed disc. One M3 x 10
            screw goes in from the ear side, through the arm's disc, and self-taps into the sled's disc.
            18 teeth, so 20 deg per click.
    rim     one even band round each lens opening, RIM_W wide and plate-deep, square edges, so a clip fits
            anywhere along it.
    LEDs    three clips per eye that hook over the rim's inner edge (lower nasal, lower temporal, outer side),
            each with a press-fit housing aimed at the pupil. Housings are 5.6 mm across; glue a 5.6 mm diffuser disc on the end.

Coordinates (front STL's own): x across, wearer's right +x, y up, z toward the wearer, plate z = -1..2.
The InnoMaker STEP has the board centred on the origin, optical axis +z, board front face at z = 0,
lens tip at z = 20.74, connector on the back at y -14.4..-11.1.

Outputs (out/):
    front_spike.stl              front with sockets and the even rim band (prints flat, front face down)
    led_clip.stl                 LED clip, print pose: one design for every spot, print six
    arm_R.stl, arm_L.stl         slide-in arms, print pose
    sled_R.stl, sled_L.stl       camera sleds, print pose (plate down)
    rosette_test_A/B.stl         two small toothed discs to check the teeth before the big prints
    worn/                        every part in the worn pose, the camera transforms and joints (joints.json)
    preview.png                  fit check

    python hardware/spikes/eye_arm_led_spike.py [path/to/front.stl]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import LineString, Point, Polygon, box as sbox
from shapely.affinity import scale as sscale
from shapely.ops import unary_union

HERE = Path(__file__).parent
OUT = HERE / "out"
FRONT = HERE.parent / "frame" / "out" / "front.stl"
STEP = HERE.parent / "vendor" / "innomaker" / "U20CAM-9281.stp"   # github.com/INNO-MAKER/U20CAM-9281M mechanical/
CAM_COLLIDE = HERE.parent / "vendor" / "innomaker" / "u20cam_collide.stl"   # cache, built from STEP

# ---------------------------------------------------------------- the wearer (measure yours)
# From Iggy's face scan with this frame sat on it (camera_view_spike.py, 2026-11-18): eye apices 69.6 mm apart,
# 3.6 mm above the frame's origin, 10.8 mm behind the back face. The scan has the eyes closed, so the apex is
# the lid over the cornea.
IPD = 70.0
EYE_RELIEF = 10.8     # cornea behind the plate's back face (z = 2)
PUPIL_Y = 3.6

# ---------------------------------------------------------------- camera position (fixed, no tilt joint)
# Measured field of view 57 x 37 deg (ruler, 2026-11-18). 37.4 mm fits a 40 x 25 mm patch (eye opening plus
# room to look around). 30 deg below straight ahead keeps the board's top edge ~12 deg below the wearer's
# gaze; straighter is better for the pupil fit, but 20 deg puts the board 4 deg below gaze.
CAM_BELOW = 30.0      # deg below the eye's straight-ahead axis: the angle the parts are modelled and printed at
CAM_DIST = 37.4       # lens tip to cornea
CAM_OUT = 0.0         # deg toward the ear
BAR = 4.5             # truss bar width, from the arm plate out to the slot plate
# Angle sweep (2026-11-18): the sled slides along an arc slot centred on the pupil, so at every angle the camera
# stays aimed at the pupil and CAM_DIST away. Two M2.5 screws through the slot into the sled's wing clamp it.
SWEEP = (15.0, 45.0)  # deg below straight ahead
SLOT_R = 60.0         # slot radius from the pupil (the board's ear-side edge is ~60 mm out)
SCREW_DA = 10.0       # the two screws sit this many deg either side of the camera's angle (~21 mm apart)
SLOT_W = 2.9          # M2.5 clearance
SECTOR_W = 11.0       # radial width of the slot plate
SIDE_T = 3.5          # slot plate thickness
SLOT_SCREW_L = 8.0    # M2.5 x 8: through the slot plate and the wing into a nut sunk in the wing's inner face
NUT_AF, NUT_T = 5.3, 2.2   # M2.5 nut pocket: 5.0 mm across flats + 0.3, 2.0 mm thick + 0.2
TICK_D, TICK_W = 0.5, 0.6  # angle ticks cut into the slot plate's outer face

# ---------------------------------------------------------------- U20CAM-9281M
BOARD = 32.0
BOARD_T = 1.6
HOLE_PITCH = 28.0
LENS_TIP = 20.74
CONNECTOR = (-10.7, -2.4, -14.4, -11.1)   # board back side, STEP x0, x1, y0, y1

# ---------------------------------------------------------------- sled and joint
PLATE_T = 2.0
STANDOFF_H = 2.0
PILOT = 2.2           # M2.5 self-tapping into the standoffs
TEETH = 18            # 20 deg per click; 24 made the teeth near the centre ~0.8 mm apart, one nozzle width
R_IN, R_OUT = 3.0, 7.0
DISC_T = 4.0          # each disc, tooth tips to back face
BOLT = 3.4            # M3 clearance (the board's own holes are 3.0 mm, so the board stays on M2.5)
HEAD_D = 6.0          # tunnel through the arm for the tilt screw's head and the screwdriver (M3 head is 5.5)
SCREW_L = 10.0        # M3 x 10
M3_PILOT = 2.5        # M3 cuts its own thread in this (no nuts)
WEB_T = 3.5
GAP = 0.6             # sled web to board edge
PIVOT_GAP = 1.0       # discs clear the frame's front face by this much

# ---------------------------------------------------------------- socket and arm
GROOVE_W0, GROOVE_W1 = 5.0, 7.0   # dovetail width at the front face and at the bottom
GROOVE_D = 4.0                    # depth into the socket from the front face
TONGUE_L = 12.0                   # dovetail engagement
GROOVE_STOP = -34.0               # y of the stop (bottom of the dovetail); lowered from -30 to keep the pocket off the lens opening
SOCKET_FLOOR = 3.4                # material behind the groove; the lock screw threads into it
SOCKET_X = 68.0                   # groove centre x (right side). At 66 the pocket broke into the lens opening
SOCKET_OUT = 74.5                 # outer edge of the socket block (frame is 73.8 wide per side)
SOCKET_TOP = 4.5                  # a plate-thick strip ties the block into the end piece up to here
MIN_WALL = 2.5                    # thinnest wall wanted between the pocket/groove and the lens opening
CL = 0.2                          # sliding clearance per side
ARM_T = 3.5                       # arm plate in front of the frame
LOCK_SCREW = 3.4                  # M3 clearance through the arm
MOUTH = 0.4                       # chamfer where each slot meets the bed, so first-layer squish doesn't pinch the tongue

# ---------------------------------------------------------------- LEDs (3 mm, 850 nm) in clips on the rim
# The rim around each lens opening is one even band, RIM_W wide and as deep as the plate (z -1..2), with
# square edges. A clip hooks over the inner edge of that band anywhere along it, so an LED can be moved
# without reprinting the frame.
# Two clip types, each one print for any spot on its stretch of rim and for either eye (2026-11-19). The LED leans
# a fixed angle from straight back toward the lens opening, square to the rim, so it aims at the pupil from the spot
# where the rim faces it and drifts off as the clip slides away from there. One clip for everything didn't work: the
# housing sits over the opening, so on the top bar (12 mm above the pupil) the LED ended up 7 mm from the cornea, in
# the lashes. The top clip carries its housing `out` mm out over the bar instead, so the tip ends 2 mm inside the
# edge. The side clip can't do that: the camera-arm socket block (below y -3) and the end piece (above y 4) stand
# behind the outer side, so it keeps its housing over the opening and leans further, as the sides need. The spine is
# curved to CLIP_R_MIN so a clip sits on any stretch of rim at least that round. The lower rim is cut off on the
# printed front.
CLIP_TYPES = {"top": dict(tilt=62.0, out=5.0), "side": dict(tilt=72.0, out=0.0)}   # tilt deg, out mm
CLIP_R_MIN = 12.0    # tightest rim curve the clip's spine sits on
LED_XY = [("top", (34.4, 15.7)), ("side", (64.1, -1.0)), ("side", (10.1, 12.6))]   # nearest point on the lens opening's edge
RIM_W = 3.0          # rim band width from the lens opening outward
CLIP_L = 6.4         # clip length along the rim
CLIP_GAP = 0.15      # clearance between the clip and the rim on each face
LIP_T = 1.2          # front and back lips, three lines
LIP_L = 2.8          # how far the lips reach out over the band from the inner edge
SPINE_T = 1.2        # spine along the inner edge, in the lens opening
SHELF = 2.6          # the back lip runs on this far into the opening to carry the housing
BUMP = 0.25          # grip bump near each lip tip, into the gap
FLANGE_CLEAR = 0.2   # the LED's flange clears the top of the back lip by this much
BOSS_R = 2.8         # 5.6 mm housing
# press fit: the flange sits on the housing's back face, the 3 mm body goes into a bore that narrows toward
# the front, and the tip sits against a lip with a hole smaller than the LED
LED_D = 3.0          # LED body
LED_FLANGE = 3.8     # flange diameter
FLANGE_T = 1.0       # flange thickness
LED_BODY = 4.3       # flange to tip (5.3 mm LED overall)
FIT_IN = 3.15        # bore just inside the entry chamfer
FIT_OUT = 2.95       # bore at the tip: printed holes come out ~0.1 mm small, so this grips
ENTRY = 4.0          # chamfer at the back face, down to FIT_IN over ENTRY_L
ENTRY_L = 0.5
HOUSING_L = 2.6      # housing length: grips the back half of the LED body; the dome sticks out the front
# ---------------------------------------------------------------- temple hinge knuckle (on the front)
# The Ericsko knuckle had 1.1 mm of wall round a 1.75 mm filament-pin hole, and an M2 screw split it. It is
# now an M2 self-tapping hole with a thicker knuckle. The temple's fork sweeps to within 2.5 mm of the pin as it
# folds everywhere except the side facing the lens and the front of the frame (200-300 deg, 0 = outward, 90 =
# toward the wearer), so the ring stays at HINGE_R and a web fills that free side out to HINGE_WEB.
HINGE_PIN = (71.07, 6.95)   # pin axis (x, z), right side; runs along y
HINGE_Y = (6.3, 10.25)      # the knuckle's height band, between the temple's two fork arms
HINGE_HOLE = 1.8            # M2 self-tapping; printed holes come out ~0.1 small, so it cuts a shallow thread
HINGE_R = 2.4               # 0.1 clear of the temple's fork as it folds
HINGE_WEB = (200, 300, 4.2) # free sector (deg) and how far the web reaches from the pin

LEG_LEN = 12.0        # LED legs, out the front of the frame, for the clash check
MIN_OFF_AXIS = 10.0

# ---------------------------------------------------------------- top bar and scene camera
BAR_W = 5.0           # flat top bar, the same width all the way across; the lens-opening tops are straightened to match
BAR_R = 3.0           # radius of the new top corners of the lens openings
SCENE_E = 17.2        # scene sled plate half-width (board 16 + 1.2)
SCENE_EAR = (16.6, 24.0)   # x of the lock ear on the right of the plate; it sits on the bar, beside the board
SCENE_BLOCK_X = 25.0  # half-width of the block behind the bridge that holds the dovetail and the lock screw
SCENE_STOP_Y = 11.2   # bottom of the scene dovetail (the nose arch peaks at y = 10.2)
SCENE_LIFT = 15.0     # slide up this far and the sled is out
CONNECTOR_UP = True   # eye boards turned 180 deg, so the connector is on the top edge; set flip: true for both eye cameras

PLATE_BACK = 2.0
BED_Z = -1.0          # front face


# ---------------------------------------------------------------- mesh helpers
def U(meshes):
    meshes = [m for m in meshes if m is not None and len(m.faces)]
    return trimesh.boolean.union(meshes, engine="manifold")


def D(a, bs):
    return trimesh.boolean.difference([a] + list(bs), engine="manifold")


def I(a, b):
    return trimesh.boolean.intersection([a, b], engine="manifold")


def vol(a, b) -> float:
    i = I(a, b)
    return float(i.volume) if len(i.faces) else 0.0


def box(lo, hi):
    return trimesh.creation.box(bounds=[lo, hi])


def cyl(p0, p1, r, n=48):
    return trimesh.creation.cylinder(radius=r, segment=[p0, p1], sections=n)


def hull(meshes):
    return trimesh.convex.convex_hull(np.vstack([m.vertices if hasattr(m, "vertices") else m for m in meshes]))


def frustum(p0, r0, p1, r1, n=48):
    e = (np.asarray(p1) - p0) / np.linalg.norm(np.asarray(p1) - p0) * 0.01
    return hull([cyl(p0, p0 + e, r0, n), cyl(p1 - e, p1, r1, n)])


def prism(poly, z0, z1):
    return trimesh.creation.extrude_polygon(poly, z1 - z0).apply_translation((0, 0, z0))


def moved(m, T):
    out = m.copy()
    out.apply_transform(T)
    return out


MIRROR = np.diag([-1.0, 1, 1, 1])     # trimesh flips the faces of a reflection itself


# ---------------------------------------------------------------- camera model
def camera_meshes():
    """(display mesh, collision mesh) in STEP coordinates. Collision = union of each solid's convex hull."""
    import cadquery as cq
    solids = cq.importers.importStep(str(STEP)).solids().vals()
    disp, hulls = [], []
    for s in solids:
        v, t = s.tessellate(0.1, 0.3)
        if not t:
            continue
        m = trimesh.Trimesh(np.array([p.toTuple() for p in v]), np.array(t))
        disp.append(m)
        if len(m.vertices) >= 4 and m.extents.min() > 1e-3:
            hulls.append(trimesh.convex.convex_hull(m.vertices))
    collide = U(hulls)
    collide.export(CAM_COLLIDE)
    return trimesh.util.concatenate(disp), collide


def cam_frame(tip, pupil, side):
    """4x4 STEP -> world for a camera whose lens tip is at `tip`, aimed at `pupil`.

    With CONNECTOR_UP the board is turned so the connector (STEP y < 0) is on the top edge, toward the rim;
    otherwise it's on the bottom edge. The camera then records upside down: set flip: true in the config.
    """
    A = (pupil - tip) / np.linalg.norm(pupil - tip)
    down = np.array([0, -1.0, 0]) - (np.array([0, -1.0, 0]) @ A) * A
    uy = -down / np.linalg.norm(down)          # STEP +y points up the board
    ux = np.cross(uy, A)
    if CONNECTOR_UP:                           # board turned 180 deg about the lens axis
        ux, uy = -ux, -uy
    T = np.eye(4)
    T[:3, :3] = np.column_stack([ux, uy, A])
    T[:3, 3] = tip - A * LENS_TIP
    return T


# ---------------------------------------------------------------- toothed disc
def rosette(phase: float) -> trimesh.Trimesh:
    """Hirth face in local coords: axis +z, teeth around z = 0, base below.

    Each flank is a plane through the origin, so two faces mesh at any radius. A face flipped and turned
    half a tooth is the same surface, so both halves use this one shape.
    """
    p = 2 * math.pi / TEETH
    s = p / 2
    zb = -0.5 * R_OUT * s - 0.3
    th = phase + np.arange(2 * TEETH) * p / 2
    t = (np.arange(2 * TEETH) % 2 == 0).astype(float)
    n = len(th)
    v = []
    for r in (R_IN, R_OUT):
        v += [(r * math.cos(a), r * math.sin(a), r * s * (k - 0.5)) for a, k in zip(th, t)]
    for r in (R_IN, R_OUT):
        v += [(r * math.cos(a), r * math.sin(a), zb) for a in th]
    f = []
    ti, to, bi, bo = 0, n, 2 * n, 3 * n
    for k in range(n):
        j = (k + 1) % n
        f += [(ti + k, to + k, to + j), (ti + k, to + j, ti + j)]
        f += [(to + k, bo + k, bo + j), (to + k, bo + j, to + j)]
        f += [(ti + k, ti + j, bi + j), (ti + k, bi + j, bi + k)]
        f += [(bi + k, bi + j, bo + j), (bi + k, bo + j, bo + k)]
    ring = trimesh.Trimesh(np.array(v), np.array(f), process=True)
    ring.fix_normals()
    base_t = DISC_T - (0.5 * R_OUT * s + 0.3)
    return U([ring, cyl((0, 0, zb - base_t), (0, 0, zb + 0.01), R_OUT, 96)])


def disc_at(phase, axis_sign, origin):
    """Rosette whose teeth face world `axis_sign` * x, tooth plane at origin."""
    if axis_sign > 0:
        cols = [(0, 0, 1), (0, -1, 0), (1, 0, 0)]
    else:
        cols = [(0, 0, 1), (0, 1, 0), (-1, 0, 0)]
    T = np.eye(4)
    T[:3, :3] = np.column_stack(cols)
    T[:3, 3] = origin
    return moved(rosette(phase), T)


# ---------------------------------------------------------------- frame helpers
def footprint(front):
    sec = front.section(plane_origin=(0, 0, 0.5), plane_normal=(0, 0, 1))
    fp = max(sec.to_2D(to_2D=np.eye(4))[0].polygons_full, key=lambda p: p.area)
    hole = max((Polygon(h) for h in fp.interiors), key=lambda h: h.centroid.x)   # right lens opening
    return fp, hole


def lower_rim(fp, x):
    """(bottom, top) of the lower rim at x."""
    inter = fp.intersection(LineString([(x, -60), (x, 60)]))
    seg = min(getattr(inter, "geoms", [inter]), key=lambda g: g.bounds[1])
    return seg.bounds[1], seg.bounds[3]


def trapezoid(xc, w0, w1, z0, z1):
    return Polygon([(xc - w0 / 2, z0), (xc + w0 / 2, z0), (xc + w1 / 2, z1), (xc - w1 / 2, z1)])


def slot_mouth(xc, w, y0, y1):
    """Chamfer at the bed face (z = BED_Z) along a slot of width w."""
    return y_prism(trapezoid(xc, w + 2 * MOUTH + 1.0, w - 0.01, BED_Z - 0.5, BED_Z + MOUTH), y0, y1)


def clean(m):
    """Keep the one real body. Booleans on the faceted Ericsko mesh leave zero-volume slivers."""
    if m.is_volume and len(m.split(only_watertight=False)) == 1:
        return m
    merged = trimesh.Trimesh(m.vertices, m.faces, process=True)
    merged.update_faces(merged.nondegenerate_faces())
    merged.remove_unreferenced_vertices()
    for cand in (m, merged):
        body = max(cand.split(only_watertight=False), key=lambda q: abs(q.volume))
        if body.is_volume:
            return body
    return body


def y_prism(poly_xz, y0, y1):
    """Extrude an x-z polygon along +y from y0 to y1."""
    m = trimesh.creation.extrude_polygon(poly_xz, y1 - y0)       # along local z
    T = np.array([[1, 0, 0, 0], [0, 0, 1, y0], [0, 1, 0, 0], [0, 0, 0, 1.0]])   # local (x, z', h) -> (x, y0+h, z')
    out = m.copy()
    out.apply_transform(T)
    if out.volume < 0:
        out.invert()
    return out


def x_prism(poly_yz, x0, x1):
    """Extrude a shapely polygon drawn in (y, z) along x from x0 to x1."""
    m = trimesh.creation.extrude_polygon(poly_yz, x1 - x0)
    T = np.eye(4); T[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]   # local (u, v, w) -> world (x = w, y = u, z = v)
    m.apply_transform(T); m.apply_translation((x0, 0, 0))
    return m


def polys(g):
    return [g] if g.geom_type == "Polygon" else [q for q in g.geoms if q.geom_type == "Polygon"]


def prism_any(g, z0, z1):
    return U([prism(q, z0, z1) for q in polys(g) if q.area > 1e-3])


def flat_bar(fp, hole):
    """Top edge straight at the rims' highest point; lens-opening tops straight BAR_W below it.

    Returns the band to add, the right lens-opening area to cut (mirror it for the left), and the two heights.
    """
    xs = np.linspace(-45, 45, 451)
    yt = max(fp.intersection(LineString([(x, -60), (x, 60)])).bounds[3] for x in xs)
    yl = yt - BAR_W
    xe = fp.bounds[2]
    band = unary_union([sbox(-xe, yl, xe, yt), sbox(-xe, 12.0, -58.0, yt), sbox(58.0, 12.0, xe, yt)])
    band = band.buffer(-2.0).buffer(2.0)                        # round the outer top corners (r < half the bar width, or the bar vanishes)
    y0 = yl - 0.5
    seg = hole.intersection(LineString([(-200, y0), (200, y0)]))
    opening = unary_union([hole, sbox(seg.bounds[0], y0 - 2, seg.bounds[2], yl)]).intersection(sbox(-200, -200, 200, yl))
    opening = opening.buffer(-BAR_R).buffer(BAR_R)
    cut = opening.intersection(sbox(-200, yl - 6, 200, yl + 1))
    return band, cut, yt, yl


def scene_mount(fp_new, yl, yt, cam_col, keep_out=None):
    """Scene camera on the front of the bridge, lens level with the middle of the bar (option A).

    The sled's tongue drops into a dovetail cut into the bridge from the front, open at the top, with a stop at
    the bottom, so gravity seats it. An ear on the right of the sled sits on the bar beside the board; an M3 x 10
    through it self-taps into the block behind the bridge. The connector is on the top edge, above the bar.
    """
    lens_y = (yl + yt) / 2
    a_plate = -BOARD_T - STANDOFF_H
    z_pb = BED_Z - CL                                      # sled plate's back face, just off the frame's front face
    zf = z_pb - PLATE_T - STANDOFF_H - BOARD_T             # board front face
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])                 # lens forward, STEP y down, so the connector is up
    T[:3, 3] = (0.0, lens_y, zf)
    e, h = SCENE_E, HOLE_PITCH / 2
    # no standoffs: nothing on the back of the board sticks out except the connector, which has its notch, so
    # the plate runs solid up to the board. Its front face is flat and the sled prints lying on it.
    plate = box((-e, -e, a_plate - PLATE_T), (e, e, -BOARD_T))
    pilots = [cyl((i * h, j * h, a_plate - 5), (i * h, j * h, 2), PILOT / 2, 24) for i in (-1, 1) for j in (-1, 1)]
    notch = box((-11.2, -e - 1, a_plate - 5), (11.2, CONNECTOR[3] + 0.8, 0))
    sled = moved(D(plate, pilots + [notch]), T)

    flare = (GROOVE_W1 - GROOVE_W0) / GROOVE_D
    ear = box((SCENE_EAR[0], yl + 0.2, z_pb - PLATE_T - STANDOFF_H), (SCENE_EAR[1], yt - 0.2, z_pb))   # flush with the plate's front
    tongue = y_prism(trapezoid(0.0, GROOVE_W0 - 0.5 * flare - 2 * CL, GROOVE_W1 - 0.3 * flare - 2 * CL,
                               z_pb - 0.3, BED_Z + GROOVE_D - 0.3), SCENE_STOP_Y, yt - 0.2)
    sx = sum(SCENE_EAR) / 2
    ear_hole = cyl((sx, lens_y, z_pb - PLATE_T - STANDOFF_H - 1), (sx, lens_y, z_pb + 1), LOCK_SCREW / 2, 24)
    sled = D(U([sled, ear, tongue]), [ear_hole])

    z_floor = BED_Z + GROOVE_D + SOCKET_FLOOR
    area = sbox(-SCENE_BLOCK_X, 0, SCENE_BLOCK_X, yt).intersection(fp_new)
    if keep_out is not None:                          # stay off the rim band so LED clips fit there, except round the lock screw
        area = unary_union([area.difference(keep_out), Point(sx, lens_y).buffer(3.0).intersection(fp_new)])
    block = prism_any(area, PLATE_BACK - 0.1, z_floor)
    groove = y_prism(trapezoid(0.0, GROOVE_W0 - flare, GROOVE_W1, BED_Z - 1, BED_Z + GROOVE_D), SCENE_STOP_Y, yt + 5)
    pilot = cyl((sx, lens_y, BED_Z - 1), (sx, lens_y, z_floor - 0.6), M3_PILOT / 2, 24)
    return block, [groove, pilot, slot_mouth(0.0, GROOVE_W0, SCENE_STOP_Y, yt + 5)], sled, T, dict(lens_y=lens_y, screw=[sx, lens_y, z_pb - PLATE_T - STANDOFF_H], z_floor=z_floor)


def rim_frame(hole, xy, fp):
    """Point on the lens opening's edge for an LED_XY entry, with the tangent t and inward normal n there."""
    x, y = xy
    if y is None:
        y = lower_rim(fp, x)[1]
    ring = hole.exterior
    s0 = ring.project(Point(x, y))
    p = np.array(ring.interpolate(s0).coords[0])
    a, b = np.array(ring.interpolate(s0 - 1.0).coords[0]), np.array(ring.interpolate(s0 + 1.0).coords[0])
    t = (b - a) / np.linalg.norm(b - a)
    n = np.array([-t[1], t[0]])
    if not hole.contains(Point(*(p + 0.5 * n))):
        n = -n
    return np.array([p[0], p[1], 0.0]), np.array([t[0], t[1], 0.0]), np.array([n[0], n[1], 0.0])


def led_clip(p, t, n, pupil, rim_slab=None, tilt=None, out=0.0):
    """Clip that hooks over the rim's inner edge at p, with an LED housing on the back aimed at the pupil.

    Local coords: a along the rim (t), b into the lens opening (n, the rim band is b = -RIM_W..0), c = world z.
    The LED is pressed into the housing from the back until its flange sits on the back face, which stops it
    going further. The bore narrows toward the front for grip; the dome sticks out the open front. Its legs run straight back to the
    back lip, then bend sideways along it. With tilt (deg) the LED leans that far from straight back toward the opening
    instead of aiming at the pupil.
    """
    L = np.eye(4)
    L[:3, 0], L[:3, 1], L[:3, 2], L[:3, 3] = t, n, (0, 0, 1.0), p
    if np.linalg.det(L[:3, :3]) < 0:
        L[:3, 0] = -t
    W = lambda q: (L @ np.append(q, 1))[:3]
    g = CLIP_GAP
    c_f, c_b = BED_Z - g, PLATE_BACK + g                  # inner faces of the front and back lips
    a0, a1 = -CLIP_L / 2, CLIP_L / 2
    spine = box((a0, g, c_f - LIP_T), (a1, g + SPINE_T, c_b + LIP_T))
    front = box((a0, -LIP_L, c_f - LIP_T), (a1, g + SPINE_T, c_f))
    back = box((a0, -LIP_L - out, c_b), (a1, g + SPINE_T + (SHELF if out == 0 else 0.0), c_b + LIP_T))
    bumps = [cyl((a0, -LIP_L + 0.7, c), (a1, -LIP_L + 0.7, c), 0.45, 24) for c in (c_f - 0.45 + BUMP, c_b + 0.45 - BUMP)]
    body = U([spine, front, back])
    body.apply_transform(L)
    keep = body.copy()                                    # lips and spine, never cut by the trim behind the housing
    if rim_slab is not None:                              # follow the rim's curve here, so the clip fits any spot
        body = D(body, [rim_slab])
    bumps = U(bumps)
    bumps.apply_transform(L)
    body = U([body, bumps])

    c_top = c_b + LIP_T
    hb = W((0.0, -1.0 - out, c_top))                      # where the legs reach the back lip
    fixed = tilt is not None
    d = math.cos(math.radians(tilt)) * L[:3, 2] + math.sin(math.radians(tilt)) * n if fixed else (pupil - hb) / np.linalg.norm(pupil - hb)

    def place(d):
        # far enough out along d that the tilted flange clears the lip; the legs run from there back to hb
        legs = (FLANGE_CLEAR + LED_FLANGE / 2 * math.sqrt(max(0.0, 1 - d[2] ** 2))) / d[2]
        base = hb + d * legs                              # back of the flange
        rear = base + d * FLANGE_T                        # housing back face
        tip = rear + d * LED_BODY
        return base, rear, tip, rear + d * HOUSING_L
    for _ in range(0 if fixed else 4):
        base, rear, led_tip, mouth = place(d)
        d = (pupil - led_tip) / np.linalg.norm(pupil - led_tip)
    base, rear, led_tip, mouth = place(d)
    flange = rear                                         # the cut behind the housing is at its back face
    housing = cyl(rear, mouth, BOSS_R)
    pad = box((a0, 0.6 - out, c_top - 0.4), (a1, g + SPINE_T + SHELF - out, c_top))
    pad.apply_transform(L)
    web = hull([housing, pad, cyl(rear - d * 3.0, rear, BOSS_R + 0.6)])   # carried on behind the housing, round the leg channel
    bore = [frustum(rear - d * 0.01, ENTRY / 2 + 0.01, rear + d * ENTRY_L, FIT_IN / 2),     # lead-in
            frustum(rear + d * ENTRY_L, FIT_IN / 2, mouth, FIT_OUT / 2),                    # tapered press fit
            cyl(mouth - d * 0.01, mouth + d, FIT_OUT / 2, 32)]                              # open at the front
    above_lip = box((-20, -20, c_top + 0.01), (20, 20, 30))
    above_lip.apply_transform(L)
    # a channel behind the housing for the flange and the legs, down to the back lip; the web round it stays
    channel = I(cyl(rear + d * 0.01, hb - d * 1.0, LED_FLANGE / 2 + 0.2, 32), above_lip)
    clip = clean(D(U([body, web]), bore + [D(channel, [keep])]))
    up = np.array([0, 0, 0.6])
    legs = U([cyl(base, hb + up, 0.6, 12), cyl(hb + up, hb + up + t * 8, 0.6, 12)])
    led = U([cyl(base, rear, LED_FLANGE / 2, 32), cyl(rear - d * 0.01, led_tip - d * LED_D / 2, LED_D / 2, 32),
             trimesh.creation.icosphere(2, LED_D / 2).apply_translation(led_tip - d * LED_D / 2)])
    return clip, dict(pos=led_tip, d=d, legs=legs, mouth=mouth, led=led)


# ---------------------------------------------------------------- build
def build(front_path: Path):
    front = trimesh.load(front_path)
    fp, hole = footprint(front)
    # ---- flat top bar (fp and hole stay the original outline; the lower rim doesn't change)
    band, bar_cut, bar_y, bar_low = flat_bar(fp, hole)
    bar_cut_l = sscale(bar_cut, -1, 1, origin=(0, 0))
    fp_new = unary_union([fp, band]).difference(bar_cut).difference(bar_cut_l)
    front = D(U([front, prism_any(band, BED_Z, PLATE_BACK)]), [prism_any(bar_cut, BED_Z - 1, 12), prism_any(bar_cut_l, BED_Z - 1, 12)])
    front = max(front.split(only_watertight=False), key=lambda m: abs(m.volume))
    # ---- even rim band: RIM_W wide, plate-deep, square edges, all the way round each lens opening
    hole_new = max((Polygon(h) for h in fp_new.interiors), key=lambda h: h.centroid.x)
    rim_band = hole_new.buffer(RIM_W, join_style=1).difference(hole_new)
    rim_band = unary_union([rim_band, sscale(rim_band, -1, 1, origin=(0, 0))])
    front = U([front, prism_any(rim_band, BED_Z, PLATE_BACK)])
    # cut the openings straight through, so the inner edge is square (the Ericsko lens groove leaves a lip on the front)
    openings = unary_union([hole_new, sscale(hole_new, -1, 1, origin=(0, 0))])
    front = D(front, [prism_any(openings, BED_Z - 1, PLATE_BACK + 0.3)])
    front = max(front.split(only_watertight=False), key=lambda m: abs(m.volume))
    fp_new = unary_union([fp_new, rim_band])
    # what a clip has to clear: the band, CLIP_GAP bigger all round (right side)
    rim_slab = prism_any(hole_new.buffer(RIM_W + 8).difference(hole_new.buffer(-CLIP_GAP + 0.01)), BED_Z - CLIP_GAP + 0.01, PLATE_BACK + CLIP_GAP - 0.01)   # 0.01 inside the clip's faces: coplanar cuts leave slivers
    keep_out = unary_union([hole_new.buffer(RIM_W + 0.5), sscale(hole_new.buffer(RIM_W + 0.5), -1, 1, origin=(0, 0))])
    cam_disp, cam_col = camera_meshes()

    pupil = np.array([IPD / 2, PUPIL_Y, PLATE_BACK + EYE_RELIEF])
    a, b = math.radians(CAM_BELOW), math.radians(CAM_OUT)
    tip = pupil + CAM_DIST * np.array([math.sin(b) * math.cos(a), -math.sin(a), -math.cos(a) * math.cos(b)])
    T_cam = cam_frame(tip, pupil, 1)
    A = T_cam[:3, 2]
    tilt = math.degrees(math.asin(A[1]))

    to_world = lambda q: (T_cam @ np.append(q, 1))[:3]
    a_plate = -BOARD_T - STANDOFF_H    # plate front face, STEP z (board back face is at -1.6)
    e = BOARD / 2 + 1.2
    sx = 1 if T_cam[0, 0] > 0 else -1  # STEP x direction that points toward the ear

    def cam_box(x0, x1, y0, y1, z0, z1):
        return hull([np.array([to_world((x, y, z)) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])])

    # ---- sled plate (right): behind the board, four standoffs, M2.5 self-tapping
    plate = cam_box(-e, e, -e, e, a_plate - PLATE_T, a_plate)
    h = HOLE_PITCH / 2
    standoffs = [cyl(to_world((i * h, j * h, a_plate - 0.5)), to_world((i * h, j * h, -BOARD_T)), 2.6, 32)
                 for i in (-1, 1) for j in (-1, 1)]
    pilots = [cyl(to_world((i * h, j * h, a_plate - 5)), to_world((i * h, j * h, 2)), PILOT / 2, 24)
              for i in (-1, 1) for j in (-1, 1)]
    cx0, cx1, cy0, cy1 = CONNECTOR
    # symmetric in STEP x, so the mirrored left sled also clears the (unmirrored) left board's connector
    notch = cam_box(-11.2, 11.2, -e - 1, cy1 + 0.8, a_plate - 5, 0)
    edge = cam_box(sx * (e - 0.01), sx * (e + WEB_T), -e, e, a_plate - PLATE_T, a_plate)   # strut lands here

    # ---- socket on the frame (right)
    y_seat_top = GROOVE_STOP + TONGUE_L
    y_pocket_top = y_seat_top + TONGUE_L + 1.0
    sock_poly = sbox(SOCKET_X - 7, GROOVE_STOP - 2.5, SOCKET_OUT, y_pocket_top + 4.0).difference(hole)
    tie_poly = sbox(SOCKET_X - 7, y_pocket_top, SOCKET_OUT, SOCKET_TOP).difference(hole)
    z_floor = BED_Z + GROOVE_D + SOCKET_FLOOR
    socket = U([prism(sock_poly, BED_Z, z_floor), prism(tie_poly, BED_Z, PLATE_BACK)])   # tie stays plate-thick, clear of the temple
    flare = (GROOVE_W1 - GROOVE_W0) / GROOVE_D                  # width gained per mm of depth
    groove = y_prism(trapezoid(SOCKET_X, GROOVE_W0 - flare, GROOVE_W1, BED_Z - 1, BED_Z + GROOVE_D), GROOVE_STOP, y_seat_top + 0.5)
    pocket = box((SOCKET_X - GROOVE_W1 / 2 - CL, y_seat_top, BED_Z - 1), (SOCKET_X + GROOVE_W1 / 2 + CL, y_pocket_top, BED_Z + GROOVE_D))
    screw_y = GROOVE_STOP + TONGUE_L / 2
    lock_hole = cyl((SOCKET_X, screw_y, BED_Z - 1), (SOCKET_X, screw_y, z_floor - 0.6), M3_PILOT / 2, 24)   # blind

    # ---- arm (right): tongue in the groove, plate on the front face, web out to the disc
    tongue = y_prism(trapezoid(SOCKET_X, GROOVE_W0 - 0.5 * flare - 2 * CL, GROOVE_W1 - 0.3 * flare - 2 * CL,
                               BED_Z - 0.5, BED_Z + GROOVE_D - 0.3),
                     GROOVE_STOP, y_seat_top - 0.2)
    # ---- angle sweep: arcs in the y-z plane, centred on the pupil. phi = deg below straight ahead.
    py, pz = pupil[1], pupil[2]
    on_arc = lambda r, phi: (py - r * math.sin(math.radians(phi)), pz - r * math.cos(math.radians(phi)))
    def sector(r0, r1, p0, p1, n=48):
        ph = np.linspace(p0, p1, n)
        return Polygon([on_arc(r0, p) for p in ph] + [on_arc(r1, p) for p in ph[::-1]])
    wing_x0 = pupil[0] + BOARD / 2 + GAP + 0.2          # clear of the board's ear-side edge
    wing_x1 = pupil[0] + e + WEB_T                      # flush with the sled plate's edge strip
    side_x0, side_x1 = wing_x1 + 0.2, wing_x1 + 0.2 + SIDE_T
    screw_pts = [on_arc(SLOT_R, CAM_BELOW + s * SCREW_DA) for s in (-1, 1)]

    # sled (right): plate and standoffs for the board, the edge strip, and a wing in the slot plate's plane
    wing = x_prism(sector(SLOT_R - 5.5, SLOT_R + 4.5, CAM_BELOW - SCREW_DA - 5.0, CAM_BELOW + SCREW_DA + 5.0), wing_x0, wing_x1)
    wing_pilots = [cyl((wing_x0 - 1, y, z), (wing_x1 + 1, y, z), SLOT_W / 2, 24) for y, z in screw_pts]   # clearance, the nut threads
    # hex nut pockets open on the wing's inner (board) face. A corner points up as the sled prints (plate back down,
    # so up = toward the eye), which gives the pocket a pointed roof that prints without support.
    up = T_cam[1:3, 2] / np.linalg.norm(T_cam[1:3, 2]); across = np.array([-up[1], up[0]])
    def hexagon(c, af):
        rc = af / math.sqrt(3)
        return Polygon([np.asarray(c) + rc * (math.cos(k * math.pi / 3) * up + math.sin(k * math.pi / 3) * across) for k in range(6)])
    nut_pockets = [x_prism(hexagon(p, NUT_AF), wing_x0 - 1, wing_x0 + NUT_T) for p in screw_pts]
    # the wing's outer arc bulged 0.8 mm past the plate's back face, so the sled rocked on it instead of lying flat
    behind = cam_box(-80, 80, -80, 80, a_plate - PLATE_T - 60, a_plate - PLATE_T)
    sled_r = D(U([plate, edge, wing] + standoffs), pilots + wing_pilots + nut_pockets + [notch, behind])
    sled_r = max(sled_r.split(only_watertight=False), key=lambda m: abs(m.volume))

    # arm (right): tongue and plate in the socket, a slot plate beside the sled, three bars between them
    arm_plate = box((SOCKET_X - GROOVE_W1 / 2 - 3, GROOVE_STOP, BED_Z - ARM_T), (SOCKET_X + GROOVE_W1 / 2 + 3, y_seat_top - 0.2, BED_Z - 0.05))
    p_lo, p_hi = SWEEP[0] - SCREW_DA - 4, SWEEP[1] + SCREW_DA + 4
    r0, r1 = SLOT_R - SECTOR_W / 2, SLOT_R + SECTOR_W / 2
    side = x_prism(sector(r0, r1, p_lo, p_hi), side_x0, side_x1)
    slot = x_prism(LineString([on_arc(SLOT_R, p) for p in np.linspace(SWEEP[0] - SCREW_DA, SWEEP[1] + SCREW_DA, 60)]).buffer(SLOT_W / 2, 24),
                   side_x0 - 1, side_x1 + 1)
    ax0, ax1 = SOCKET_X - GROOVE_W1 / 2 - 3, SOCKET_X + GROOVE_W1 / 2 + 3
    arm_end = lambda y0, y1: box((ax0, y0, BED_Z - ARM_T), (ax1, y1, BED_Z - 0.05))
    a_top, a_bot = arm_end(y_seat_top - 0.2 - BAR, y_seat_top - 0.2), arm_end(GROOVE_STOP, GROOVE_STOP + BAR)
    s_top = x_prism(sector(r0, r1, p_lo, p_lo + 6), side_x0, side_x1)     # the end nearest straight ahead (higher)
    s_bot = x_prism(sector(r0, r1, p_hi - 6, p_hi), side_x0, side_x1)
    strut = U([hull([a_top, s_top]), hull([a_bot, s_bot]), hull([a_top, s_bot])])
    lock_arm = cyl((SOCKET_X, screw_y, BED_Z - ARM_T - 1), (SOCKET_X, screw_y, BED_Z + GROOVE_D + 1), LOCK_SCREW / 2, 24)
    # the bars run forward over the lock screw, so a tunnel lets the screwdriver in from the front
    lock_tunnel = cyl((SOCKET_X, screw_y, BED_Z - ARM_T + 0.01), (SOCKET_X, screw_y, BED_Z - ARM_T - 80), HEAD_D / 2, 48)
    # angle ticks beside the slot, read at the centre of the upper screw's head: long at 15, 30, 45, short between
    ticks = []
    for phi in range(int(SWEEP[0]), int(SWEEP[1]) + 1, 5):
        a = phi - SCREW_DA
        r_out = SLOT_R + (4.8 if phi % 15 == 0 else 3.8)
        ticks.append(x_prism(LineString([on_arc(SLOT_R + 2.6, a), on_arc(r_out, a)]).buffer(TICK_W / 2, 8), side_x1 - TICK_D, side_x1 + 1))
    arm_r = D(U([tongue, arm_plate, strut, side]), [slot, lock_arm, lock_tunnel] + ticks)
    arm_r = max(arm_r.split(only_watertight=False), key=lambda m: abs(m.volume))
    # display screws: M2.5 x 8, heads on the slot plate's outer face
    slot_m = U([U([cyl((side_x1, y, z), (side_x1 + 2.0, y, z), 2.25, 32), cyl((side_x1 + 0.01, y, z), (side_x1 - SLOT_SCREW_L, y, z), 1.25, 24)])
                for y, z in screw_pts])
    nuts_m = U([D(x_prism(hexagon(p, 5.0), wing_x0 + NUT_T - 2.0, wing_x0 + NUT_T), [cyl((wing_x0, p[0], p[1]), (wing_x0 + 3, p[0], p[1]), 1.25, 24)])
                for p in screw_pts])
    # wall left round each nut pocket, in the wing's plane through the pocket
    sec = sled_r.section(plane_origin=(wing_x0 + NUT_T / 2, 0, 0), plane_normal=(1, 0, 0))
    sec_polys = [Polygon(d[:, 1:3]).buffer(0) for d in sec.discrete] if sec is not None else []
    def wall_round(p):        # the wing's outline is the biggest ring round the screw; the pocket's own ring holds it too
        rings = [pg for pg in sec_polys if pg.contains(Point(p))]
        return max(rings, key=lambda pg: pg.area).exterior.distance(hexagon(p, NUT_AF)) if rings else 0.0
    nut_wall = min(wall_round(p) for p in screw_pts)
    sweep_at = lambda phi: trimesh.transformations.rotation_matrix(math.radians(CAM_BELOW - phi), (1, 0, 0), pupil)
    lz = BED_Z - ARM_T
    lock_m = U([cyl((SOCKET_X, screw_y, lz - 3.0), (SOCKET_X, screw_y, lz), 2.75, 32), cyl((SOCKET_X, screw_y, lz - 0.01), (SOCKET_X, screw_y, lz + SCREW_L), 1.5, 24)])

    # ---- LED clips (right)
    # one clip, built at the origin on a rim that runs along x with the opening toward +y, then placed at each spot
    gz0, gz1 = BED_Z - CLIP_GAP + 0.01, PLATE_BACK + CLIP_GAP - 0.01
    round_rim = D(box((-20, -RIM_W - 8, gz0), (20, 2 * CLIP_R_MIN, gz1)),
                  [cyl((0, CLIP_R_MIN, gz0 - 1), (0, CLIP_R_MIN, gz1 + 1), CLIP_R_MIN - CLIP_GAP, 180)])
    clip0, info0 = {}, {}
    for k, ct in CLIP_TYPES.items():
        clip0[k], info0[k] = led_clip(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), None, round_rim, ct["tilt"], ct["out"])

    def place_clip(kind, p, t, n):
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = t, n, (0, 0, 1.0), p
        if np.linalg.det(T[:3, :3]) < 0:
            T[:3, 0] = -t                                  # the clip is symmetric along the rim, so either way round fits
        i0 = info0[kind]
        info = dict(pos=(T @ np.append(i0["pos"], 1))[:3], d=T[:3, :3] @ i0["d"], mouth=(T @ np.append(i0["mouth"], 1))[:3],
                    legs=moved(i0["legs"], T), led=moved(i0["led"], T), kind=kind)
        return moved(clip0[kind], T), info

    def aim_error(info):
        q = pupil - info["pos"]
        return math.degrees(math.acos(np.clip(info["d"] @ q / np.linalg.norm(q), -1, 1)))

    clips, leds = [], []
    for kind, xy in LED_XY:
        p_r, t_r, n_r = rim_frame(hole_new, xy, fp)
        clip, info = place_clip(kind, p_r, t_r, n_r)
        info["aim_err"] = aim_error(info)
        info["tip_in"] = float((info["pos"] - p_r) @ n_r)
        w = info["pos"] - tip
        clips.append(clip)
        leds.append(dict(info, rim_at=p_r, off_axis=float(np.linalg.norm(w - (w @ A) * A)),
                         to_pupil=float(np.linalg.norm(pupil - info["pos"])), off_normal=math.degrees(math.acos(info["d"][2])),
                         behind_frame=float(info["mouth"][2] - PLATE_BACK)))

    walls = [sbox(SOCKET_X - GROOVE_W1 / 2 - CL, y_seat_top, SOCKET_X + GROOVE_W1 / 2 + CL, y_pocket_top),
             sbox(SOCKET_X - GROOVE_W1 / 2, GROOVE_STOP, SOCKET_X + GROOVE_W1 / 2, y_seat_top)]
    pocket_wall = min(w.distance(hole) for w in walls)
    outer_wall = SOCKET_OUT - (SOCKET_X + GROOVE_W1 / 2 + CL)

    # ---- scene camera on the front of the bridge
    scene_block, scene_cuts, scene_sled_w, T_scene, scene = scene_mount(fp_new, bar_low, bar_y, cam_col, keep_out)

    bed = box((-200, -200, BED_Z), (200, 200, 100))
    adds_r = I(socket, bed)
    chamfers = [slot_mouth(SOCKET_X, GROOVE_W0, GROOVE_STOP, y_seat_top), slot_mouth(SOCKET_X, GROOVE_W1 + 2 * CL, y_seat_top, y_pocket_top)]
    cuts_r = [groove, pocket, lock_hole] + chamfers
    hx, hz = HINGE_PIN
    a0, a1, rw = HINGE_WEB
    web_poly = Polygon([(hx, hz)] + [(hx + rw * math.cos(math.radians(a)), hz + rw * math.sin(math.radians(a)))
                                      for a in np.linspace(a0, a1, 21)])
    knuckle = y_prism(unary_union([Point(hx, hz).buffer(HINGE_R, 64), web_poly]), *HINGE_Y)
    hinge_hole = cyl((hx, HINGE_Y[0] - 3, hz), (hx, HINGE_Y[1] + 3, hz), HINGE_HOLE / 2, 32)
    front_spike = D(U([front, adds_r, moved(adds_r, MIRROR), scene_block, knuckle, moved(knuckle, MIRROR)]),
                    cuts_r + [moved(c, MIRROR) for c in cuts_r] + scene_cuts + [hinge_hole, moved(hinge_hole, MIRROR)])
    # booleans on the faceted Ericsko mesh leave zero-volume slivers; keep the one real body
    front_spike = clean(front_spike)

    # ---- left side: arm mirrored; the camera itself is not mirrored, only re-aimed
    arm_l, sled_l = moved(arm_r, MIRROR), moved(sled_r, MIRROR)
    tip_l = tip * (-1, 1, 1)
    T_cam_l = cam_frame(tip_l, pupil * (-1, 1, 1), -1)

    camera_r, camera_l = moved(cam_col, T_cam), moved(cam_col, T_cam_l)
    eye = trimesh.creation.icosphere(3, 12.0).apply_translation(pupil + (0, 0, 12.0))

    # ---- checks
    rep = dict(tilt=tilt, aim_dist=float(np.linalg.norm(pupil - tip)), tip=tip, pupil=pupil, leds=leds,
               lens_in_front=float(BED_Z - tip[2]), pocket_wall=pocket_wall, outer_wall=outer_wall,
               bar=(bar_low, bar_y), scene=scene)
    scene_cam = moved(cam_col, T_scene)
    rep["scene_cam_frame"] = vol(scene_cam, front_spike)
    rep["scene_sled_frame"] = vol(scene_sled_w, front_spike)
    rep["scene_sled_lifted"] = vol(scene_sled_w.copy().apply_translation((0, SCENE_LIFT, 0)), front_spike)
    rep["scene_sled_cam"] = vol(scene_sled_w, scene_cam)
    plug = box((CONNECTOR[0] - 0.3, CONNECTOR[2] - 0.3, -26), (CONNECTOR[1] + 0.3, CONNECTOR[3] + 0.3, -BOARD_T))   # plug fits inside the receptacle's outline
    rep["plug_scene"] = vol(moved(plug, T_scene), U([front_spike, scene_sled_w]))
    rep["plug_eye"] = (vol(moved(plug, T_cam), front_spike), vol(moved(plug, T_cam), U([arm_r, sled_r])))
    lock_driver = cyl((SOCKET_X, screw_y, BED_Z - ARM_T - 3.1), (SOCKET_X, screw_y, BED_Z - ARM_T - 80), HEAD_D / 2 - 0.3, 32)
    rep["lock_driver"] = (vol(lock_driver, arm_r), vol(lock_driver, moved(cam_col, T_cam)))
    rep["tongue_frame"] = vol(arm_r, front_spike)
    rep["tongue_pulled_up"] = vol(arm_r.copy().apply_translation((0, TONGUE_L + 0.5, 0)), front_spike)
    rep["tongue_out_front"] = vol(arm_r.copy().apply_translation((0, TONGUE_L + 0.5, -GROOVE_D - 1)), front_spike)
    rep["leg_hits"] = [vol(l["legs"], camera_r) for l in leds]
    clips_r = U(clips)
    rep["clip_frame"] = [vol(c, front_spike) for c in clips]          # only the grip bumps should overlap
    rep["clip_on_path"] = [vol(c.copy().apply_translation(rim_frame(hole_new, xy, fp)[2] * (LIP_L + 0.6)), front_spike)
                           for c, (_, xy) in zip(clips, LED_XY)]            # slid in from the lens opening
    rep["clip_eye"] = vol(clips_r, eye)
    rep["legs_clip"] = [vol(l["legs"], c) for l, c in zip(leds, clips)]
    rep["led_clip"] = [vol(l["led"], c) for l, c in zip(leds, clips)]      # press-fit squeeze only
    # how far inside the camera's view each clip comes: smallest angle between the camera axis and the clip
    rep["clip_view_deg"] = [float(np.degrees(np.arccos(np.clip(((c.vertices - tip) / np.linalg.norm(c.vertices - tip, axis=1)[:, None]) @ A, -1, 1)).min()))
                            for c in clips]
    # where along the rim a clip fits: drop a test clip every 4 mm round the opening
    ring = hole_new.exterior
    bump_only = None
    rep["rim_sweep"] = []
    for s0 in np.arange(0, ring.length, 4.0):
        q = ring.interpolate(s0).coords[0]
        pr, tr, nr = rim_frame(hole_new, (q[0], q[1]), fp)
        row = [float(s0), q]
        for k in CLIP_TYPES:
            c, inf = place_clip(k, pr, tr, nr)
            row.append((vol(c, front_spike), aim_error(inf), float(np.linalg.norm(pupil - inf["pos"])), float((inf["pos"] - pr) @ nr)))
        rep["rim_sweep"].append(row)
    # sweep: at each angle, what the sled + camera hit, what shows in the camera's view, and where the wearer
    # sees the top of the board (deg below straight ahead, from the eye's centre of rotation)
    fx, fy = math.tan(math.radians(57 / 2)), math.tan(math.radians(37 / 2))
    dist = float(np.linalg.norm(pupil - tip)) + 5
    corners = [to_world((sxx * fx * dist, syy * fy * dist, LENS_TIP + dist)) for sxx in (-1, 1) for syy in (-1, 1)]
    view0 = hull([np.array([tip + A * 0.5] + corners)])
    rot_c = pupil + (0, 0, 13.5)
    rep["sweep"] = {}
    for phi in np.arange(SWEEP[0], SWEEP[1] + 0.1, 5.0):
        R = sweep_at(phi)
        cam_p, sled_p, view_p = moved(camera_r, R), moved(sled_r, R), moved(view0, R)
        bv = moved(cam_col, R @ T_cam).vertices - rot_c
        top = -np.degrees(np.arctan2(bv[:, 1], -bv[:, 2])).max()
        rep["sweep"][float(phi)] = dict(
            cam_frame=vol(cam_p, front_spike), sled_frame=vol(sled_p, front_spike), vs_arm=vol(U([cam_p, sled_p]), arm_r),
            vs_clips=vol(U([cam_p, sled_p]), clips_r), vs_eye=vol(U([cam_p, sled_p]), eye),
            view_frame=vol(view_p, front_spike), view_arm=vol(view_p, arm_r), view_clips=vol(view_p, clips_r), top=float(top),
            dist=float(np.linalg.norm(pupil - (R @ np.append(tip, 1))[:3])))
    rep["slot_screws"] = vol(slot_m, arm_r), vol(slot_m, sled_r), vol(slot_m, camera_r), vol(nuts_m, sled_r), vol(nuts_m, camera_r)
    rep["nut_wall"] = nut_wall
    slot_driver = U([cyl((side_x1 + 2.1, y, z), (side_x1 + 80, y, z), 2.0, 24) for y, z in screw_pts])
    rep["slot_driver"] = vol(slot_driver, front_spike), vol(slot_driver, arm_r)

    # ---- print poses
    def print_pose(m, R):
        out = moved(m, R)
        out.apply_translation(-out.bounds[0])
        return out
    down = lambda v: trimesh.geometry.align_vectors(v, (0, 0, -1.0))   # this face of the part goes on the bed
    from print_check import support
    # arm: try a few faces on the bed and keep the one that needs the least support
    def best_pose(m0, cands, key):
        best = None
        for nm, v in cands.items():
            sv = support(print_pose(m0, down(v)))[0]
            rep.setdefault(key, {})[nm] = sv
            if best is None or sv < best[0]:
                best = (sv, nm, v)
        rep[key + "_pose"] = best[1]
        return print_pose(m0, down(best[2]))
    arm_print = best_pose(arm_r, {"slot plate outer face": (1, 0, 0), "slot plate inner face": (-1, 0, 0), "front": (0, 0, -1),
                                  "top": (0, 1, 0), "bottom": (0, -1, 0)}, "arm_support")
    sled_print = best_pose(sled_r, {"plate back": -T_cam[:3, 2], "wing outer face": (1, 0, 0), "wing inner face": (-1, 0, 0),
                                    "top edge": T_cam[:3, 1], "bottom edge": -T_cam[:3, 1]}, "sled_support")
    def clip_pose(c, cand):
        best = None
        for v in cand:
            m = moved(c, down(v)); m.apply_translation(-m.bounds[0])
            sv = support(m)[0]
            if best is None or sv < best[0]:
                best = (sv, m)
        return best
    clip_parts, rep["clip_support"] = {}, {}
    for k in CLIP_TYPES:                                   # standing on its front face, bore vertical, so the press fit prints round
        rep["clip_support"][k], clip_parts[f"led_clip_{k}"] = clip_pose(clip0[k], [info0[k]["d"]])   # same clip for every spot, both eyes
    parts = dict(front_spike=front_spike, arm_R=arm_print, arm_L=print_pose(arm_print, MIRROR),
                 sled_R=sled_print, sled_L=print_pose(sled_print, MIRROR),
                 scene_sled=print_pose(scene_sled_w, down((0, 0, -1))), **clip_parts)   # scene sled flat on its front face
    worn = dict(front_spike=front_spike, arm_R=arm_r, arm_L=arm_l, sled_R=sled_r, sled_L=sled_l,
                camera_R=moved(cam_disp, T_cam), camera_L=moved(cam_disp, T_cam_l),
                slot_screws_R=U([slot_m, nuts_m]), slot_screws_L=moved(U([slot_m, nuts_m]), MIRROR),
                **{f"camera_R_{int(a)}": moved(cam_disp, sweep_at(a) @ T_cam) for a in SWEEP},
                **{f"sled_R_{int(a)}": moved(sled_r, sweep_at(a)) for a in SWEEP},
                eye_R=eye, eye_L=moved(eye, MIRROR), scene_sled=scene_sled_w, camera_S=moved(cam_disp, T_scene),
                lock_R=lock_m, lock_L=moved(lock_m, MIRROR),
                led_clips_R=clips_r, led_clips_L=moved(clips_r, MIRROR),
                leds_R=U([l["led"] for l in leds]), leds_L=moved(U([l["led"] for l in leds]), MIRROR))
    joints = dict(units="mm", axes="x across (wearer's right +), y up, z toward wearer",
                  camera_step=str(STEP.relative_to(HERE.parent.parent)), camera_T={"R": T_cam.tolist(), "L": T_cam_l.tolist(), "S": T_scene.tolist()},
                  scene=dict(slide_axis="+y", travel=SCENE_LIFT, at=[0.0, SCENE_STOP_Y, BED_Z],
                             lock=dict(screw="M3 x 10 through the sled's ear, self-tapping into the block behind the bridge",
                                       at=scene["screw"], z_floor=scene["z_floor"])),
                  camera=dict(below_deg=CAM_BELOW, dist=CAM_DIST, out_deg=CAM_OUT, pupil=pupil.tolist(),
                              sweep_deg=list(SWEEP), sweep_axis="x through the pupil", slot_radius=SLOT_R,
                              screws="2 x M2.5 x 8 through the arc slot and the wing, into M2.5 nuts in the wing's inner face",
                              ticks="every 5 deg, long at 15/30/45, read at the upper screw's centre"),
                  led_clips={"types": CLIP_TYPES, "R": [dict(type=l["kind"], rim_at=l["rim_at"].tolist(), aim=l["d"].tolist()) for l in leds]},
                  lock=dict(screw="M3 x 10 through the arm, self-tapping into the socket", at=[SOCKET_X, screw_y, BED_Z - ARM_T], z_floor=z_floor))
    return parts, worn, joints, rep


# ---------------------------------------------------------------- preview
def preview(worn, rep, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    right = lambda t: t[t[:, :, 0].min(axis=1) > 5]
    items = [(right(worn["front_spike"].triangles), "#3a3a3a", 0.9), (worn["arm_R"].triangles, "#d9822b", 0.95),
             (worn["sled_R"].triangles, "#7b5cd6", 0.95), (worn["camera_R"].triangles, "#2e9e5b", 0.95),
             (worn["camera_R_15"].triangles, "#2e9e5b", 0.25), (worn["camera_R_45"].triangles, "#2e9e5b", 0.25),
             (worn["led_clips_R"].triangles, "#d33", 0.95), (worn["eye_R"].triangles, "#e3cfb0", 0.35)]
    views = [("three-quarter, from the front", 15, -60), ("side, from the ear", 0, 0), ("from the front", 0, -90)]
    fig = plt.figure(figsize=(18, 7))
    for i, (name, elev, azim) in enumerate(views):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        for t, c, a in items:
            ax.add_collection3d(Poly3DCollection(t[:, :, [0, 2, 1]], facecolor=c, edgecolor="none", alpha=a))
        q = np.array([rep["tip"], rep["pupil"]])
        ax.plot(*q[:, [0, 2, 1]].T, color="#2e9e5b", lw=1.5)
        for led in rep["leds"]:
            q = np.array([led["pos"], rep["pupil"]])
            ax.plot(*q[:, [0, 2, 1]].T, color="#d33", lw=1, ls="--")
        ax.set_xlim(0, 80); ax.set_ylim(-60, 20); ax.set_zlim(-60, 20)
        ax.set_box_aspect((80, 80, 80))
        ax.set_xlabel("x across"); ax.set_ylabel("z toward wearer"); ax.set_zlabel("y up")
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(name, fontsize=11)
    fig.suptitle(f"Right eye. Lens {rep['lens_in_front']:.1f} mm in front of the frame, {CAM_BELOW:.0f} deg below "
                 f"straight ahead ({SWEEP[0]:.0f}-{SWEEP[1]:.0f} slot, faded), {rep['aim_dist']:.0f} mm from the cornea. "
                 "Grey = front, orange = arm, purple = sled, green = U20CAM, red = LED clips", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def export_ready(m):
    """Snap to a 1 micron grid and merge, so the float32 STL doesn't open seams where vertices nearly touch."""
    q = trimesh.Trimesh(np.round(m.vertices, 3), m.faces, process=True)
    q.update_faces(q.nondegenerate_faces())
    q.update_faces(q.unique_faces())
    q.remove_unreferenced_vertices()
    return q if q.is_watertight else m


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else FRONT
    (OUT / "worn").mkdir(parents=True, exist_ok=True)
    parts, worn, joints, r = build(src)
    for name, m in parts.items():
        m = export_ready(m)
        m.export(OUT / f"{name}.stl")
        print(f"{name}: watertight={m.is_watertight}, {' x '.join(f'{e:.1f}' for e in m.extents)} mm")
    for name, m in worn.items():
        m.export(OUT / "worn" / f"{name}.stl")
    (OUT / "worn" / "joints.json").write_text(json.dumps(joints, indent=1))

    print(f"\nPupil {np.round(r['pupil'], 1)}. Lens tip {np.round(r['tip'], 1)}: {r['lens_in_front']:.1f} mm in front of the frame, "
          f"{CAM_BELOW:.0f} deg below straight ahead, {r['aim_dist']:.1f} mm from the cornea.")
    for i, led in enumerate(r["leds"]):
        flag = "" if led["off_axis"] >= MIN_OFF_AXIS else "  <-- too close to the camera axis"
        print(f"LED {i + 1} ({led['kind']} clip) at rim {np.round(led['rim_at'][:2], 1)}: {led['to_pupil']:.1f} mm from the pupil, {led['off_axis']:.1f} mm off the camera axis, "
              f"beam centre {led['aim_err']:.0f} deg off the pupil, tip {led['tip_in']:.1f} mm inside the opening's edge and {r['pupil'][2] - led['pos'][2]:.1f} mm in front of the cornea, housing reaches {led['behind_frame']:.1f} mm behind the frame{flag}")
        print(f"       clip vs frame {r['clip_frame'][i]:.2f} mm3 (grip bumps only), sliding on {r['clip_on_path'][i]:.2f}, "
              f"legs vs camera {r['leg_hits'][i]:.2f}, vs clip {r['legs_clip'][i]:.2f}, LED in bore {r['led_clip'][i]:.2f} (the print adds the squeeze), {r['clip_view_deg'][i]:.0f} deg off the camera axis")
    print(f"Clips vs eye {r['clip_eye']:.2f} mm3; " + "; ".join(f"{k} clip leans {ct['tilt']:.0f} deg, print support {r['clip_support'][k] / 1000:.2f} cm3" for k, ct in CLIP_TYPES.items()))
    sw = r["rim_sweep"]
    print("Rim sweep, a clip every 4 mm round the opening: fits or hits (mm3 over the grip bumps), beam centre off the pupil, "
          "LED to pupil, tip inside the opening's edge")
    kinds = list(CLIP_TYPES)
    base = [min(row[2 + j][0] for row in sw) for j in range(len(kinds))]
    for row in sw:
        q = row[1]
        cells = []
        for j, k in enumerate(kinds):
            v, err, dist, tin = row[2 + j]
            cells.append(f"{k}: {'fits     ' if v <= base[j] + 0.5 else f'hits {v - base[j]:4.1f}'} {err:3.0f} deg {dist:4.1f} mm {tin:4.1f} in")
        print(f"   ({q[0]:5.1f}, {q[1]:5.1f})  " + "   ".join(cells))
    lv = r["lock_driver"]
    print(f"\nLock screw from the front: screwdriver path hits arm {lv[0]:.2f}, camera {lv[1]:.2f} (want 0)")
    print(f"Sweep {SWEEP[0]:.0f}-{SWEEP[1]:.0f} deg (sled + camera hits in mm3, want 0; view = what shows in the image):")
    for phi, d in r["sweep"].items():
        print(f"  {phi:4.0f} deg: {d['dist']:.1f} mm; hits frame {d['cam_frame'] + d['sled_frame']:.2f}, arm {d['vs_arm']:.2f}, "
              f"clips {d['vs_clips']:.2f}, eye {d['vs_eye']:.2f}; in view frame {d['view_frame']:.1f}, arm {d['view_arm']:.1f}, "
              f"clips {d['view_clips']:.1f}; board top {d['top']:.0f} deg below your gaze")
    ss = r["slot_screws"]
    print(f"Slot screws vs sled {ss[1]:.2f}, vs camera {ss[2]:.2f}; nuts vs sled {ss[3]:.2f}, vs camera {ss[4]:.2f} (all want 0); "
          f"thinnest wall round a nut pocket {r['nut_wall']:.1f} mm")
    print(f"Slot screws vs arm {ss[0]:.2f} (want 0, clearance); "
          f"screwdriver from the ear side hits frame {r['slot_driver'][0]:.2f}, arm {r['slot_driver'][1]:.2f}")
    for k in ("arm_support", "sled_support"):
        print(f"{k.split('_')[0].title()} print support by face on the bed (cm3): " + ", ".join(f"{a} {v / 1000:.2f}" for a, v in r[k].items())
              + f"  -> {r[k + '_pose']}")
    print(f"Arm in socket overlaps frame {r['tongue_frame']:.2f} mm3 (want 0); lifted {TONGUE_L + 0.5:.1f} mm "
          f"{r['tongue_pulled_up']:.1f} (want 0, it's in the pocket); then out the front {r['tongue_out_front']:.1f} (want 0)")
    print(f"Socket: thinnest wall to the lens opening {r['pocket_wall']:.1f} mm (want >= {MIN_WALL}), outer wall {r['outer_wall']:.1f} mm")
    print(f"Top bar: flat from y = {r['bar'][0]:.1f} to {r['bar'][1]:.1f} ({BAR_W:.0f} mm), end to end")
    print(f"Scene camera: hits frame {r['scene_cam_frame']:.2f}, sled seated {r['scene_sled_frame']:.2f}, "
          f"sled lifted {SCENE_LIFT:.0f} mm {r['scene_sled_lifted']:.2f}, sled vs camera {r['scene_sled_cam']:.2f} (all want 0)")
    print(f"Plug path: scene {r['plug_scene']:.2f}, eye frame/arm+sled {r['plug_eye'][0]:.2f}/{r['plug_eye'][1]:.2f} (want 0)")
    preview(worn, r, OUT / "preview.png")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
