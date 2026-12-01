"""Lay all the spike parts out on one plate in a Bambu Studio project. Bambu Lab P1S, 0.4 mm nozzle, PETG Basic.

    python hardware/spikes/bambu_plates.py

    python hardware/spikes/bambu_plates.py front_spike     # just these parts, e.g. to reprint one
    python hardware/spikes/bambu_plates.py led_clips       # a named set (see SETS): all eight LED clips

Run eye_arm_led_spike.py first. Writes out/bambu/eye_arm_led_spike.3mf, or out/bambu/<parts>.3mf for a reprint. Every part keeps the orientation the
spike exported it in (no auto-orient).

    front, both temples              0.20 mm (set on each part); front no supports (the slot roofs are
                                     bridges), temples tree supports touching the plate only
    scene sled                       0.12 mm, flat on its front face, no supports
    arms, eye camera sleds, LED clips   0.12 mm, tree supports touching the plate only (set on each part)
    LED clips                        two designs (top, side), four of each: a top and two sides per eye, and spares

The project's process is 0.12 mm Fine; the 0.2 mm layers and the supports are per-part settings,
so they show in the part list, not as a changed preset. The temples come from hardware/frame/out/ (run
combined_frame.py), already in their print pose, outer face down. Bambu Studio's command line doesn't follow a preset's
"inherits" chain, so each system preset is merged into one full file first. The bed is the Textured PEI plate
(PETG can't go on the Cool Plate). The plate goes in through --load-assemble-list.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).parent
OUT = HERE / "out"
STUDIO = Path("/Applications/BambuStudio.app/Contents/MacOS/BambuStudio")
SYSTEM = Path.home() / "Library/Application Support/BambuStudio/system/BBL"
MACHINE = "Bambu Lab P1S 0.4 nozzle"
FILAMENT = "Bambu PETG Basic @BBL X1C"      # Bambu's PETG preset for the X1 and P1 printers
BED = {"curr_bed_type": "Textured PEI Plate"}
SUPPORTS = {"enable_support": "1", "support_type": "tree(auto)", "support_on_build_plate_only": "1"}

PROCESS = "0.12mm Fine @BBL X1C"               # covers the P1S 0.4 nozzle
# Where each part's lower-left corner goes on the 256 x 256 bed, in mm (y = 0 at the front). Bambu's own arrange
# gives up on a single plate here, so the layout is fixed by hand: front and temples in rows on the left, small
# parts on the right, at least 8 mm apart so the tree supports have room, clear of the purge corner (0-18, 0-28).
LAYOUT = {
    "front_spike": (30, 12), "arm_R": (180, 12), "arm_L": (180, 74),
    "../../frame/out/temple_R": (6, 82), "../../frame/out/temple_L": (6, 138), "scene_sled": (6, 194),
    "sled_R": (60, 192), "sled_L": (122, 192),
    **{f"led_clip_top#{i}": (180 + 18 * i, 138) for i in range(4)},     # name#n: the n-th copy of name.stl
    **{f"led_clip_side#{i}": (180 + 18 * i, 158) for i in range(4)},
}
CLIPS = [f"led_clip_{k}#{i}" for k in ("top", "side") for i in range(4)]
SETS = {"led_clips": CLIPS, "arms_sleds_clips": ["arm_R", "arm_L", "sled_R", "sled_L"] + CLIPS}
PLATES = [
    ("Eye arm + LED spike", [("front_spike", {"layer_height": "0.2", "wall_loops": "4"}),   # 4 walls: the hinge knuckle prints solid
                             ("scene_sled", {}),
                             ("../../frame/out/temple_R", {"layer_height": "0.2", **SUPPORTS}),
                             ("../../frame/out/temple_L", {"layer_height": "0.2", **SUPPORTS})]
                            + [(n, SUPPORTS) for n in ["arm_R", "arm_L", "sled_R", "sled_L"] + CLIPS]),
]
PROJECT = OUT / "bambu" / "eye_arm_led_spike.3mf"


def flat(kind: str, name: str) -> dict:
    d = json.loads((SYSTEM / kind / f"{name}.json").read_text())
    if d.get("inherits"):
        base = flat(kind, d["inherits"])
        base.update({k: v for k, v in d.items() if k != "inherits"})
        d = base
    return d


def preset(kind: str, name: str, tmp: Path, **changes) -> Path:
    d = flat(kind, name)
    d.pop("inherits", None)
    d.update(name=name, **{"from": "system"}, **changes)
    path = tmp / f"{kind}_{len(list(tmp.iterdir()))}.json"
    path.write_text(json.dumps(d, indent=1))
    return path


def main():
    (OUT / "bambu").mkdir(parents=True, exist_ok=True)
    plates, project = PLATES, PROJECT
    args = sys.argv[1:]
    only = [n for a in args for n in SETS.get(a, [a])]
    if only:                                              # a reprint: just these parts, centred, same settings
        parts = [(n, pp) for _, ps in PLATES for n, pp in ps if Path(n).name in only or Path(n).name.split("#")[0] in only]
        plates = [("Reprint", parts)]
        project = OUT / "bambu" / f"reprint_{'_'.join(args)}.3mf"
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        machine, filament = preset("machine", MACHINE, tmp), preset("filament", FILAMENT, tmp)
        proc = preset("process", PROCESS, tmp, **BED)
        shelf = dict(x=25.0, y=35.0, row=0.0)
        def part(name, pp):
            m = trimesh.load(OUT / f"{name.split('#')[0]}.stl")   # moved so its lower-left corner sits at LAYOUT[name]
            if only and len(parts) == 1:
                m.apply_translation(np.array([128.0, 128.0, 0.0]) - np.append(m.bounds.mean(axis=0)[:2], m.bounds[0][2]))
            elif only:                                    # several parts: rows left to right, 10 mm apart
                w, h = m.extents[:2]
                if shelf["x"] + w > 245:
                    shelf.update(x=25.0, y=shelf["y"] + shelf["row"] + 10, row=0.0)
                m.apply_translation(np.array([shelf["x"], shelf["y"], 0.0]) - m.bounds[0])
                shelf["x"] += w + 10; shelf["row"] = max(shelf["row"], h)
            else:
                x, y = LAYOUT[name]
                m.apply_translation(np.array([x, y, 0.0]) - m.bounds[0])
            path = tmp / f"{Path(name).name.replace('#', '_')}.stl"
            m.export(path)
            return {"path": str(path), "count": 1, "filaments": [1], "assemble_index": [-1],
                    "pos_x": [0], "pos_y": [0], "pos_z": [0], "print_params": pp}
        spec = [{"plate_name": name, "need_arrange": False, "plate_params": {}, "objects": [part(n, pp) for n, pp in parts]}
                  for name, parts in plates]
        (tmp / "plates.json").write_text(json.dumps({"plates": spec}, indent=1))
        cmd = [str(STUDIO), "--load-settings", f"{machine};{proc}", "--load-filaments", str(filament),
               "--load-assemble-list", str(tmp / "plates.json"), "--export-3mf", str(project.resolve())]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-2000:], file=sys.stderr)
            sys.exit(f"failed, exit {r.returncode}")
        for i, (name, parts) in enumerate(plates):
            print(f"plate {i + 1}: {name}, {len(parts)} parts")
        print(f"Wrote {project}")


if __name__ == "__main__":
    main()
