# Spikes

Small throwaway prints. Each one answers one or two questions. Once a question is answered,
decide whether to keep the geometry for the next frame, redo it, or drop it.

## Eye-camera arm and rim LEDs (2026-11-17)

`eye_arm_led_spike.py` builds, on the combined front (`hardware/frame/out/front.stl`):
a socket for a slide-in camera arm under each lens opening, the arms, a camera sled that slides along an arc slot on each arm,
three LED clips per eye that hook onto the rim, and a slide-in mount for the scene camera on the
front of the bridge. The top of the frame is a flat bar, 5 mm tall from end to end. The tops of the lens
openings are straightened to match.

The rim round each lens opening is one even band, 3 mm wide and 3 mm deep, with square edges. The lens
openings go straight through (the Ericsko lens groove left a lip on the front). That way an LED clip fits
the rim wherever you put it.

The first version hung the camera under the glasses, looking up from below the rim. It sat too close to
the face, so it was dropped the same day. The camera now sits in front of the frame.

On 2026-11-18 the toothed tilt joint was dropped. The first print put the camera 24 mm from the eye at 48°,
which was too close for the lens's real field of view (57° × 37°, measured with a ruler; the "140°" on the
listing is for a bigger sensor). `camera_view_spike.py` puts the frame on a 3D scan of the wearer's face and
renders what the camera would see from different spots (`out/camera_views.png`, `out/mockup.png`,
`out/mockup_sweep.png`). The camera now sits 37 mm from the eye. The same day the fixed angle became an arc
slot, so the camera can be set anywhere from 15° to 45° below straight ahead without reprinting.
`coverage_diagram.py` (`out/coverage.png`) checks that the whole pupil stays in the image at 15°, 30° and 45°.

### Questions

1. Does the slide-in arm hold the camera still? The bent wire let the right camera
   drift up on 2026-11-07.
2. With the lens resting on the lower rim and looking in through the lens opening, is the eye in the
   middle of the image?
3. Do three diffused LEDs in the rim light the eye evenly, without the cheek hot spots and the glint on the pupil?

### Layout

- Camera: modelled from InnoMaker's own STEP file (`hardware/vendor/innomaker/U20CAM-9281.stp`, from
  github.com/INNO-MAKER/U20CAM-9281M). The lens tip is 37 mm from the cornea, 30° below straight ahead
  and directly below the pupil, about 19 mm in front of the frame (`CAM_DIST`, `CAM_BELOW`, `CAM_OUT`).
  The slot lets it move from 15° to 45° (`SWEEP`). At 37 mm the 57° × 37° view covers about 40 × 25 mm round
  the eye. The top of the board sits this far below your straight-ahead gaze: 0° at 15°, 12° at 30°, 24° at 45°.
  So at 15° the board is right at eye level. The board is turned so the connector is on its top edge, near the rim. The image comes
  out upside down, so set `flip: true` for both eye cameras in `config/local.yaml` once these mounts are on.
  `flip` turns each frame 180° as it's grabbed, before recording and pupil detection.
- Pupil: 35 mm from the frame centre (IPD 70), 3.6 mm above the frame's centre line and 10.8 mm behind
  its back face. All three come from a face scan with the frame sat on it. Change them if yours differ.
  With the arm setting the distance, the nose spacer isn't needed.
- LED clips: two designs, and the same print works on either eye. In each one the LED leans a fixed angle
  into the lens opening, square to the rim. So it points at the pupil from the spot where the rim faces
  the pupil, and drifts off as you slide it away from there.

  | Clip | LED leans | Where it fits | Where it aims best |
  |---|---|---|---|
  | top | 62°, housing out over the top bar | top bar, x 30 to 58 | x 34 (3° off the pupil); ±4 mm along the bar is about 20° off |
  | side | 72°, housing over the opening | outer side, y -2 to 1; upper nasal corner | outer side at y -1 (5° off); nasal corner 16° off |

  One design for everything didn't work. On the top bar the side clip's LED ends up 7 mm from the
  cornea, in the lashes, so the top clip carries its housing out over the bar instead. Its LED tip ends
  2 mm inside the opening's edge. The side clip can't do the same, because the camera-arm socket block
  (below y -3) and the end piece (above y 4) sit right behind the outer side. Those two leave only a
  short flat stretch there for any clip. The lower rim is cut off on the printed front.
- Default LEDs, measured from the camera's lens tip:

  | LED | Clip and spot | Off the camera axis | To the pupil |
  |---|---|---|---|
  | 1 | top, x 34 | 11.1 mm | 11.1 mm |
  | 2 | side, outer side at y -1 | 18.9 mm | 19.9 mm |
  | 3 | side, upper nasal corner | 17.3 mm | 17.5 mm |

  All three are over the 10 mm limit for red-eye. The top LED is closest to the eye, so at the same
  current it lights the eye about three times as much as the side ones. The top clip's edge shows at the
  top of the camera's view. To try other spots, change `LED_XY`, rerun the script and read the rim sweep:
  it drops each clip every 4 mm round the rim and prints whether it fits and how far its beam is off the pupil.
- Scene camera: on the front of the bridge, lens level with the middle of the top bar, looking straight
  ahead. The board stands about 14 mm above the bar and hangs over the top of the nose gap. The connector
  is on the top edge.
- Sockets: 2 mm further out and 4 mm lower than the first draft, where the top pocket broke into the lens
  opening. The thinnest wall to the lens opening is now 2.9 mm. A strip as thick as the plate (3 mm)
  joins the top of each socket to the end piece.

### How the parts connect

- Arm to frame: a socket block under the outer bottom corner of each lens opening has a slot open to
  the front, with a wide pocket at the top, a dovetail below it, and a stop at the bottom. Push the arm's
  tongue into the pocket from the front, then let it slide 12 mm down onto the stop. The camera's weight
  keeps it seated, and the dovetail stops it pulling forward or twisting. To lock it, an M3 × 10 screw
  goes in from the front, down a 6 mm tunnel in the arm, through the tongue, and cuts its own thread in the
  socket. Without the screw, a hard bump upward could lift the arm into the
  pocket and let it fall out the front.
- Camera to arm: an arc slot. The arm carries a side plate on the ear side with a slot cut as an arc
  60 mm round the pupil. A wing on the sled sits against that plate. Two M2.5 × 8 screws go through the
  slot from the ear side, through the wing, into M2.5 nuts sunk in hex pockets on the wing's inner face.
  Self-tapping into the plastic would wear out after a few adjustments; the nuts don't. Loosen the screws,
  slide the sled along the slot, and tighten. Ticks beside the slot mark every 5° from 15 to 45, long ones
  at 15, 30 and 45. Read the angle at the centre of the upper screw's head. The arc is centred on the pupil, so the camera stays 37 mm away and keeps pointing at the pupil at
  every angle. That only holds if the pupil really is where the script thinks (`IPD`, `PUPIL_Y`, `EYE_RELIEF`).
  The camera, sled and their view clear the frame, arm, clips and eye at every 5° from 15 to 45.

- LED clip to rim: the clip hooks over the inner edge of the rim band, with a lip on the front, a spine
  along the edge and a lip on the back. Slide it onto the rim from the lens opening. A small ridge on each
  lip grips the rim. The housing stands on the back lip on a web, leaning into the opening. The spine is curved
  so the clip sits on any stretch of rim that's at least as round as a 12 mm radius.
- Scene camera to bridge: a dovetail slot is cut into the front of the bridge. It's open at the top, with
  a stop 1 mm above the nose gap. A block on the back of the bridge gives it depth. The block stays off the rim band, apart from a boss round the lock screw. The tongue on the back
  of the scene sled drops in from above, so gravity keeps it seated. The sled has no standoffs: the board sits
  straight on its 4 mm plate, with a notch for the connector. An ear on the right of the sled sits on
  the bar beside the board, and an M3 × 10 screw through the ear cuts its own thread in the block.
- Cables: each camera's connector is left open by a notch in its sled. The plug goes in from behind the
  board, square to it. On every camera that is now the top edge of the board. Nothing on the frame, the
  arms or the sleds blocks any of the three paths.

- Temple hinge: the Ericsko knuckle on the front had 1.1 mm of wall round a 1.75 mm filament-pin hole, and an M2
  screw split it. The knuckle now has an M2 self-tapping hole (1.8 mm) with a 1.5 mm ring, the most the temple's
  fork allows as it folds, and a solid web on the side facing the lens, which also carries the ring when it
  prints. The screw threads only into this knuckle. Drill the temple's two fork holes out to 2.0 mm by hand so
  it passes through them without cutting, or the temple splits instead.

Hardware: 1 × M3 × 10 lock screw, 2 × M2.5 × 8 slot screws and 2 × M2.5 nuts per eye and 1 more for the scene camera (no nuts), 4 × M2.5 × 6
self-tapping screws per eye camera and 4 × M2.5 × 4 for the scene camera (a 6 mm screw would poke out the
back of its plate). 2 × M2 × 10 self-tapping screws for the temple hinges.

### Print

Every file is exported the way it should sit on the bed, so don't rotate anything in the slicer.
`print_check.py` tries each orientation and reports supports, thin walls and where the teeth face.
Settings are for the Bambu P1S with a 0.4 mm nozzle.

`bambu_plates.py` puts every part on one plate in a Bambu Studio project, `out/bambu/eye_arm_led_spike.3mf`,
set to the P1S 0.4 nozzle, Bambu PETG Basic and the Textured PEI plate. Bambu's own arrange won't fit it all
on one plate, so the script places each part itself (`LAYOUT`). The process is 0.12 mm Fine; the 0.2 mm
layers and the supports are set on each part, so they show in the part list rather than as a changed preset.
The arms, sleds and LED clips on their own, for a reprint onto an already printed front, are in
`out/bambu/reprint_arms_sleds_clips.3mf`. The eight LED clips alone (four top, four side: a top and two sides
per eye, plus spares) are in `out/bambu/reprint_led_clips.3mf`, about 34 min and 3 g.

| Parts | Layer | Supports |
|---|---|---|
| front (front face down), both temples (outer face down) | 0.2 mm | None on the front: the roofs of the dovetail slots are 7 mm bridges. Tree supports under the temples' ear bends, touching the plate only. |
| scene sled, flat on its front face | 0.12 mm | None |
| arms (slot plate's inner face down), sleds (plate back down), eight LED clips (on their front face) | 0.12 mm | Tree, touching the plate only |

The arm prints on the inner face of its slot plate (about 1.4 cm³ of support; the other faces needed 5–13).
The sled prints flat on the back of its plate and needs almost no support (0.07 cm³). Try the tongue in the socket first and sand it if
it binds. The LED clips stand on their front face so the bore prints
round, which matters for the press fit. That costs 0.1 (top) to 0.3 cm³ (side) of support each.

The slots where the arm and scene sled slide in have a 0.4 mm chamfer at the bed face. The first layers
squash out slightly, and without the chamfer that would narrow the slot mouth and the tongue would bind.

PETG, as for the frame. The temples are unchanged from `hardware/frame/out/` and print on plate 2. `worn/` has every part in the worn position plus
`joints.json` (camera transforms, camera angle and distance, LED clip positions) for loading into Fusion.

### Assemble

- Camera to the sled: 4 × M2.5 × 6 mm self-tapping screws into the standoffs, connector at the
  notch. The board's holes are 3.0 mm, too small for M3.
- Nuts into the sled: press an M2.5 nut into each hex pocket on the wing's inner face before the camera goes on.
  The board covers the pockets afterwards. If a nut is loose, a dab of glue holds it until the screw pulls it in.
- Sled to the arm: 2 × M2.5 × 8 from the ear side through the slot and the wing into the nuts. Start on the
  long 30° tick. Loosen, slide, tighten to change it.
- Arm into the socket, then the M3 × 10 lock screw. Drive each screw in once before assembly to cut the thread.
- LEDs: press each LED into its clip from the back of the housing, before the clip goes on the rim. The
  housing is a short 2.6 mm collar round the back half of the LED. The back of the bore has a chamfer to
  start it, then the bore narrows from 3.15 to 2.95 mm toward the front, so friction holds the LED. Push
  until the flange sits on the back face of the housing; the flange is wider than the bore, so it can't go
  further. The dome sticks out the front. If it's too tight, run a 3 mm drill through by hand. If it's loose, add a
  drop of glue. The legs come straight out the back, through the channel in the web, to the back lip. Bend
  them sideways there and solder the wires. Then slide the clip onto the rim from the lens opening. To diffuse, lightly sand the LED dome or
  wrap it in a turn of PTFE tape. The housings reach 4.5 to 5 mm behind the frame, toward the eye.
- Wiring: one string of three LEDs per eye, both strings on one 9 V battery and joined only at the snap.
  Each string is 9 V + → 500 Ω (two 1 kΩ in parallel, or 470 Ω) → LED long leg, short leg → next LED's
  long leg … → last short leg → 9 V −. That's about 10 mA per LED on a fresh battery, falling to about 7 mA
  near flat. Use stranded wire, and test each string before the final solder.
- Tape or zip-tie the USB cable to the arm, so a tug pulls on the frame, not the camera.

### Test

Run from Terminal.app:

```bash
eyetrack dashboard
```

1. Hold: shake your head, nod and tug the cable. Pass if the eye doesn't move in the image.
2. Framing: look straight ahead. Pass if the pupil is near the image centre and both eye corners are in view.
   Then try 15°, 30° and 45° and note which gives the roundest pupil without the board in your view.
3. Light: pass if the pupil is the darkest blob, there are no saturated patches on the cheek or lid,
   no glint on the pupil when looking straight, and the eye area has no dark edges.

Then record a normal validate session and compare it with `data/20261107_153411_validate_2eyes`.

### Results

Not printed yet.
