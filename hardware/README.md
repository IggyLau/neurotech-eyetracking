# Hardware

Printable parts for the glasses frame, the eye camera mounts and the cable clips. Each folder has a
Python script that builds its parts, and an `out/` folder with the STL and 3MF files ready to print.

- `frame/`: the glasses front and temples (`combined_frame.py`).
- `mount/`: eye camera mounts and temple cable clips.
- `spikes/`: small test prints, each answering one or two design questions. See `spikes/README.md`.
- `concepts/`: early concept renders of other ways to wear the cameras.

## Credits

The frame front and hinge are built from "Glasses" by Ericsko
(https://www.printables.com/model/98375), licensed CC BY 4.0. The scripts reshape it: they add a camera
arm socket and LED clip rim, straighten the top bar and join new temples. The derived STL files here are
shared under the same licence.

## Not included

- STEP files. They're large and faceted (the source model is STL only). Run the scripts to regenerate them.
- The camera model. It comes from InnoMaker's STEP file
  (https://github.com/INNO-MAKER/U20CAM-9281M, `mechanical/`), which has no licence. Download it to
  `hardware/vendor/innomaker/U20CAM-9281.stp` to rebuild parts that need it.
- The face scan used to check camera positions, and renders made from it.
