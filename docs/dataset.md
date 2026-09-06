# Dataset: local layout & setup

The DSEC / DSEC-Detection data is **~450 GB and is never committed**. Everyone
keeps their own local copy. The whole `dsec/` tree is `.gitignore`d.

You do **not** need the full dataset to work on most code — a single sequence is
enough for the loader smoke test and overfit tests.

## Where the code expects it

`src/dataset.py` (`DSECDetection`) is constructed with `data_dir="dsec"` and a
`split` of `train` or `test`. Layout:

```
dsec/
├── train/
│   ├── <sequence_name>/                e.g. zurich_city_00_a
│   │   ├── images/
│   │   │   ├── timestamps.txt
│   │   │   └── left/distorted/*.png
│   │   ├── events/
│   │   │   └── left/
│   │   │       ├── events.h5
│   │   │       └── rectify_map.h5
│   │   ├── object_detections/
│   │   │   └── left/tracks.npy
│   │   └── calibration/
│   │       └── cam_to_cam.yaml
│   └── <more sequences>/ ...
└── test/
    └── <sequence_name>/ ...
```

The loader also accepts a **single sequence placed directly** in `dsec/train/`
(i.e. `dsec/train/images/timestamps.txt` exists). Use that for quick local tests.

## Getting the data

- Source: <https://dsec.ifi.uzh.ch/dsec-detection/> and the client's shared copy.
- The client ships the pre-processed **640×480 distorted** images that already
  align with the event camera and the detection labels — use those, do not
  re-downsample the 1440×1080 rectified frames.
- Only the **left** stream is in scope. Right-camera streams and disparity maps
  are excluded.

## Class mapping (official DSEC-Detection, 8 classes)

```
0 pedestrian   1 rider   2 car   3 bus   4 truck   5 bicycle   6 motorcycle   7 train
```

Defined once in `src/transforms.py` — import it from there, don't redefine it.
Note: `train` has **0 labelled instances** across all 41 train sequences (trams
are visible but never annotated as `train`), so it contributes nothing to mAP.
Distribution is heavily car-dominated (~77% car, ~14% pedestrian, the rest ≤3%).

## Train / val split

Manual, **sequence-level** (never frame-level — adjacent frames leak),
**80.44 / 19.56** by frame count. Balanced so both sides cover the rare classes,
the day/night ratio, and empty vs dense sequences. The assignment table lives in
the team's shared sheet.

## Storing your own subset

Keep any working subset under `dsec/` (ignored) or point `data_dir` at any local
path. `dsec/`, `data/`, and `datasets/` are all git-ignored.
