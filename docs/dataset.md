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

## Class mapping

**Not yet finalised by the team — confirm before training baselines.** Two
versions are currently in the repo:

```
notebooks / DSEC-Detection labels :  0 pedestrian 1 rider 2 car 3 bus
                                     4 truck 5 bicycle 6 motorcycle 7 train
src/transforms.py (feat/...)      :  0 pedestrian 1 rider 2 car 3 bus
                                     4 truck 5 van 6 motorcycle 7 bicycle
```

`src/transforms.py` also defines an optional 3-class reduction
(car / pedestrian-two-wheeler / large-vehicle). Pick one mapping, put it in one
place, and have everything import it.

## Storing your own subset

Want a bigger/smaller working set? Keep it under `dsec/` (ignored) or point
`data_dir` at any local path. Don't add per-person data folders to `.gitignore` —
`dsec/`, `data/`, and `datasets/` already cover it.

## Model artefacts

`save_event_tensor()` / `save_model_artifact()` write `.pt` files — those and the
`out/`, `runs/`, `experiments/` dirs are ignored. Save results you want to keep by
committing a small metrics file or a table, not the raw tensors.
