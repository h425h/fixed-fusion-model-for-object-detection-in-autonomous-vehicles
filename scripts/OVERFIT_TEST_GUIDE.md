# DSEC overfit sanity check

Purpose: before spending real training time, confirm that (a) bounding box
labels are actually aligned with their images, (b) a tiny, reproducible
subset can be exported in YOLO11 format, and (c) YOLO11 can memorize that
subset to near-perfect accuracy. If step (c) fails, it means the labels
are wrong, not that the model needs more epochs - see
`train_overfit_ultralytics.py`'s note on why.

This file lives in `scripts/`, alongside the three scripts it documents
(`build_overfit_subset.py`, `verify_overlays.py`, `train_overfit_ultralytics.py`)
- they are standalone tools, not part of the `src/` package (`dataset.py`,
`train.py`, `DSEC_but_better.ipynb`).

`scripts/train_overfit_pytorch.py` is a separate, independent overfit check
built on a hand-rolled PyTorch loop instead of `YOLO.train()` - it does not
consume this pipeline's exported subset and isn't part of the steps below.

## Your local DSEC dataset path is NOT the same as your teammates'

Nobody's 450GB DSEC download lives inside this repo, and it never should -
every command below takes the dataset location as a command-line argument
(`--data_dir` / `--out_dir` / `--data`), never a hardcoded path. Before
running anything, know where **your own machine's** copy of the dataset
is and substitute it everywhere you see `<data_dir>` below. Nothing in
this repo needs to match anyone else's path.

## Expected DSEC directory layout

`<data_dir>` should point at the folder containing `train/` (and `test/`
if you have one):

```
<data_dir>/
  train/
    <sequence_name>/                       # e.g. zurich_city_00_a
      images/
        timestamps.txt
        left/
          distorted/*.png                  # what tracks.npy is annotated against
          rectified/*.png                  # NOT used by these scripts
      events/left/events.h5                # NOT used by these scripts
      object_detections/left/tracks.npy    # dtype: t, x, y, w, h, class_id, class_confidence, track_id
      calibration/...                      # NOT used by these scripts
```

`x, y, w, h` in `tracks.npy` are top-left pixel coordinates in the
**distorted** (640x480) image - confirmed by drawing real box coordinates
on a real frame, not assumed.

## What each file is for

| File | Location | What it is | Used by the overfit check? |
|---|---|---|---|
| `dataset.py` | `src/` | Team's `DSECDetection` / `DSECSequence` classes - full pipeline: image + event-window + tracks per sample. Needs `torch`, `h5py`, `hdf5plugin`. | No - see below |
| `train.py` | `src/` | Generic training-loop skeleton (`model = None`, `optimizer = None`, `train_loader = None`). Not wired to any dataset or model yet. | No |
| `build_overfit_subset.py` | `scripts/` | Steps 1-3: picks a seeded random subset of frames across all sequences, converts `tracks.npy` boxes to YOLO format, writes an Ultralytics-ready `images/`, `labels/`, `data.yaml` | **Yes - run this first** |
| `verify_overlays.py` | `scripts/` | Step 4: draws the labels that actually landed on disk back onto their images, for a seeded sample of 20, so you can eyeball correctness | **Yes - run second** |
| `train_overfit_ultralytics.py` | `scripts/` | Step 5: trains YOLO11n on the tiny subset with cross-image augmentation disabled, to confirm it can memorize it | **Yes - run third** |

`build_overfit_subset.py` and `verify_overlays.py` deliberately do **not**
import `dataset.py` - this task only needs RGB images + `tracks.npy`, not
events, so they re-implement just the frame-to-track-index lookup
(`np.searchsorted` on `tracks["t"]` against frame timestamps - the same
computation as `dataset.py`'s `frame_to_track_slices`) using only `numpy`
and `opencv-python`. That means anyone on the team can run the sanity
check without installing `torch`/`h5py`/`hdf5plugin` first.

## How to run it, in order

### 0. One-time environment setup

```bash
python3 -m pip install numpy opencv-python        # for build_overfit_subset.py / verify_overlays.py
python3 -m pip install ultralytics                # for train_overfit_ultralytics.py (pulls in torch)
```
Use `python3 -m pip install ...`, not bare `pip install ...`. If you have
multiple Python installs (conda + a venv + system Python, common on Mac),
`pip` and `python3` can silently point at different installs - a package
shows "already satisfied" while `python3 yourscript.py` still can't find
it. `python3 -m pip` guarantees the install goes into whatever `python3`
will actually run. If something still won't import, check these agree:
```bash
python3 -c "import sys; print(sys.executable)"
python3 -m pip show opencv-python   # compare its Location: to the path above
```

### 1-3. Build the tiny subset

Run from anywhere - these two scripts don't care about your current
directory, only about the paths you pass them:

```bash
python3 scripts/build_overfit_subset.py \
  --data_dir "<data_dir>" \
  --split train \
  --n_subset 200 \
  --seed 42 \
  --out_dir "<data_dir>/overfit_subset"
```

Produces, next to your dataset (NOT inside this repo):
```
overfit_subset/
  images/train/<sequence>_<frame_idx>.png
  labels/train/<sequence>_<frame_idx>.txt   # "class cx cy w h", normalized 0-1
  data.yaml                                  # absolute path baked in - see note below
  manifest.json                              # seed, every selected frame, box drop counts
```

Same `--seed` always produces the same subset (the script asserts this
itself on every run). Console output reports how many boxes were dropped
as degenerate after clipping to image bounds, and the per-class histogram
of what's in the subset - check `manifest.json` if that number looks high,
it lists every selected frame with its own drop count so you can see if
drops cluster on one sequence.

**`data.yaml`'s class names are placeholders** (`class_0`, `class_1`, ...)
because the DSEC-Detection class list isn't finalized on this project yet.
Edit the `names:` block once it is - don't guess it into the script.

**`data.yaml`'s `path:` is an absolute path**, specific to whoever
generated it. Ultralytics resolves a relative `path:` against your
terminal's current directory when you launch training, not against the
yaml file's own folder - that surprised us once already. Practical
consequence: **don't commit or share `overfit_subset/data.yaml` between
machines.** Each teammate runs `build_overfit_subset.py` themselves with
their own `--data_dir`/`--out_dir`, and gets a correct `data.yaml` for
their machine, in seconds - regenerating is free, copying the file isn't.

### 4. Verify the exported labels visually

```bash
python3 scripts/verify_overlays.py \
  --subset_dir "<data_dir>/overfit_subset" \
  --n 20 \
  --seed 7
```

Writes 20 overlay PNGs to `overfit_subset/overlays/`, drawn from the
`.txt` label files that actually landed on disk (not the original
`tracks.npy` - this is what YOLO11 will actually train on). Open all 20,
prioritize the ones with the most boxes (dense scenes are where a
box-to-class mismatch or overlap bug would actually show up) - a frame
with one box barely tests anything.

### 5. Actual overfit training run

```bash
python3 scripts/train_overfit_ultralytics.py --data "<data_dir>/overfit_subset/data.yaml"
```

Trains YOLO11n for 150 epochs on the 200-image subset with mosaic, mixup,
flips, HSV jitter, and geometric augmentation all turned off - on a fixed
tiny set with nothing fighting memorization, a healthy label set should
converge to near-zero loss and mAP50 near 1.0. If it plateaus instead,
that's evidence of a labels problem, not "needs more epochs."

`--model`/`--project` default to writing the downloaded weights
(`yolo11n.pt`) and training output (`training_runs/`) **next to your
dataset**, one level up from `overfit_subset/` - not into your current
directory. That's deliberate: it means running this script from inside
`scripts/` never dumps a weights file or a `runs/` folder into your git
working tree, regardless of where your terminal happened to be.

Results land in `<data_dir>/training_runs/overfit_check/`:
- `results.png` / `results.csv` - loss and mAP curves per epoch
- `val_batch0_pred.jpg` - the *model's own* predicted boxes, a second
  independent visual check alongside step 4's ground-truth overlays

Training is CPU-only unless your `torch` build has GPU/MPS support - on
an Apple Silicon Mac CPU, expect roughly 45-60s per epoch for this setup,
so budget over an hour for the full 150. `patience=0` disables
Ultralytics' own early stopping (we want it to keep grinding), but
checkpoints save every epoch, so it's safe to `Ctrl+C` once `mAP50` climbs
into the 0.9+ range and flattens - you don't have to watch it finish.
