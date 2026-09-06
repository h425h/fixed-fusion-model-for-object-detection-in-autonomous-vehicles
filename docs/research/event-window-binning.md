# Research note: event window Δ and time-binning

**Status:** proposal for discussion, not adopted. Owner: William Colman.

## Question

We render each RGB frame's event data from a single causal window `[t − Δ, t]`
with **Δ = 50 ms** (one 20 fps frame interval). At 50 ms the event histograms
look very noisy — moving edges smear into thick bands and objects are hard to
pick out. Should we split the 50 ms into **N bins of (50/N) ms** instead of
accumulating it all into one image?

## What was tested

`scripts/compare_event_representations.py` renders one frame two ways, using the
same red/blue polarity style as `src/verify_annotations.py`:

- **A** — the whole 50 ms as one histogram
- **B** — the same 50 ms as 5 × 10 ms bins (oldest → newest)

Run on `interlaken_00_c` (local DSEC data, not in the repo). Example, frame 180:

![50 ms window vs 5 x 10 ms bins](event-window-binning.png)

| | events on the frame |
|---|---|
| one 50 ms window | ~606 k |
| per 10 ms bin | ~120 k each |

## Finding

- **One 50 ms window:** ego-motion drags every textured edge (trees, barriers,
  road markings) across many pixels in 50 ms, so they pile up into solid
  red/blue. In frame 180 the two labelled cars are nearly indistinguishable
  from the background.
- **5 × 10 ms bins:** each slice is ~1/5 the event count, edges stay thin, scene
  structure is readable, and a moving object sits in a slightly different place
  in each bin — the model also gets a **motion/trajectory cue**, not just "an
  edge happened somewhere in the last 50 ms".

Same total data, same Δ — binning just keeps the time axis instead of flattening
it. Time-binned event tensors (voxel grids / stacked bins) are the common
representation in the event-camera detection literature; the ideal N varies by
paper but the direction is consistent
([arXiv:2212.05598](https://arxiv.org/abs/2212.05598)).

## Cost / trade-off

- Changes the event branch input from `[2, H, W]` to `[2N, H, W]` (or a voxel
  grid) — a real change to the event-only and fusion models, not free.
- Slightly more preprocessing and memory per sample.
- N is a new hyperparameter to pick (candidates: 3, 5).

## Suggested next step

Decide N alongside the event-only baseline: re-run the event-only YOLO11s
baseline with a binned tensor (N = 5) and compare mAP50 against the current
single-window number (~0.285).
