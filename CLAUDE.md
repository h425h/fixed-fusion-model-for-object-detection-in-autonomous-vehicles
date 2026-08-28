# CLAUDE.md

Guidance for Claude Code (and any AI assistant) working in this repo.

## What this is

SOFT3888_TU10_02 capstone: **Reliability-Aware RGB-Event Fusion for Robust
Traffic Object Detection under Extreme Illumination**. Research prototype, not a
deployable system. Read `README.md` for the full method; `docs/` for setup and
the dataset protocol.

## Ground rules

- **Never commit dataset files or model weights.** DSEC is ~450 GB and lives
  locally only. `dsec/`, `data/`, `datasets/`, `*.h5`, `*.pt/.pth/.ckpt`,
  `experiments/*` are git-ignored — keep it that way.
- **Don't commit to `main`.** Branch, PR, one review. See `CONTRIBUTING.md`.
- **Strip notebook outputs.** `.gitattributes` wires up `nbstripout`.
- **No local training.** All training/evaluation runs on a rented cloud GPU
  (see `docs/setup.md`); local machines are for dev, tests, and viz only.
- Reusable code goes in `src/` as `.py` modules; notebooks are exploration only.
- Every experiment needs a `configs/*.yaml` with a fixed `seed`.
- Evaluation protocol and dataset splits are frozen once baselines start — flag,
  don't silently change, anything in `src/eval/` or the split logic.
- Splits are **sequence-level**, never frame-level.

## Layout

See the "Repository Structure" table in `README.md`. In short: `src/` holds
importable `.py` code (`dataset.py`, `train.py`, and the `models/`, `corruptions/`,
`eval/`, `utils/` packages), `configs/` one YAML per experiment, `scripts/` thin
CLI entry points, `tests/` the sanity checks, `docs/` setup + dataset protocol.

## Known inconsistencies (as of week 4)

- `src/dataset.py` (the `.py` file) is older than the notebook version: it lacks
  `events_to_polarity_tensor` / `event_tensor` output and uses the older
  `get_events_in_timewindow`. Reconcile before building on it.
- Class mapping is not finalised — the notebooks use `5=bicycle,6=motorcycle,
  7=train`; `src/transforms.py` (branch) uses `5=van,7=bicycle`, no `train`.
- Detector family (YOLO11 vs YOLOX) is undecided — keep the backbone behind a
  thin interface.
- Three overlapping DSEC notebooks exist (two untracked in root +
  `src/DSEC_but_better.ipynb`); needs consolidating into `notebooks/` + `src/`.

## Commands

```bash
pip install -r requirements.txt
pytest -q
```
