GitHub Pages - https://pages.github.sydney.edu.au/hmis0374/SOFT3888_T10_02/

# Failure-Aware RGB–Event Fusion for Robust Traffic Object Detection

**Lightweight Reliability-Guided Fusion under Modality Degradation**

Undergraduate Capstone Project A — 12-week semester project studying whether a lightweight, reliability-guided scalar fusion rule is more robust than fixed fusion when RGB or event input is degraded.

---

## Overview

RGB cameras provide dense appearance information; event cameras capture rapid brightness changes and retain useful motion and edge cues when image quality deteriorates. This project builds an RGB–event traffic-object detection pipeline and investigates whether a simple, learned or rule-based **reliability gate** can adjust the contribution of each modality more robustly than fixed fusion (addition, averaging, or concatenation).

**Task:** 2D traffic object detection
**Inputs (train & inference):** RGB frames + event-camera data
**Primary dataset:** DSEC-Detection

### Research Questions

1. How do RGB-only, event-only, and fixed-fusion detectors behave under clean input, degraded RGB input, and degraded event input?
2. Can simple RGB and event quality statistics indicate which modality should receive more weight?
3. Does a scalar reliability-guided gate reduce performance degradation relative to fixed fusion, without adding substantial inference cost?

---

## Project Scope

- One primary dataset protocol: DSEC-Detection
- One detector family, one model size
- One input resolution : 640 x 480
- One event representation: two-channel positive/negative event histogram
- One causal event window `[t − Δ, t]` per RGB frame (no future events); Δ = 50 ms
  (one 20 fps frame interval). Time-binning the window is under evaluation —
  see [docs/research/event-window-binning.md](docs/research/event-window-binning.md)
- Fixed sequence-level train / validation / test splits (80.44 / 19.56, manual)

**Out of scope:** multiple backbones, multiple datasets, spatial reliability maps, additional sensor modalities (LiDAR/IMU), spiking neural networks, real-vehicle deployment, hardware implementation.

---

## Method: Reliability-Guided Scalar Fusion

Given aligned RGB and event feature maps `F_r` and `F_e`, features are combined with a single scalar weight:

```
F_fused = α · F_r + (1 − α) · F_e        where α ∈ [0, 1]
```

`α` is estimated from lightweight quality indicators only:

- **RGB:** mean brightness, saturated-pixel ratio, global contrast
- **Event:** event density, positive/negative polarity balance

Two versions are implemented:

1. **Deterministic rule** — `α` computed from normalised quality scores (required baseline for the method).
2. **Learned gate** (if stable) — a small one-hidden-layer MLP: `α = σ(g([q_r, q_e]))`, trained jointly with the detector's standard detection loss.

---

## Baselines

| Baseline | Description |
|---|---|
| RGB-only | Selected detector trained on RGB frames only |
| Event-only | Same detector family adapted to the two-channel event histogram |
| Fixed-fusion | RGB and event features combined via fixed addition, averaging, or concatenation |

All baselines share the same split, resolution, class mapping, training budget, and evaluation code.

---

## Controlled Modality Degradation

A small, fixed corruption set (≤2 severity levels each), applied *after* the data split is fixed, with saved parameters and deterministic seeds:

- **RGB:** gamma darkening + (over-exposure **or** contrast reduction)
- **Event:** event dropout + (background-activity noise **or** missing event window)

A joint RGB + event degradation experiment may be added after single-modality tests are complete.

---

## Evaluation

**Required comparisons:** RGB-only vs. event-only vs. fixed-fusion vs. deterministic reliability-guided fusion vs. learned scalar fusion (if stable), across clean input and each corruption condition.

**Metrics:**
- mAP@0.5, mAP@0.5:0.95 (where supported)
- Recall, per-class AP
- Robustness drop: `Δ_robust = mAP_clean − mAP_degraded`
- Parameter count, inference latency, FPS

**Ablations:**
1. Fixed fusion vs. deterministic weighting vs. learned weighting
2. RGB indicators only vs. event indicators only vs. both
3. With vs. without corruption augmentation (final method)

---

## Repository Structure

```
.
├── src/                     Project code
│   ├── dataset.py             DSEC loader (DSECDetection / DSECSequence)
│   ├── transforms.py          Annotation transforms + 8-class mapping
│   ├── train.py               Training entry point
│   ├── evaluator.py           COCO mAP evaluation harness
│   ├── build_overfit_subset.py, verify_overlays.py, train_overfit.py
│   │                          Overfit sanity check — see src/OVERFIT_TEST_GUIDE.md
│   ├── verify_annotations.py   RGB + event overlay visual check
│   └── DSEC_but_better.ipynb   Exploration notebook
├── scripts/                 Standalone tools (compare_event_representations.py)
├── tests/                   pytest — loader smoke test (skips without data)
├── docs/                    setup.md, dataset.md, research/
├── meeting-minutes/, scope-statement/, group-contract/, xp-summary/   Unit admin
├── CONTRIBUTING.md          Collaboration workflow — read before your first push
└── requirements.txt
```

The dataset (`dsec/`) is **not** in the repo — each member keeps a local copy.
See [docs/dataset.md](docs/dataset.md).

---

## Getting Started

```bash
git clone git@github.sydney.edu.au:hmis0374/SOFT3888_T10_02.git
cd SOFT3888_T10_02

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                            # loader tests skip if no local dataset
```

This local install is for **development only** — writing code, tests,
visualisations. **All model training and evaluation runs on a rented cloud GPU**
(our machines can't handle the dataset); see [docs/setup.md](docs/setup.md).

- Full setup (CUDA, cloud GPU): [docs/setup.md](docs/setup.md)
- Dataset layout: [docs/dataset.md](docs/dataset.md)
- How we collaborate (branches, PRs, one-editor-per-file): [CONTRIBUTING.md](CONTRIBUTING.md)

---

## Roadmap

| Week | Focus | Status |
|---|---|---|
| 1 | Scope confirmation, repo/environment setup, literature review | done |
| 2 | Freeze dataset protocol, splits, resolution, event window, detector family | done |
| 3 | Event histograms, annotation transforms, eval code, overfit test | done |
| 4 | Train RGB-only and event-only baselines | done — RGB mAP50 ≈ 0.54, event ≈ 0.29 (YOLO11s, 10 epochs) |
| 5 | Implement and train fixed-fusion baseline | done |
| 6 | Implement corruptions + deterministic reliability gate | done |
| 7 | Learned gate experiment (or refine deterministic rule) | done |
| 8 | Freeze final method and experiment settings | done |
| 9 | Full clean + degraded evaluation | done |
| 10 | Ablations and failure-case analysis | done |
| 11 | Code consolidation, draft final report | done |
| 12 | Final report, slides, demo | done |

Key settled decisions: detector **YOLO11s**; input **640×480**; event window
**Δ = 50 ms** (binning under evaluation); classes = official DSEC 8
(`train` unused — 0 instances); split **manual, sequence-level, 80.44/19.56**;
training on a **GPUHub RTX 4090** (rclone the dataset from Google Drive).

---

## Team

| Name | Role / Responsibility |
|---|---|
|Tristan Mc Donell|Programmer/Manager|
|Harry Pham|Programmer|
|Kalen Kennedy|Tracker|
|Hyeeun Louise Jeong|Tracker|
|William Colman|Customer Liaison|
|Anubhav Dutta|Tester|
|Tengis Buyanbaatar|Programmer|
|Harsh Mishra|Customer Liaison|
|Samir Sungkar|Tester|

| Week | Tracker [1+] | Manager [1] | Customer Liaison [1] | Programmer [shared role] | Tester [2+] | Doomsayer [shared role] |
|---|---|---|---|---|---|---|
| 2 | Kalen, Samir | Tristan | Will | Everyone | Harry, Tristan | Everyone |
| 3 | Harry | Samir | Tengis | Everyone | Kalen, Tristan | Everyone |
| 4 | Harsh | Tristan | Louise | Everyone | Tengis, Anubhav | Everyone |
| 5 | Louise, Harry | Tengis | Harsh | Everyone | Samir, Anubhav | Everyone |
| 6 | Louise | Anubhav | Harsh | Everyone<br>Main: Harry, Tristan, Tengis | Tengis, Anubhav | Everyone |
| 7 | Louise | Anubhav | Harsh | Everyone<br>Main: Harry, Tristan, Tengis | Tengis, Anubhav | Everyone |
| 8 | Louise | Anubhav | Harsh | Everyone<br>Main: Harry, Tristan, Tengis | Tengis, Anubhav | Everyone |
| **Midsem** | | | | | | Everyone |
| 9 | Kalen | Tristan | Will | Everyone<br>Main: Harry, Tristan, Tengis | Louise | Everyone |
| 10 | Kalen | Tengis | Will | Everyone<br>Main: Harry, Tristan, Tengis | Louise | Everyone |
| 11 | Tristan | Kalen | Will | Everyone<br>Main: Harry, Tristan, Tengis | Harry | Everyone |
| 12 | Harry | Tristan | Samir | Everyone<br>Main: Harry, Tristan, Tengis | Samir | Everyone |
| 13 | Harry | Tristan | Samir | Everyone<br>Main: Harry, Tristan, Tengis | Samir | Everyone |

## References
(add or remove references as we go)

1. A. Tomy, A. Paigwar, K. S. Mann, A. Renzaglia, and C. Laugier, "Fusing Event-based and RGB Camera for Robust Object Detection in Adverse Conditions," *ICRA*, 2022.
2. Z. Liu, N. Yang, Y. Wang, Y. Li, X. Zhao, and F.-Y. Wang, "Enhancing Traffic Object Detection in Variable Illumination With RGB-Event Fusion," *IEEE T-ITS*, 2024.
3. D. Gehrig and D. Scaramuzza, "Low-latency automotive vision with event cameras," *Nature*, 629, pp. 1034–1040, 2024.
4. Z. Liu, Y. Sun, Y. Wang, N. Yang, S. E. Li, and X. Zhao, "Beyond Conventional Vision: RGB-Event Fusion for Robust Object Detection in Dynamic Traffic Scenarios," *Communications in Transportation Research*, 5, 100202, 2025.
5. D. Gehrig and D. Scaramuzza, "DSEC-Detection: Detection Labels for the DSEC Dataset." https://dsec.ifi.uzh.ch/dsec-detection/

---

## Project Constraints

- This is a research prototype only — **not** to be presented as a deployable autonomous-driving safety system.
- Project A must remain independent of Project B: shared data splits, preprocessing utilities, corruption definitions, and evaluation scripts are permitted, but checkpoints/models must be trained independently.
