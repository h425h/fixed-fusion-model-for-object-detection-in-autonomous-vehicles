# Usage Guide: Reliability-Guided RGB–Event Fusion on DSEC-Detection

This guide covers the full workflow: obtaining the dataset, setting up the environment, training the detectors, evaluating them on the test split under controlled corruptions, calibrating the reliability gate, and measuring efficiency.

The project compares four detector variants built on a YOLO model (default `yolo26s`):

| Variant | Modality | Description |
|---|---|---|
| RGB-only | `rgb` | Detector on RGB frames (3 channels) |
| Event-only | `event` | Same detector on a 2-channel positive/negative event histogram |
| Fixed fusion | `fusion` | Separate RGB and event branches fused at P3/P4/P5 as `F = α·F_rgb + (1 − α)·F_event`, with α fixed at 0.5 |
| Deterministic gate | `gated` | The fusion network with α computed per frame from five quality indicators; the gate has no learned parameters |

All experiments use 640 × 480 input. Each RGB frame is paired with the events from the preceding 50 ms (a causal window). The random seed is 3888 throughout.

**Contents**

1. [Repository layout](#1-repository-layout)
2. [Environment setup](#2-environment-setup)
3. [Dataset](#3-dataset)
4. [Training](#4-training)
5. [Evaluation on the test set](#5-evaluation-on-the-test-set)
6. [Visualising corruptions](#6-visualising-corruptions)
7. [Calibrating the gate](#7-calibrating-the-gate)
8. [Efficiency benchmark](#8-efficiency-benchmark)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Repository layout

```
.
├── src/
│   ├── train.py             Training entry point (rgb / event / fusion / gated)
│   ├── dataset.py           DSEC loader, event histogram, collate function
│   ├── models.py            Single-branch YOLO builder (rgb / event)
│   ├── fusion.py            Two-branch fusion detector with a shared head
│   ├── gating.py            Quality indicators, thresholds and alpha
│   ├── metrics.py           mAP, precision, recall and robustness drop
│   └── corruptions/         RGB and event corruptions (severity 1 and 2)
├── scripts/
│   ├── evaluate_robustness.py   Clean and corrupted evaluation
│   ├── audit_corruptions.py     Contact sheets of every corruption
│   ├── calibrate_gate.py        Fit and validate gate thresholds
│   ├── efficiency_eval/         Parameter, latency and FPS benchmark
└── requirements.txt
```

Run every command in this guide from the repository root. The directories `dsec/` and `out/`, and all `*.pt` and `*.h5` files, are excluded from version control.

---

## 2. Environment setup

**Requirements:** [conda](https://docs.conda.io/) or [mamba](https://mamba.readthedocs.io/), and Python 3.10 or newer. Training and full evaluation require an NVIDIA GPU (the reference runs used a 24 GB RTX 4090). Calibration, corruption audits and post-processing run on CPU.

Substitute `conda` for `mamba` in the commands below if you do not have mamba.

```bash
git clone git@github.sydney.edu.au:hmis0374/SOFT3888_T10_02.git
cd SOFT3888_T10_02

mamba create -n dsec-fusion python=3.12 -y
mamba activate dsec-fusion
```

Install PyTorch from conda-forge, then the remaining packages with pip:

```bash
mamba install -c conda-forge pytorch torchvision -y
pip install -r requirements.txt
```

On a machine with an NVIDIA driver, conda-forge selects the CUDA build of PyTorch automatically. On a machine without a GPU it installs the CPU build, which is sufficient for development. Verify the installation:

```bash
python -c "import torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__)"
```

On a GPU machine the second value must be `True`. `requirements.txt` pins `numpy<2` and needs an `ultralytics` release that includes the `yolo26` model definitions. The reference runs used PyTorch 2.12.1, ultralytics 8.4.178 and Python 3.12.

**Base weights.** `--model yolo26s` uses `yolo26s.pt`, which ultralytics downloads on first use. For offline machines, place the file in the repository root or pass `--weights /path/to/yolo26s.pt`.

---

## 3. Dataset

The project uses **DSEC-Detection**, which provides object labels for the DSEC driving dataset. Only the left camera is used.

- DSEC (events and calibration): <https://dsec.ifi.uzh.ch/dsec-datasets/download/>
- DSEC-Detection (labels and matching images): <https://dsec.ifi.uzh.ch/dsec-detection/>

### 3.1 Files required per sequence

| Item | Source | Location within the sequence folder |
|---|---|---|
| 640 × 480 distorted RGB frames | DSEC-Detection | `images/left/distorted/*.png`, `images/timestamps.txt` |
| Detection labels | DSEC-Detection | `object_detections/left/tracks.npy` |
| Events | DSEC | `events/left/events.h5`, `events/left/rectify_map.h5` |
| Calibration | DSEC | `calibration/cam_to_cam.yaml` |

Use the 640 × 480 distorted images distributed with DSEC-Detection. They are already aligned with the event camera and the labels; do not re-downsample the 1440 × 1080 rectified frames. Right-camera streams and disparity maps are not used. The complete dataset, including events, occupies around a hundred gigabyte.

### 3.2 Directory structure

The loader reads `<data-dir>/<split>/<sequence>/` for `split` in `train`, `val` and `test`:

```
dsec/                                  # passed as --data-dir
├── train/
│   └── zurich_city_00_a/
│       ├── images/
│       │   ├── timestamps.txt
│       │   └── left/distorted/000000.png ...
│       ├── events/left/events.h5
│       ├── events/left/rectify_map.h5
│       ├── object_detections/left/tracks.npy
│       └── calibration/cam_to_cam.yaml
├── val/
│   └── <sequence>/ ...
└── test/
    └── <sequence>/ ...
```

Assign **whole sequences** to a split, never individual frames, because adjacent frames are near-duplicates and would leak between splits. The reference experiments used 33 training, 8 validation and 13 test sequences (about 80 / 20 by frame count for train / validation). Keep the assignment fixed once chosen, and place or symlink each sequence into its split folder:

```bash
mkdir -p dsec/train dsec/val dsec/test
ln -s /path/to/downloads/zurich_city_00_a dsec/train/zurich_city_00_a    # optional: repeat per sequence
```

A single sequence in `dsec/test/` is enough to smoke-test any script in this guide.

### 3.3 Classes

The eight official DSEC-Detection classes are: `0 pedestrian`, `1 rider`, `2 car`, `3 bus`, `4 truck`, `5 bicycle`, `6 motorcycle`, `7 train`. The `train` class has no labelled instances and therefore does not contribute to mAP. Boxes whose diagonal is below 15 px after clipping to the image are discarded.

---

## 4. Training

`src/train.py` trains every variant. It uses AdamW, one epoch of linear warm-up followed by cosine decay, gradient clipping, mixed precision, and early stopping on validation mAP50-95.

| Option | Default | Description |
|---|---|---|
| `--model` | required | Model family and size, e.g. `yolo26s` |
| `--modality` | required | `rgb`, `event`, `fusion` or `gated` |
| `--data-dir` | required | Dataset root |
| `--epochs` | 50 | Maximum epochs |
| `--batch-size` | 32 | Batch size |
| `--workers` | 4 | Data-loading workers |
| `--lr` | 3.4e-5 | Peak learning rate |
| `--patience` | 15 | Validation checks without improvement before stopping; `0` or less disables |
| `--weights` | `<model>.pt` | Pretrained weights to adapt |
| `--out-dir` | `out` | Output root |
| `--resume` | none | Checkpoint to resume from |

Each run writes to `out/<model>_<modality>/`:

```
out/yolo26s_rgb/
├── metrics.csv             per-epoch loss, precision, recall, mAP50, mAP50-95 (and car/pedestrian subsets)
└── checkpoints/
    ├── best.pt             best validation mAP50-95 (use for evaluation)
    └── last.pt             latest epoch (use with --resume)
```

Set the dataset path once:

```bash
export DSEC=/path/to/dsec
```

### 4.1 Single-branch baselines

```bash
# RGB-only
python src/train.py --model yolo26s --modality rgb --data-dir $DSEC

# Event-only
python src/train.py --model yolo26s --modality event --data-dir $DSEC
```

### 4.2 Fixed fusion

An RGB branch and an event branch (each a backbone and neck) feed a shared detection head. Features are blended with α = 0.5.

```bash
python src/train.py --model yolo26s --modality fusion --data-dir $DSEC
```

### 4.3 Deterministic rule

The gate replaces the constant α with a per-frame value computed from quality indicators ([section 7](#7-calibrating-the-gate) describes the formula). It has no trainable parameters, so it can be used in three ways. All of them need a calibrated gate configuration, produced as described in section 7.

**(a) Without retraining.** Evaluate a trained fixed-fusion checkpoint with `--modality gated` ([section 5](#5-evaluation-on-the-test-set)). A fixed-fusion checkpoint loads into the gated model unchanged.

**(b) Training with the gate in the loop.** α is computed from the indicators while the detector trains:

```bash
python src/train.py --model yolo26s --modality gated \
    --gate-config configs/gate_config_v2.json --data-dir $DSEC
```

**(c) Random-α training, gate applied at test time.** The head is trained with a random RGB weight per sample, uniform on [0, 1] with a fraction of samples pinned to exactly 0 or 1, so that it learns to detect from either branch alone. Validation during training still uses α = 0.5. This is the configuration behind the gated results in this project.

```bash
python src/train.py --model yolo26s --modality fusion --random-alpha \
    --alpha-extreme-prob 0.2 --data-dir $DSEC
```

This writes to `out/yolo26s_fusion_randalpha/`, so an existing fixed-fusion run is not overwritten. `--random-alpha` cannot be combined with `--gate-config`; the gate is applied afterwards, at evaluation time, with `--modality gated`.

To continue an interrupted run, repeat the original command and add `--resume out/<run>/checkpoints/last.pt`.

---

## 5. Evaluation on the test set

`scripts/evaluate_robustness.py` evaluates a trained checkpoint on clean input and under any combination of corruptions. Corruptions are applied in the data loader, so nothing is written to disk, and each sample uses a fixed seed so that every model receives identical degraded input.

Four corruptions are available, each at severity 1 or 2, and applied one at a time (they are never combined):

| Corruption | Applies to | Severity 1 | Severity 2 |
|---|---|---|---|
| `gamma_darkening` | RGB | I^1.8 | I^2.8 |
| `overexposure` | RGB | 2.5·I + 0.05 | 3.5·I + 0.15 |
| `event_dropout` | events | 60 % of events removed | 85 % of events removed |
| `background_noise` | events | 0.45 noise events per pixel | 0.70 noise events per pixel |

Example, RGB-only model across every condition:

```bash
python scripts/evaluate_robustness.py --data-dir $DSEC --split test \
    --model yolo26s --modality rgb \
    --checkpoint out/yolo26s_rgb/checkpoints/best.pt --init-weights yolo26s.pt \
    --corruption clean gamma_darkening overexposure event_dropout background_noise \
    --severity 1 2
```

`--corruption` and `--severity` each accept several values. Every listed corruption is run at every listed severity, and the clean pass is evaluated once and reused. The other variants change only `--modality` and `--checkpoint`:

```bash
# Event-only
python scripts/evaluate_robustness.py --data-dir $DSEC --split test --model yolo26s \
    --modality event --checkpoint out/yolo26s_event/checkpoints/best.pt --init-weights yolo26s.pt \
    --corruption clean gamma_darkening overexposure event_dropout background_noise --severity 1 2

# Fixed fusion
python scripts/evaluate_robustness.py --data-dir $DSEC --split test --model yolo26s \
    --modality fusion --checkpoint out/yolo26s_fusion/checkpoints/best.pt --init-weights yolo26s.pt \
    --corruption clean gamma_darkening overexposure event_dropout background_noise --severity 1 2

# Deterministic gate (requires --gate-config), here on a random-alpha checkpoint
python scripts/evaluate_robustness.py --data-dir $DSEC --split test --model yolo26s \
    --modality gated --gate-config configs/gate_config_v2.json \
    --checkpoint out/yolo26s_fusion_randalpha/checkpoints/best.pt --init-weights yolo26s.pt \
    --corruption clean gamma_darkening overexposure event_dropout background_noise --severity 1 2
```

`--init-weights` is required: the model is first constructed from the base weights and the checkpoint is then loaded over it. `--model` must match the architecture the checkpoint was trained with.

| Option | Description |
|---|---|
| `--metric map50` or `map50-95` | Metric used for the robustness drop `Δ_robust = metric_clean − metric_degraded` (default `map50`) |
| `--fixed-alpha A` | With `--modality gated`, ignore the indicators and blend with the constant `A` (for example 0, 0.5, 1). Sweeping `A` bounds what any gate could achieve on a condition |
| `--batch-size`, `--workers`, `--seed` | Defaults 32, 4 and 3888 |

### Output

Each condition is written to `out/eval/<model>_<modality>_<split>_<corruption>[_s<severity>]_<checkpoint-sha7>/`:

```
out/eval/yolo26s_gated_test_gamma_darkening_s2_02deaf2/
├── metrics.json          clean and degraded metrics and the robustness drop
├── config.json           arguments, checkpoint SHA-256, library versions, gate thresholds
├── predictions.csv.gz    every detection (unfiltered, confidence ≥ 0.001): frame, sequence, box, conf, class
├── targets.csv.gz        ground-truth boxes
└── gate_log.csv          gated runs only: per-frame indicator scores and alpha
```

Because predictions and targets are saved, tables can be rebuilt without a GPU. For example, per-class AP:

```bash
python scripts/per_class_ap.py out/eval/yolo26s_gated_test_clean_02deaf2 [additional run directories ...]
```

---

## 6. Visualising corruptions

`scripts/audit_corruptions.py` selects one sample, applies every corruption at both severities, and saves contact sheets so the degradations can be inspected visually. It runs on CPU.

```bash
python scripts/audit_corruptions.py --data_dir $DSEC --split test --seed 0 \
    --out_dir out/corruption_audit
```

The flags use underscores (`--data_dir`, `--out_dir`). `--seed` selects the sample and seeds every corruption; `--thumb_scale` (default 0.4) sets the contact-sheet scale.

Two views are produced, each with a difference sheet:

- **pipeline**: what the model actually receives (events after `log1p` and per-channel normalisation).
- **raw**: the corruption's direct output, before the collate step.

```
out/corruption_audit/
├── contact_sheet_pipeline.png     contact_sheet_pipeline_diff.png
├── contact_sheet_raw.png          contact_sheet_raw_diff.png
├── rgb_clean.png, event_clean_pipeline.png, event_clean_raw.png
└── rgb_<corruption>_sev<N>.png, event_<corruption>_sev<N>_{pipeline,raw}.png
```

The pipeline difference sheet is contrast-stretched per panel; the raw difference sheet is not.

---

## 7. Calibrating the gate

The gate converts five quality indicators into a per-frame RGB weight:

```
q_rgb   = (q_brightness + q_saturation + q_contrast) / 3
q_event = (q_density + q_polarity) / 2
alpha   = q_rgb / (q_rgb + q_event + eps)          # clamped to [0.1, 0.9]
```

Each indicator lies in [0, 1], where 1 means the sensor looks healthy. Alpha is the RGB share of the total trust: above 0.5 the fusion favours the camera, below 0.5 it favours the event stream. Because alpha is a ratio, only the difference between the two sides moves it.

| Indicator | Detects | Sensor |
|---|---|---|
| brightness | frames that are too dark or too bright | camera |
| saturation | pixels crushed to black or blown to white | camera |
| contrast | flat, washed-out frames | camera |
| density | too few events (dropout) or too many (noise) | events |
| polarity | imbalance between brighter and darker events | events |

"Healthy" is defined by percentiles of the **clean training split**, which is what calibration computes. Fit on `train` only: the script refuses to calibrate on `test`, and fitting on validation or test data would leak into the reported numbers. Calibration runs on CPU and loads no detector.

### 7.1 Fit the thresholds

Recommended settings (the "v2" gate):

```bash
python scripts/calibrate_gate.py --data-dir $DSEC --split train \
    --brightness-measure percentile --saturation-mode split --no-polarity \
    --out configs/gate_config_v2.json
```

The script prints the raw percentiles, the fitted bands and the clean alpha distribution, then writes the configuration. Clean alpha should be close to 0.5; a large offset means the two sensors are not scored comparably. The configuration is also saved alongside every evaluation run. With no options the script produces the original gate (`mean` brightness, `combined` saturation, polarity enabled) and writes `configs/gate_config.json`.

| Option | Default | Description |
|---|---|---|
| `--brightness-measure` | `mean` | Luminance statistic for the brightness band: `mean` or `percentile` |
| `--brightness-percentile` | 50 | Percentile used when the measure is `percentile` |
| `--saturation-mode` | `combined` | `split` scores crushed blacks and blown highlights separately |
| `--no-polarity` | off | Exclude `q_polarity` from `q_event` |
| `--contrast-percentile`, `--clip-percentile`, `--clip-free-percentile` | 50, 99, 50 | Percentiles for the contrast reference and the clipping limits |
| `--limit N` | all frames | Use N evenly spaced frames, useful for quick trials |

Fitting reads every training frame and its events, so a full run takes some time; use `--limit` when experimenting with settings. Re-run calibration whenever the split or the set of sequences changes. A configuration with `"calibrated": false` contains placeholder values and emits a warning when used.

### 7.2 Check the gate's response

Before spending GPU time, confirm that alpha moves in the expected direction under each corruption:

```bash
python scripts/calibrate_gate.py --data-dir $DSEC --split train \
    --gate-config configs/gate_config_v2.json --validate --limit 300 \
    --csv out/gate_validation.csv
```

This reports the mean indicator scores and alpha for clean data and for each corruption at each severity. Alpha should fall under both RGB corruptions and rise under event dropout. `--corruption` and `--severity` restrict the check to one condition.

### 7.3 Known limitations

- **Background noise is largely invisible.** Added noise stays within normal variation of clean event density, and polarity moves the wrong way, so the gate barely responds.
- **Mild dropout is also hard to detect.** Removing 60 % of events leaves density inside the clean range; only the heavier setting is detectable.
- **Contrast detects loss only.** The score is capped at 1, so corruptions that raise contrast cannot lower it; brightness and saturation carry overexposure.
- **Night sequences differ.** Brightening a dark scene genuinely helps the camera, so alpha can rise under overexposure.
- **Thresholds are dataset-specific.** Recalibrate for any new split.

---

## 8. Efficiency benchmark

`scripts/efficiency_eval/` measures parameter count, latency and frames per second for the four methods on identical frames. It requires the dataset (for preprocessing) and the trained checkpoints; it does not train anything and does not use labels. Deterministic gated fusion reuses the fusion checkpoint, so there are four methods but three checkpoints.

The runners default to `yolo11s`; for the `yolo26s` models set `MODEL` and `INIT_WEIGHTS`. Use the same GPU, split, frame count, batch size and precision for every method.

```bash
MODEL=yolo26s INIT_WEIGHTS=yolo26s.pt \
RGB_CHECKPOINT=out/yolo26s_rgb/checkpoints/best.pt \
EVENT_CHECKPOINT=out/yolo26s_event/checkpoints/best.pt \
FUSION_CHECKPOINT=out/yolo26s_fusion/checkpoints/best.pt \
GATE_CONFIG=configs/gate_config_v2.json \
DATA_DIR=$DSEC SPLIT=test DEVICE=cuda \
MAX_FRAMES=500 BATCH_SIZE=1 WARMUP=50 PRECISION=fp32 \
OUTPUT=out/efficiency/efficiency.csv \
bash scripts/efficiency_eval/run_all.sh
```

To benchmark one method, run `rgb_only.sh`, `event_only.sh`, `fixed_fusion_only.sh` or `deterministic_only.sh` instead of `run_all.sh`. `GATE_CONFIG` is optional (built-in defaults are used when omitted) and affects thresholds only, never the parameter count.

If a checkpoint is omitted, that method falls back to the base weights and the measurement is only **preliminary**. A quick end-to-end check of the pipeline: `MAX_FRAMES=10 WARMUP=2 bash scripts/efficiency_eval/run_all.sh`.

| Variable | Default | Description |
|---|---|---|
| `MODEL`, `INIT_WEIGHTS` | `yolo11s`, `yolo11s.pt` | Architecture and base weights |
| `DATA_DIR`, `SPLIT` | `data/dsec_benchmark`, `test` | Dataset root and split |
| `MAX_FRAMES` | 500 | Frames, spread evenly across sequences |
| `BATCH_SIZE`, `WARMUP` | 1, 50 | Frames per batch; untimed warm-up iterations |
| `PRECISION` | `fp32` | `fp32`, `fp16` or `bf16` |
| `DEVICE` | automatic | `cuda` or `cpu` |
| `OUTPUT` | `out/efficiency/local_efficiency.csv` | Summary CSV |
| `PYTHON_BIN` | `python3` | Python executable |

**Outputs** (in `out/efficiency/`): `efficiency.csv` (summary and environment details), a report-ready Markdown table, and one per-batch timing CSV per method.

**Measured quantities:**

- *Parameters:* learned parameters (the gate adds none).
- *Model latency:* forward pass plus non-maximum suppression, with inputs already on the device.
- *End-to-end latency:* file reading, preprocessing, gate computation, device transfer, forward pass and NMS.
- *FPS:* processed frames divided by measured time.

Ground-truth handling, accuracy evaluation and training are not timed. Report the device, resolution, batch size, precision, frame count and warm-up count with the results, and do not mix CPU and GPU measurements in one comparison.

---

## 9. Troubleshooting

| Symptom | Resolution |
|---|---|
| `torch.cuda.is_available()` is `False` | Confirm the NVIDIA driver is installed, then reinstall PyTorch from conda-forge in a fresh environment (section 2) |
| `Split directory not found` | `--data-dir` must contain `train/`, `val/` and `test/` (section 3.2) |
| Errors reading `events.h5` | Ensure `hdf5plugin` is installed (it is listed in `requirements.txt`) |
| `--init-weights is required` | Pass the base weights the checkpoint was built from, e.g. `yolo26s.pt` |
| `--modality gated needs --gate-config or --fixed-alpha` | Calibrate a gate first (section 7) or pass `--fixed-alpha` |
| `refusing to calibrate on the test split` | Calibrate on `--split train` |
| CUDA out of memory | Reduce `--batch-size` |
| Checkpoint fails to load | `--model` and `--modality` must match the training run |

---

## Notes

- This is a research prototype and is not intended as a deployable driving-safety system.
- Splits are sequence-level, the seed is fixed at 3888, and corruptions are deterministic per sample, so results are reproducible given the same data and checkpoints.

## References

1. A. Tomy, A. Paigwar, K. S. Mann, A. Renzaglia and C. Laugier, "Fusing Event-based and RGB Camera for Robust Object Detection in Adverse Conditions," *ICRA*, 2022.
2. Z. Liu, N. Yang, Y. Wang, Y. Li, X. Zhao and F.-Y. Wang, "Enhancing Traffic Object Detection in Variable Illumination With RGB-Event Fusion," *IEEE T-ITS*, 2024.
3. D. Gehrig and D. Scaramuzza, "Low-latency automotive vision with event cameras," *Nature*, 629, pp. 1034–1040, 2024.
4. D. Gehrig and D. Scaramuzza, "DSEC-Detection: Detection Labels for the DSEC Dataset." <https://dsec.ifi.uzh.ch/dsec-detection/>
