# Experiments and Reproducibility

This document provides the configuration, commands, evaluation procedure, and reproducibility information required to run the experiments for the SOFT3888 project. It is intended for both project members and markers who need to reproduce or verify the reported results.

All commands assume the repository has been cloned and that the required Python environment has been configured according to [`docs/setup.md`](../setup.md). Dataset organisation and storage requirements are documented separately in [`docs/dataset.md`](../dataset.md).

---

## 1. Experimental Overview

The project investigates robust traffic object detection using RGB and event-camera data. The experiments compare single-modality object detectors against fixed and reliability-guided RGB-event fusion.

The experimental progression is:

1. Verify the dataset and data-loading pipeline.
2. Perform a small overfit sanity check to verify that the training pipeline can learn.
3. Train an RGB-only YOLO11s baseline.
4. Train an event-only YOLO11s baseline using the event representation defined by the project.
5. Train a fixed RGB-event fusion model using a fixed fusion weight.
6. Implement and evaluate a published RGB-event fusion method as an additional baseline.
7. Implement and evaluate deterministic reliability-guided fusion.
8. Optionally evaluate a learned reliability estimator if the implementation is stable enough for inclusion.
9. Evaluate the models under clean and controlled modality-degradation conditions.
10. Compare accuracy, robustness, computational cost, and latency.

The primary research comparison is between RGB-only detection, event-only detection, fixed RGB-event fusion, and the proposed failure-aware reliability-guided fusion.

The experiments use the DSEC-Detection dataset with the left camera stream only. The project uses the eight official object classes:

| ID | Class |
|---|---|
| 0 | pedestrian |
| 1 | rider |
| 2 | car |
| 3 | bus |
| 4 | truck |
| 5 | bicycle |
| 6 | motorcycle |
| 7 | train |

The project uses 640×480 inputs and a causal 50 ms event window. The event representation used for the main experiments is a two-channel positive/negative event histogram.

---

## 2. Frozen Configuration

The following settings are intended to remain fixed across the main comparative experiments unless an experiment explicitly investigates that parameter.

| Configuration | Value |
|---|---|
| Dataset | DSEC-Detection |
| Number of sequences | 54 |
| Camera stream | Left |
| Input resolution | 640×480 |
| Number of classes | 8 |
| Event representation | 2-channel positive/negative histogram |
| Event window | 50 ms causal window |
| RGB model | YOLO11s |
| Event model | YOLO11s adapted for 2-channel input |
| Fusion model | Separate RGB/event branches with multi-scale fusion |
| Fusion levels | P3, P4, P5 |
| Fixed fusion weight | α = 0.5 |
| Train/validation split | Sequence-level split |
| Train/validation frame split | 80.44% / 19.56% |
| Optimiser | AdamW |
| Learning-rate schedule | Warmup + cosine decay |
| Mixed precision | Enabled |
| Gradient clipping | Enabled |
| Early stopping | Based on mAP@0.5:0.95 |
| Main metrics | mAP@0.5, mAP@0.5:0.95, precision, recall, car/pedestrian metrics |
| Robustness metric | Δ_robust = mAP_clean − mAP_degraded |

### Dataset split

The split is performed at the sequence level rather than randomly at the frame level. This prevents frames from the same sequence appearing in both training and validation sets.

The current split contains:

- 33 training sequences
- 8 validation sequences
- 13 test sequences

This gives 41 sequences for training/validation and 13 held-out test sequences.

The exact sequence membership is maintained in the project split manifest rather than being generated randomly at training time.

### Reproducibility

Experiments should use the fixed project seed and record:

- Git commit hash
- model architecture and configuration
- training command
- dataset split
- training duration
- GPU configuration
- output metrics

**Random project seed:** 3888

---

## 3. RGB-only Baseline

The RGB-only baseline provides the primary single-modality reference for evaluating whether event information improves traffic object detection.

The model is YOLO11s operating only on RGB images.

### Input

- RGB image
- Resolution: 640×480
- DSEC-Detection labels
- Eight object classes

### Model

The RGB branch uses the standard YOLO11s architecture without event information or fusion.

### Training

The training configuration follows the frozen project configuration described in Section 2.

The training command is:

```bash
unset OMP_NUM_THREADS
export OMP_NUM_THREADS=8

python3 src/train.py \
  --modality rgb \
  --data-dir /root/autodl-tmp/dataset \
  --epochs 30 \
  --batch-size 16 \
  --workers 8 \
  --lr 0.001 \
  --out-dir out_exploratory30
```


During training, src/train.py automatically saves a last.pt checkpoint after each epoch and saves best.pt whenever validation mAP@0.5:0.95 improves. The best checkpoint is therefore selected automatically based on validation mAP@0.5:0.95.

The best checkpoint is saved as:

```text
output/rgb_best.pt
```

### Evaluation

The trained model is evaluated using the project evaluation code.

**Evaluation:**  
Validation is performed automatically during training using the `evaluate()` function in `src/metrics.py`. The function calculates precision, recall, mAP@0.5 and mAP@0.5:0.95, along with aggregate car and pedestrian metrics. These results are written to the experiment's metrics CSV file by `src/train.py`.

The recorded metrics are stored in:

```text
output/RGB-Only Metrics.csv
```

### Recorded baseline result

The current RGB-only baseline produced:

| Metric | Result |
|---|---:|
| mAP@0.5 | 0.542 |
| mAP@0.5:0.95 | 0.353 |

These values provide the main baseline against which the event-only and fusion approaches are compared.

---

## 4. Event-only Baseline

The event-only baseline evaluates whether the event modality can independently perform traffic object detection.

The model uses the YOLO11s architecture adapted to accept the project's two-channel event representation.

### Input

The event input consists of:

- Positive-event histogram channel
- Negative-event histogram channel
- 50 ms causal event window
- Resolution: 640×480

The event representation is generated from events occurring within:

```text
[t − 50 ms, t]
```

for each corresponding RGB frame timestamp.

### Model

YOLO11s is used as the base object detection architecture. The model is instantiated using the Ultralytics `DetectionModel` class with the number of input channels determined by the modality. RGB models use three input channels, while the event-only model uses two input channels corresponding to the positive and negative event histogram channels.

The model is created from the `yolo11s.yaml` architecture configuration with the required number of classes. Pretrained YOLO11s weights are loaded into the resulting model before training.
### Training

The training command is:

```bash
unset OMP_NUM_THREADS
export OMP_NUM_THREADS=8

python3 src/train.py \
  --modality event \
  --data-dir /root/autodl-tmp/dataset \
  --epochs 30 \
  --batch-size 16 \
  --workers 8 \
  --lr 0.001 \
  --out-dir out_exploratory30
```

During training, src/train.py automatically saves a last.pt checkpoint after each epoch and saves best.pt whenever validation mAP@0.5:0.95 improves. The best checkpoint is therefore selected automatically based on validation mAP@0.5:0.95.

The best checkpoint is:

```text
output/event_best.pt
```

### Evaluation
Validation is performed automatically during training using the `evaluate()` function in `src/metrics.py`. The function calculates precision, recall, mAP@0.5 and mAP@0.5:0.95, along with aggregate car and pedestrian metrics. These results are written to the experiment's metrics CSV file by `src/train.py`.

Metrics are stored in:

```text
output/Event-Only Metrics.csv
```

### Recorded baseline result

| Metric | Result |
|---|---:|
| mAP@0.5 | 0.285 |
| mAP@0.5:0.95 | 0.146 |

The event-only model provides a lower-performing but complementary modality baseline for comparison with RGB.

---

## 5. Fixed RGB-Event Fusion

The fixed fusion model combines the RGB and event branches at multiple feature-pyramid levels.

The model contains separate RGB and event processing branches. Their feature representations are combined at P3, P4, and P5 before being passed to a shared detection head.

The fixed fusion equation is:

```text
F_i^fusion = α F_i^RGB + (1 − α) F_i^event

i ∈ {P3, P4, P5}
```

where:

```text
α = 0.5
```

Therefore, RGB and event features receive equal weighting.

### Input

The model receives:

- RGB image: 640×480
- Event histogram: 2 channels
- Corresponding DSEC-Detection labels

### Fusion

Fusion occurs at:

- P3
- P4
- P5

The fused feature representation is passed to the shared detection head.

### Training

The training command is:

```bash
unset OMP_NUM_THREADS
export OMP_NUM_THREADS=8

python3 src/train.py \
  --modality fusion \
  --data-dir /root/autodl-tmp/dataset \
  --epochs 10 \
  --batch-size 16 \
  --workers 8 \
  --lr 0.001 \
  --out-dir out
```

During training, src/train.py automatically saves a last.pt checkpoint after each epoch and saves best.pt whenever validation mAP@0.5:0.95 improves. The best checkpoint is therefore selected automatically based on validation mAP@0.5:0.95.

The best checkpoint is:

```text
output/fixed_fusion_best.pt
```

### Evaluation
Validation is performed automatically during training using the `evaluate()` function in `src/metrics.py`. The function calculates precision, recall, mAP@0.5 and mAP@0.5:0.95, along with aggregate car and pedestrian metrics. These results are written to the experiment's metrics CSV file by `src/train.py`.

The recorded metrics are stored in:

```text
output/Fixed-Fusion Metrics.csv
```

### Recorded baseline result

| Metric | RGB-only | Event-only | Fixed Fusion |
|---|---:|---:|---:|
| mAP@0.5 | 0.542 | 0.285 | 0.572 |
| mAP@0.5:0.95 | 0.353 | 0.146 | 0.378 |

Compared with RGB-only detection, fixed fusion currently improves:

- mAP@0.5 by +0.030
- mAP@0.5:0.95 by +0.025

These results provide the baseline for evaluating whether reliability-guided fusion can provide additional robustness.

---

## 6. Deterministic Reliability-Guided Fusion

The proposed deterministic reliability-guided fusion mechanism dynamically adjusts the contribution of the RGB and event modalities according to their estimated quality.

Unlike fixed fusion, the fusion weight is not constant.

The general fusion equation is:

```text
F_i^fusion = α F_i^RGB + (1 − α) F_i^event
```

where α is determined from modality-quality indicators.


### RGB reliability indicators

Three indicators are calculated from the RGB input:

- **Brightness:** measures the average image intensity and is used to identify dark or overexposed frames.
- **Saturation ratio:** measures the proportion of pixels close to the maximum intensity.
- **Contrast:** measures the variation in image intensity.

These indicators are intended to identify degradation such as dark or overexposed RGB images.

### Event reliability indicators

Two indicators are calculated from the event representation:

- **Event density:** measures the number of events relative to the available pixels/time window.
- **Polarity balance:** measures the balance between positive and negative events.

These indicators are intended to identify event streams with insufficient events or abnormal event activity.

### Deterministic reliability rule

The deterministic gate should convert these quality measurements into an RGB reliability value and an event reliability value, which are then used to determine α.

**[YOU NEED TO INSERT THE EXACT RULE CURRENTLY IMPLEMENTED IN THE CODE.]**

For example, if the implementation uses thresholds, record the exact thresholds here:

```text
RGB brightness threshold: [FILL IN]
RGB saturation threshold: [FILL IN]
RGB contrast threshold: [FILL IN]

Event density threshold: [FILL IN]
Event polarity-balance threshold: [FILL IN]
```

The final mapping from quality scores to α must also be documented:

```text
α = [FILL IN EXACT IMPLEMENTATION]
```

### Current implementation status

**[YOU NEED TO STATE WHETHER THIS IS CURRENTLY IMPLEMENTED AND TESTED.]**

If it is not yet implemented, this section should be described as the proposed experimental configuration rather than a completed experiment.

---

## 7. Learned Reliability-Guided Fusion

A learned reliability estimator is considered as an optional extension to the deterministic reliability rule.

The proposed learned estimator uses the same modality-quality indicators as inputs:

```text
RGB:
- brightness
- saturation ratio
- contrast

Event:
- event density
- polarity balance
```

A lightweight one-hidden-layer MLP may be used to estimate the fusion weight α.

### Proposed architecture

```text
Quality indicators
        ↓
One-hidden-layer MLP
        ↓
Reliability / fusion weight α
        ↓
RGB-event feature fusion
```

The learned estimator is intended to remain lightweight so that the reliability mechanism does not substantially increase inference cost.

**[YOU NEED TO INSERT THE EXACT MLP INPUT SIZE, HIDDEN SIZE, ACTIVATION, OUTPUT ACTIVATION, AND TRAINING METHOD IF THIS HAS BEEN IMPLEMENTED.]**

### Current implementation status

**[YOU NEED TO STATE WHETHER THIS WAS IMPLEMENTED, TRAINED, AND EVALUATED.]**

If it was not completed or not sufficiently stable, this section should explicitly state that it remained a proposed extension and was not included in the final quantitative comparison.

---

## 8. Overfit Sanity Check

Before full training, the training pipeline should be tested on a very small subset of the dataset.

The purpose of the overfit test is to verify that:

- images and events are loaded correctly;
- labels are loaded correctly;
- RGB and event data are aligned;
- the model can perform forward and backward passes;
- gradients are being updated;
- the loss decreases;
- the model can memorise a small dataset.

The overfit test should use a small number of samples/sequences rather than the full dataset.

The project contains an overfit implementation in:

```text
src/overfit.py
```

and supporting documentation in:

```text
docs/OVERFIT_TEST_GUIDE.md
```
---

## 9. Evaluation

All models should be evaluated using the same dataset split, class mapping, image resolution, and evaluation procedure.

The primary metrics are:

### mAP@0.5

Mean Average Precision at an IoU threshold of 0.5.

### mAP@0.5:0.95

Mean Average Precision averaged over IoU thresholds from 0.5 to 0.95.

This is the primary accuracy metric for the project.

### Precision

The proportion of predicted detections that are correct.

### Recall

The proportion of ground-truth objects detected by the model.

### Car and pedestrian metrics

Performance is also recorded specifically for the car and pedestrian classes. These metrics are reported as an aggregate for the two classes.

### Robustness drop

For degradation experiments, robustness is measured using:

```text
Δ_robust = mAP_clean − mAP_degraded
```

A smaller value indicates that the model loses less performance under the specified degradation.

### Efficiency

Where available, the following are also recorded:

- parameter count
- inference latency
- FPS

### Metrics produced by the implementation

The evaluation function in `src/metrics.py` returns the following validation metrics:

- `precision`
- `recall`
- `map50`
- `map50-95`
- `precision_car_ped`
- `recall_car_ped`
- `map50_car_ped`
- `map50-95_car_ped`

The first four metrics represent performance across all eight DSEC-Detection classes. The additional `car_ped` metrics report performance specifically for the car and pedestrian classes.

During training, `src/train.py` periodically evaluates the model on the validation set. Validation is performed every `val_every` epochs and on the final training epoch.

The validation metrics are then written to the experiment CSV file together with the training losses, learning rate, and epoch duration.

## 10. Controlled Corruptions

Controlled modality degradation is used to test whether fusion methods remain effective when one modality becomes unreliable.

The degradation experiments are deterministic and use fixed corruption severity and seeds.

### RGB degradation

The planned RGB corruptions include:

- gamma darkening
- overexposure
- contrast reduction

The purpose is to simulate conditions in which RGB image quality is reduced.

**[YOU NEED TO INSERT THE EXACT CORRUPTION FORMULAS, SEVERITY VALUES, AND RANDOM SEEDS USED IN THE FINAL IMPLEMENTATION.]**

### Event degradation

The planned event corruptions include:

- event dropout
- background-activity noise
- missing event window

The purpose is to simulate conditions where event information becomes sparse or noisy.

**[YOU NEED TO INSERT THE EXACT DROPOUT/NOISE LEVELS AND SEEDS USED.]**

### Comparison

Each fusion approach should be evaluated under:

1. Clean RGB + clean event data.
2. Degraded RGB + clean event data.
3. Clean RGB + degraded event data.
4. Degraded RGB + degraded event data, if included in the final experiment.

The primary comparison is the change in mAP relative to clean performance.

---

## 11. Ablation Experiments

Ablation experiments are used to determine which components of the proposed approach contribute to performance.

Potential ablations include:

### Fusion-level ablation

Compare fusion at different feature levels:

- P3 only
- P4 only
- P5 only
- P3 + P4
- P3 + P4 + P5

**[YOU NEED TO STATE WHICH OF THESE WERE ACTUALLY RUN.]**

### Reliability-indicator ablation

Remove individual quality indicators to determine their contribution.

Potential configurations include:

| Configuration | RGB indicators | Event indicators |
|---|---|---|
| Full | brightness, saturation, contrast | density, polarity balance |
| RGB-only quality | brightness, saturation, contrast | — |
| Event-only quality | — | density, polarity balance |
| Reduced indicators | [FILL IN] | [FILL IN] |

### Fixed versus adaptive fusion

The main comparison should include:

- RGB-only
- Event-only
- Fixed fusion, α=0.5
- Deterministic reliability-guided fusion
- Learned reliability-guided fusion, if completed

The purpose is to determine whether dynamically changing the fusion weight provides an advantage over a fixed equal-weight fusion strategy.

---

## 12. Expected Results

The expected behaviour is that RGB-only detection should provide a stronger baseline than event-only detection on clean data because RGB contains richer texture and appearance information.

Event-only detection is expected to perform worse on clean data but provide complementary information, particularly under conditions where RGB quality is degraded.

Fixed fusion is expected to improve over RGB-only detection by combining information from both modalities.

The current baseline results are:

| Model | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|
| RGB-only | 0.542 | 0.353 |
| Event-only | 0.285 | 0.146 |
| Fixed fusion | 0.572 | 0.378 |

The fixed fusion result therefore currently exceeds the RGB-only baseline on both primary metrics.

The proposed reliability-guided approach is expected to provide its main benefit under modality degradation rather than necessarily producing the largest clean-data improvement.

In particular, when RGB quality decreases, the reliability mechanism should reduce dependence on RGB features and increase the relative contribution of event features. Conversely, when event quality decreases, the mechanism should favour RGB features.

**No expected result should be treated as a measured result until it has been obtained from the final experiment runs.**

---

## 13. Output Files

The repository contains the main baseline metric outputs under:

```text
output/
```

The currently tracked metric files are:

```text
output/Event-Only Metrics.csv
output/Fixed-Fusion Metrics.csv
output/RGB-Only Metrics.csv
```

The trained model checkpoints are kept outside Git because of their size and are ignored by `.gitignore`:

```text
output/event_best.pt
output/fixed_fusion_best.pt
output/rgb_best.pt
```

The repository ignores common model-weight formats including:

```text
*.pt
*.pth
*.ckpt
*.onnx
*.engine
*.safetensors
```

The final marker-facing instructions should explain where any required checkpoints are stored if the marker needs to reproduce inference using the trained weights.

**[YOU NEED TO DECIDE AND DOCUMENT WHERE THE MARKER CAN ACCESS THE `.pt` CHECKPOINTS, IF THEY ARE REQUIRED FOR TESTING.]**

---

## 14. Troubleshooting

### CUDA is unavailable

Run:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If this returns:

```text
False
```

check that the instance has a CUDA-capable GPU and that the installed PyTorch version supports the available CUDA environment.

### Dataset cannot be found

Check that the dataset is located according to [`docs/dataset.md`](../dataset.md).

The loader expects the dataset directory to be available as:

```text
dsec/
```

or passed through the appropriate `data_dir` configuration.

### Labels or events cannot be loaded

Check that each sequence contains the expected files:

```text
images/
events/
object_detections/
calibration/
```

and that the left-camera files are present.

Refer to [`docs/dataset.md`](../dataset.md) for the complete expected directory structure.

### Training runs out of GPU memory

Possible actions include:

- reduce batch size;
- verify that the selected GPU has sufficient VRAM;
- ensure unnecessary processes are not consuming GPU memory.

The project development configuration uses an RTX 4090 with 24 GB VRAM.

### Model weights are not found

The `.pt` checkpoints are not tracked by Git. Confirm that the required checkpoint has been copied to the expected output location.

### Git reports CRLF/LF warnings

Warnings such as:

```text
CRLF will be replaced by LF
```

are related to Windows versus Unix line endings and do not normally indicate a problem with the CSV contents.

### Reproducibility problems

Check:

1. Git commit hash.
2. Dataset split.
3. Dataset version.
4. Training command.
5. Random seed.
6. GPU/software environment.
7. Model architecture and configuration
8. Event window and representation.
9. Image resolution.

---

## 15. Report-to-Code Mapping

The following table maps the major experimental components to the relevant source files.

| Report / experiment component | Main implementation |
|---|---|
| Dataset loading | `src/dataset.py` |
| Dataset exploration | `src/explore_dataset.py` |
| Class mapping / transforms | `src/transforms.py` |
| Model definitions | `src/models.py` |
| Fixed fusion | `src/fusion.py` |
| Training pipeline | `src/train.py` |
| Evaluation / metrics | `src/metrics.py` |
| Overfit sanity check | `src/overfit.py` |
| Event representation comparison | `scripts/compare_event_representations.py` |
| Automated tests | `tests/` |
| Environment setup | `docs/setup.md` |
| Dataset organisation | `docs/dataset.md` |
| Experiment configuration | `docs/research/experiments.md` |

### Key report-to-code relationships

#### RGB-only baseline

```text
src/train.py
src/models.py
src/dataset.py
```

#### Event-only baseline

```text
src/train.py
src/models.py
src/dataset.py
```

with the event representation and two-channel input configuration.

#### Fixed RGB-event fusion

```text
src/fusion.py
src/models.py
src/train.py
src/dataset.py
```

#### Evaluation

```text
src/metrics.py
```

#### Overfit testing

```text
src/overfit.py
```

#### Dataset exploration and verification

```text
src/explore_dataset.py
```

### Reproducibility checklist

Before final submission, verify that a marker can:

- [ ] Clone the frozen repository.
- [ ] Follow [`docs/setup.md`](../setup.md) to configure the environment.
- [ ] Follow [`docs/dataset.md`](../dataset.md) to configure the dataset.
- [ ] Follow this document to reproduce the experiments.
- [ ] Access the required School of Computer Science resources.
- [ ] Run the overfit sanity check.
- [ ] Run the RGB-only baseline.
- [ ] Run the event-only baseline.
- [ ] Run the fixed-fusion baseline.
- [ ] Run the final reliability-guided experiment, if implemented.
- [ ] Run the evaluation procedure.
- [ ] Reproduce the reported metrics.
- [ ] Inspect the relevant source code.
- [ ] Verify the Git commit corresponding to the frozen final implementation.

The final repository should remain frozen after the submission deadline so that the implementation corresponding to the report can be reproduced and verified.