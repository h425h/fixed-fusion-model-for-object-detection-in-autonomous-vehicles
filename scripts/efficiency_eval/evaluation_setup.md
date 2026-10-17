# Efficiency benchmark

This directory contains the benchmark program and its Bash runners. It compares
RGB, event, fixed-fusion, and deterministic-gated detectors using parameter
count, latency, and frames per second (FPS).

Run every method with the same hardware, dataset split, frame count, batch size,
and precision.

## 1. Set up Python

You need Python 3.10+ and Bash. The runners work in standard Bash environments,
including Linux, macOS, WSL, and Git Bash.

From the repository root, create an environment and install the project:

```bash
python3 -m venv .venv-benchmark
source .venv-benchmark/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

With Windows Python in Git Bash, use `py -m venv .venv-benchmark` and activate
it with `source .venv-benchmark/Scripts/activate`.

For a CUDA machine, install the correct CUDA build of PyTorch before
`requirements.txt`, as described in the comments in that file.

## 2. Prepare inputs

Place the base model weights at `yolo11s.pt`. The dataset root must contain a
split with one or more DSEC sequences. Include as many as you would like:

```text
data/dsec_benchmark/test/
├── sequence_1
    ├── images/timestamps.txt
    ├── images/left/distorted/*.png
    └── events/left/events.h5
├── sequence_2
    ├── *****
*
*
*
├── sequence_x
`   ├── ****
```

The default benchmark uses up to 500 frames, spread evenly across the available
sequences.

## 3. Run a local or preliminary benchmark

Run all four methods:

```bash
bash scripts/efficiency_eval/run_all.sh
```

Without checkpoints, the runners use `yolo11s.pt` and mark the results as
preliminary. This is useful for checking that the pipeline works, but these
numbers are not the final trained-model results.

Run one method when needed:

```bash
bash scripts/efficiency_eval/rgb_only.sh
bash scripts/efficiency_eval/event_only.sh
bash scripts/efficiency_eval/fixed_fusion_only.sh
bash scripts/efficiency_eval/deterministic_only.sh
```

The gated method uses the built-in deterministic gate defaults when no JSON is
provided. That is sufficient for testing the pipeline. A gate JSON is optional
and does not change the model architecture or add learned parameters.

## 4. Run the final efficiency evaluation after training

Use this process after the RGB, event, and fixed-fusion models have finished
training. Ideally, run it on the same GPU machine before deleting the dataset or
ending the rented session. The benchmark needs the dataset for preprocessing
and needs the trained checkpoints, but it does not train the models again.

### Step 1: Check that the three trained checkpoints exist

There are four benchmark methods but only three trained checkpoints:

1. RGB-only uses the RGB checkpoint.
2. Event-only uses the event checkpoint.
3. Fixed fusion uses the fusion checkpoint.
4. Deterministic gated fusion reuses the same fusion checkpoint and calculates
   its RGB/event weighting without training another model.

From the repository root, check the files:

```bash
ls -lh \
  out/yolo11s_rgb/checkpoints/best.pt \
  out/yolo11s_event/checkpoints/best.pt \
  out/yolo11s_fusion/checkpoints/best.pt \
  yolo11s.pt
```

Every path should print a file. If `ls` reports that a checkpoint is missing,
stop and locate or copy that checkpoint before continuing. Do not omit a
checkpoint for the final run: omitting it makes that method fall back to the
base `yolo11s.pt` weights and produces only a preliminary measurement.

`yolo11s.pt` is still required even though trained checkpoints exist. The
benchmark first builds the correct architecture from the base weights and then
loads the learned values from `best.pt`.

### Step 2: Check the full dataset and GPU environment

Set `DATA_DIR` to the root containing the evaluation split. For example, if the
test sequences are stored below `/root/autodl-tmp/dataset/test`, then use
`DATA_DIR=/root/autodl-tmp/dataset` and `SPLIT=test`.

Activate the Python environment used for the project, then confirm that PyTorch
can see the GPU:

```bash
source .venv-benchmark/bin/activate
python3 -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")'
```

The first value must be `True`, followed by the GPU name. If it prints `False`
or `NO GPU`, do not run the final benchmark yet. Check the CUDA version of
PyTorch and the machine's GPU setup first.

Use the full intended evaluation data rather than the five-sequence local
sample. Efficiency does not require the ground-truth labels, but all four
methods must use exactly the same frames.

### Step 3: Run all four trained methods

Run the following from the repository root. Change only the checkpoint or
dataset paths if your training machine stored them somewhere else:

```bash
RGB_CHECKPOINT=out/yolo11s_rgb/checkpoints/best.pt \
EVENT_CHECKPOINT=out/yolo11s_event/checkpoints/best.pt \
FUSION_CHECKPOINT=out/yolo11s_fusion/checkpoints/best.pt \
DATA_DIR=/root/autodl-tmp/dataset \
SPLIT=test \
DEVICE=cuda \
MAX_FRAMES=500 \
BATCH_SIZE=1 \
WARMUP=50 \
PRECISION=fp32 \
OUTPUT=out/efficiency/efficiency.csv \
bash scripts/efficiency_eval/run_all.sh
```

What those settings mean:

- The three `*_CHECKPOINT` values force the runners to use trained weights.
- `DATA_DIR` points to the full DSEC dataset root, not directly to its `test`
  directory.
- `SPLIT=test` reads the `test` directory below `DATA_DIR`.
- `DEVICE=cuda` forces GPU execution. It prevents an unnoticed CPU benchmark.
- `MAX_FRAMES=500` measures up to 500 frames, spread over all sequences.
- `BATCH_SIZE=1` measures single-frame inference, which is normally what an
  FPS/latency table reports.
- `WARMUP=50` runs 50 untimed iterations before measuring. This avoids timing
  one-off startup work.
- `PRECISION=fp32` selects full precision. Use another supported precision only
  if every method uses that same precision.
- `OUTPUT` uses the final filename `efficiency.csv`, rather than the local-test
  filename `local_efficiency.csv`.

The dependency checker runs before inference. If a package, checkpoint, base
weight, dataset directory, image sequence, or event file is missing, it stops
and names the missing item instead of silently producing an incomplete table.

### Step 4: Optionally use calibrated gate thresholds

No gate JSON is required. Without one, deterministic gated fusion uses the
defaults already defined in `src/gating.py`.

If the team has decided to calibrate the gate, fit it only on the training
split. Do not fit thresholds on the test split because that leaks test data into
the method configuration:

```bash
python3 scripts/calibrate_gate.py \
  --data-dir /root/autodl-tmp/dataset \
  --split train \
  --out configs/gate_config.json
```

Then add `GATE_CONFIG` to the final command:

```bash
GATE_CONFIG=configs/gate_config.json \
RGB_CHECKPOINT=out/yolo11s_rgb/checkpoints/best.pt \
EVENT_CHECKPOINT=out/yolo11s_event/checkpoints/best.pt \
FUSION_CHECKPOINT=out/yolo11s_fusion/checkpoints/best.pt \
DATA_DIR=/root/autodl-tmp/dataset \
SPLIT=test DEVICE=cuda OUTPUT=out/efficiency/efficiency.csv \
bash scripts/efficiency_eval/run_all.sh
```

The JSON changes deterministic threshold values only. It does not modify the
fusion checkpoint, add layers, or add learned parameters.

### Step 5: Check the final files

A successful final run creates exactly these six files:

```text
out/efficiency/
├── efficiency.csv
├── efficiency.md
├── rgb_efficiency.csv
├── event_efficiency.csv
├── fusion_efficiency.csv
└── gated_efficiency.csv
```

Open `efficiency.csv` and check the following before using the numbers:

- There are four rows: RGB-only, event-only, fixed fusion, and deterministic
  gated fusion.
- The `checkpoint` column contains the expected absolute `best.pt` paths rather
  than `base weights`.
- The `device` column names the intended GPU rather than the CPU.
- Every row has the same frame count, batch size, precision, and split.

Use `efficiency.md` as the compact table for the report. Keep the CSV files as
evidence because they contain environment details and the individual timings
used to calculate the averages and p95 values. Copy all six files off a rented
GPU machine before ending the session.

Do not combine the earlier local CPU measurements with these GPU measurements.
Hardware has a large effect on latency and FPS, so such a comparison would not
be meaningful.

## 5. Settings

Set options before the Bash command. For example, if you want to conduct a quick
functionality test to see if it is working for you, use:

```bash
MAX_FRAMES=10 WARMUP=2 bash scripts/efficiency_eval/run_all.sh
```

Another example of using different settings:

```bash
MAX_FRAMES=100 BATCH_SIZE=1 DEVICE=cpu \
DATA_DIR=/path/to/dsec bash scripts/efficiency_eval/rgb_only.sh
```

| Variable | Default | Purpose |
|---|---|---|
| `PYTHON_BIN` | `python3`, then `python` | Python executable |
| `MODEL` | `yolo11s` | Model architecture |
| `INIT_WEIGHTS` | `yolo11s.pt` | Base weights |
| `DATA_DIR` | `data/dsec_benchmark` | Dataset root |
| `SPLIT` | `test` | Dataset split |
| `MAX_FRAMES` | `500` | Maximum frames across all sequences |
| `BATCH_SIZE` | `1` | Frames per batch |
| `WARMUP` | `50` | Untimed warm-up iterations |
| `PRECISION` | `fp32` | `fp32`, `fp16`, or `bf16` |
| `DEVICE` | automatic | PyTorch device, such as `cpu` or `cuda` |
| `OUTPUT` | `out/efficiency/local_efficiency.csv` | Summary CSV |
| `GATE_CONFIG` | built-in defaults | Gate configuration JSON |

## 6. Quick synthetic check

Test model construction without DSEC data:

```bash
python3 scripts/efficiency_eval/benchmark_efficiency.py \
  --modality fusion --max-frames 10 --warmup 1 \
  --output out/efficiency/synthetic.csv
```

This produces model-only timings. End-to-end columns remain blank because no
files or preprocessing were measured.

## 7. Results

The default runners create:

```text
out/efficiency/
├── local_efficiency.csv       # full summary and environment details
├── local_efficiency.md        # report-ready table
├── local_rgb_efficiency.csv   # per-batch timings
├── local_event_efficiency.csv
├── local_fusion_efficiency.csv
└── local_gated_efficiency.csv
```

Re-running a label replaces its summary row. Re-running a modality replaces its
timing file.

The benchmark measures:

- **Parameters:** learned scalar parameters; the deterministic gate adds none.
- **Model latency:** forward pass and non-maximum suppression (NMS), with input
  tensors already on the device.
- **End-to-end latency:** file reading, preprocessing, gate calculation, device
  transfer, forward pass, and NMS.
- **FPS:** processed frames divided by measured time.

Ground-truth processing, accuracy evaluation, downloads, and training are not
timed. Use mean latency and FPS in the report, and retain median, p95, software
versions, and raw timings for verification. State the device, resolution, batch
size, precision, frame count, warm-up count, and that NMS is included. Do not
combine CPU and GPU measurements in one comparison.
