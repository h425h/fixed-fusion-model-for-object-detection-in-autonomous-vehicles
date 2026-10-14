#!/usr/bin/env bash

# Shared validation and command construction for the efficiency runners.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN=python3
  else
    PYTHON_BIN=python
  fi
fi
MODEL="${MODEL:-yolo11s}"
INIT_WEIGHTS="${INIT_WEIGHTS:-yolo11s.pt}"
DATA_DIR="${DATA_DIR:-data/dsec_benchmark}"
SPLIT="${SPLIT:-test}"
MAX_FRAMES="${MAX_FRAMES:-500}"
BATCH_SIZE="${BATCH_SIZE:-1}"
WARMUP="${WARMUP:-50}"
PRECISION="${PRECISION:-fp32}"
OUTPUT="${OUTPUT:-out/efficiency/local_efficiency.csv}"
DEVICE="${DEVICE:-}"

die() {
  printf 'Dependency check failed: %s\n' "$*" >&2
  exit 1
}

require_file() {
  local path="$1"
  local description="$2"
  [[ -f "$path" ]] || die "$description is missing: $path"
}

check_python_dependencies() {
  command -v "$PYTHON_BIN" >/dev/null 2>&1 || \
    die "Python executable '$PYTHON_BIN' was not found. Set PYTHON_BIN or install Python 3.10+."

  local missing
  missing="$("$PYTHON_BIN" - <<'PY'
import importlib

modules = {
    "cv2": "opencv-python",
    "h5py": "h5py",
    "hdf5plugin": "hdf5plugin",
    "numpy": "numpy",
    "PIL": "pillow",
    "torch": "torch",
    "torchvision": "torchvision",
    "ultralytics": "ultralytics",
    "yaml": "pyyaml",
}

for module, package in modules.items():
    try:
        importlib.import_module(module)
    except Exception as error:  # Also reports broken or incompatible installs.
        print(f"  - {package} ({module}): {error}")
PY
)"

  if [[ -n "$missing" ]]; then
    printf 'Missing or unusable benchmark dependencies:\n%s\n' "$missing" >&2
    printf 'Install them with: %s -m pip install -r requirements.txt\n' \
      "$PYTHON_BIN" >&2
    printf 'See scripts/efficiency_eval/README.md for setup instructions.\n' >&2
    exit 1
  fi
}

check_dataset() {
  local modality="$1"
  local split_dir="$DATA_DIR/$SPLIT"
  local sequence
  local sequences
  [[ -d "$split_dir" ]] || \
    die "dataset split directory is missing: $split_dir"

  shopt -s nullglob
  sequences=("$split_dir"/*/)
  shopt -u nullglob
  [[ "${#sequences[@]}" -gt 0 ]] || \
    die "no sequence directories were found below $split_dir"

  for sequence in "${sequences[@]}"; do
    sequence="${sequence%/}"
    require_file "$sequence/images/timestamps.txt" \
      "image timestamps for $(basename "$sequence")"

    if [[ "$modality" == "rgb" || "$modality" == "fusion" || \
          "$modality" == "gated" ]]; then
      compgen -G "$sequence/images/left/distorted/*.png" >/dev/null || \
        die "no RGB frames were found for $(basename "$sequence")"
    fi
    if [[ "$modality" == "event" || "$modality" == "fusion" || \
          "$modality" == "gated" ]]; then
      require_file "$sequence/events/left/events.h5" \
        "event data for $(basename "$sequence")"
    fi
  done
}

prepare_benchmark() {
  local modality="$1"
  cd "$REPO_ROOT"
  require_file "scripts/efficiency_eval/benchmark_efficiency.py" \
    "benchmark program"
  check_python_dependencies
  check_dataset "$modality"
  require_file "$INIT_WEIGHTS" "initial model weights"
}

run_benchmark() {
  local modality="$1"
  local label="$2"
  local checkpoint="${3:-}"
  local gate_config="${4:-}"
  local args=(
    scripts/efficiency_eval/benchmark_efficiency.py
    --modality "$modality"
    --model "$MODEL"
    --init-weights "$INIT_WEIGHTS"
    --data-dir "$DATA_DIR"
    --split "$SPLIT"
    --label "$label"
    --max-frames "$MAX_FRAMES"
    --batch-size "$BATCH_SIZE"
    --warmup "$WARMUP"
    --precision "$PRECISION"
    --output "$OUTPUT"
  )

  if [[ -n "$checkpoint" ]]; then
    require_file "$checkpoint" "$label checkpoint"
    args+=(--checkpoint "$checkpoint")
  fi
  if [[ -n "$gate_config" ]]; then
    require_file "$gate_config" "deterministic gate configuration"
    args+=(--gate-config "$gate_config")
  fi
  if [[ -n "$DEVICE" ]]; then
    args+=(--device "$DEVICE")
  fi

  printf 'Running %s efficiency benchmark...\n' "$label"
  "$PYTHON_BIN" "${args[@]}"
}
