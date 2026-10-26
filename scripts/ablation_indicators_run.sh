#!/usr/bin/env bash
# Ablation 2: which indicators does the gate need?
#
# Runs four gate variants (fixed 0.5, both, rgb-only, event-only) through
# the full corruption suite on Tengis's eval pipeline.  Each corruption x
# severity is a separate evaluate_robustness.py call.
#
# The base gate config (Harry's calibrated file) is used as-is for all
# variants.  The only thing computed from data is the frozen_q_rgb /
# frozen_q_event pair, via calibrate_gate.py --frozen-only.
#
# Environment variables:
#   FROZEN_MODE   clean_mean (default) or neutral_0.5
#                 clean_mean: compute frozen values from train-split means
#                 neutral_0.5: use 0.5 from Harry's original config as-is
#   PYTHON_BIN    python interpreter (default: python3)
#
# Usage:
#   bash scripts/ablation_indicators_run.sh \
#       BASE_GATE_CONFIG DATA_ROOT CHECKPOINT INIT_WEIGHTS
#
# Example:
#   FROZEN_MODE=clean_mean bash scripts/ablation_indicators_run.sh \
#       configs/gate_config_v2.json /root/autodl-tmp/DSEC \
#       checkpoints/randalphabest.pt yolo26s.pt

set -euo pipefail

BASE_GATE_CONFIG="${1:?Usage: $0 BASE_GATE_CONFIG DATA_ROOT CHECKPOINT INIT_WEIGHTS}"
DATA_ROOT="${2:?Usage: $0 BASE_GATE_CONFIG DATA_ROOT CHECKPOINT INIT_WEIGHTS}"
CHECKPOINT="${3:?Usage: $0 BASE_GATE_CONFIG DATA_ROOT CHECKPOINT INIT_WEIGHTS}"
INIT_WEIGHTS="${4:?Usage: $0 BASE_GATE_CONFIG DATA_ROOT CHECKPOINT INIT_WEIGHTS}"

FROZEN_MODE="${FROZEN_MODE:-clean_mean}"
PYTHON="${PYTHON_BIN:-python3}"
MODEL=yolo26s
SPLIT=val
SEED=3888

if [ "$SPLIT" != "val" ]; then
    echo "ERROR: SPLIT must be val for ablation evals, got '$SPLIT'" >&2
    exit 1
fi

CORRUPTIONS=(clean gamma_darkening overexposure event_dropout background_noise)
SEVERITIES=(1 2)

# ── Step 0: prepare gate config with frozen values ─────────────────────
if [ "$FROZEN_MODE" = "clean_mean" ]; then
    GATE_CONFIG="${BASE_GATE_CONFIG%.json}_frozen.json"
    echo "=== Step 0: computing frozen values from train split ==="
    echo "  base config: $BASE_GATE_CONFIG"
    echo "  output:      $GATE_CONFIG"
    "$PYTHON" scripts/calibrate_gate.py \
        --data-dir "$DATA_ROOT" --split train \
        --frozen-only --base-config "$BASE_GATE_CONFIG" \
        --out "$GATE_CONFIG"
    echo ""
elif [ "$FROZEN_MODE" = "neutral_0.5" ]; then
    GATE_CONFIG="$BASE_GATE_CONFIG"
    echo "=== Step 0: using frozen_q_rgb=0.5 / frozen_q_event=0.5 from base config ==="
    echo "  config: $GATE_CONFIG"
    echo ""
else
    echo "ERROR: FROZEN_MODE must be clean_mean or neutral_0.5, got '$FROZEN_MODE'" >&2
    exit 1
fi

# ── Helper: run one condition for one variant ──────────────────────────
run_one() {
    local variant="$1"
    local corruption="$2"
    local severity="$3"
    shift 3
    local extra_args=("$@")

    local sev_args=()
    if [ "$corruption" != "clean" ]; then
        sev_args=(--severity "$severity")
    fi

    echo "  $variant / $corruption / s${severity:-clean}"
    "$PYTHON" scripts/evaluate_robustness.py \
        --data-dir "$DATA_ROOT" \
        --split "$SPLIT" \
        --model "$MODEL" \
        --checkpoint "$CHECKPOINT" \
        --init-weights "$INIT_WEIGHTS" \
        --modality gated \
        --corruption "$corruption" \
        "${sev_args[@]}" \
        --seed "$SEED" \
        "${extra_args[@]}"
}

# ── Helper: run all conditions for one variant ─────────────────────────
run_variant() {
    local label="$1"
    shift
    local extra_args=("$@")

    echo "=== Variant: $label ==="
    for corruption in "${CORRUPTIONS[@]}"; do
        if [ "$corruption" = "clean" ]; then
            run_one "$label" clean "" "${extra_args[@]}"
        else
            for sev in "${SEVERITIES[@]}"; do
                run_one "$label" "$corruption" "$sev" "${extra_args[@]}"
            done
        fi
    done
    echo ""
}

# ── Step 1: fixed 0.5 baseline ────────────────────────────────────────
run_variant fixed --fixed-alpha 0.5

# ── Step 2: deterministic gate, both indicators ───────────────────────
run_variant both --gate-config "$GATE_CONFIG" --gate-indicators both

# ── Step 3: RGB indicators only (event side frozen) ───────────────────
run_variant rgb --gate-config "$GATE_CONFIG" --gate-indicators rgb

# ── Step 4: event indicators only (RGB side frozen) ───────────────────
run_variant event --gate-config "$GATE_CONFIG" --gate-indicators event

echo "=== All variants complete ==="
echo "  FROZEN_MODE=$FROZEN_MODE"
echo "  gate config used: $GATE_CONFIG"
echo "  results under: out/eval/"
