#!/bin/bash
set -euo pipefail

cd /autodl-fs/data/SOFT3888_T10_02

dataDir="/root/autodl-tmp/DSEC"
checkpoint="/root/autodl-tmp/randalphabest.pt"
initWeights="/autodl-fs/data/SOFT3888_T10_02/yolo26s.pt"

corruptions=(
  gamma_darkening
  overexposure
  event_dropout
  background_noise
)

for corruption in "${corruptions[@]}"; do
  for severity in 1 2; do
    echo ""
    echo "========================================"
    echo "Fixed fusion: ${corruption}, severity ${severity}"
    echo "========================================"

    python scripts/evaluate_robustness.py \
      --data-dir "$dataDir" \
      --split val \
      --modality gated \
      --model yolo26s \
      --checkpoint "$checkpoint" \
      --init-weights "$initWeights" \
      --fixed-alpha 0.5 \
      --corruption "$corruption" \
      --severity "$severity" \
      --metric map50 \
      --seed 3888 \
      --batch-size 32 \
      --workers 4
  done
done

echo ""
echo "Fixed-fusion sweep completed."
