# Deterministic gate

The fusion model blends RGB and event features with a fixed 50/50 average. The
gate replaces that constant with a per-frame weight `alpha`, computed from five
cheap quality indicators, so the model leans on whichever sensor currently looks
more reliable.

```
q_rgb   = (q_brightness + q_saturation + q_contrast) / 3
q_event = (q_density + q_polarity) / 2
alpha   = q_rgb / (q_rgb + q_event + eps)
F_fused = alpha * F_rgb + (1 - alpha) * F_event
```

Every indicator is scaled to [0, 1] where 1 means "this sensor looks healthy".
Alpha is the RGB share of total trust: above 0.5 the model favours the camera,
below 0.5 it favours the event stream. Because alpha is a ratio, only the gap
between the two sides moves it. If both drop equally, the blend does not change.

| indicator | what it detects | sensor |
|---|---|---|
| brightness | frames that are too dark or too bright | camera |
| saturation | pixels crushed to black or blown to white | camera |
| contrast | flat, washed-out frames | camera |
| density | too few events (dropout) or too many (noise) | events |
| polarity | imbalance between brighter and darker events | events |

The gate has no trainable parameters, so an existing fixed-fusion checkpoint
loads into a gated model unchanged and no retraining is required.

## Files

```
src/gating.py               indicators, thresholds, alpha
src/dataset.py              collate_fn(batch, gate=...) adds alpha to each batch
src/fusion.py               _forward(..., alpha=None); None keeps the 50/50 blend
src/metrics.py              evaluate(..., "gated")
scripts/calibrate_gate.py   fit thresholds, and check the response to corruption
configs/gate_config.json    the thresholds, saved with every run
```

## Running it

Set `DSEC` to the dataset root first. All commands are CPU-only except the
evaluations.

**1. Fit the thresholds.** Percentiles of the clean train split decide what
counts as normal, so anything outside that range scores as degraded. Use train
only: fitting on val or test leaks into the reported numbers.

```bash
python scripts/calibrate_gate.py --data-dir $DSEC --split train \
    --out configs/gate_config.json
```

Prints the raw percentiles, the fitted bands and the clean alpha distribution.
Clean alpha should land near 0.5; a long way off means the two sensors are not
scoring comparably and the bands are worth a second look.

**2. Check the gate reacts correctly** before spending GPU time. No model is
loaded, so this is minutes on a laptop.

```bash
python scripts/calibrate_gate.py --data-dir $DSEC --split train \
    --gate-config configs/gate_config.json --validate --limit 300 \
    --csv out/gate_g1_table.csv
```

Alpha should fall under both RGB corruptions and rise under event dropout.
Background noise is expected to be flat, see Known limits below.

**3. Measure the headroom.** A constant alpha ignores the indicators entirely,
so sweeping it bounds what any gate could achieve on a given condition. Worth
running before drawing conclusions from the gated numbers.

```bash
for A in 0.0 0.25 0.5 0.75 1.0; do
  python scripts/evaluate_robustness.py --data-dir $DSEC --split val \
    --model yolo26s --modality fusion --fixed-alpha $A \
    --checkpoint out/yolo26s_fusion/checkpoints/best.pt \
    --init-weights yolo26s.pt --corruption gamma_darkening --severity 2
done
```

**4. Evaluate the gate.**

```bash
python scripts/evaluate_robustness.py --data-dir $DSEC --split val \
    --model yolo26s --modality gated --gate-config configs/gate_config.json \
    --checkpoint out/yolo26s_fusion/checkpoints/best.pt \
    --init-weights yolo26s.pt --corruption gamma_darkening --severity 2 \
    --alpha-log out/alpha/gamma_s2.csv
```

`--alpha-log` writes one row per frame with all five indicators and the alpha
used, and saves the thresholds beside it. Averaging alpha per condition gives
the fusion-weight-against-severity plot.

**5. Ablation 2 — which indicators does the gate need?**

`indicators` in the config takes `both`, `rgb` or `event`. The `rgb` arm
freezes `q_event` at its clean-data mean (`frozen_q_event` in the config),
so alpha responds only to the three RGB indicators. The `event` arm does
the opposite. A fixed-alpha 0.5 baseline ignores both sides entirely.

The run script uses Harry's calibrated config as-is; the only thing
computed from data is the `frozen_q_rgb` / `frozen_q_event` pair via
`calibrate_gate.py --frozen-only`.  Set `FROZEN_MODE=neutral_0.5` to
skip that step and use the 0.5 defaults as a sensitivity check.

```bash
# Full run (default FROZEN_MODE=clean_mean)
bash scripts/ablation_indicators_run.sh \
    configs/gate_config_v2.json $DATA_DIR $CKPT $INIT_WEIGHTS

# Or with neutral 0.5 frozen values
FROZEN_MODE=neutral_0.5 bash scripts/ablation_indicators_run.sh \
    configs/gate_config_v2.json $DATA_DIR $CKPT $INIT_WEIGHTS

# Evaluate a single variant/condition manually
python scripts/evaluate_robustness.py \
    --data-dir $DATA_DIR --split val --modality gated \
    --checkpoint $CKPT --init-weights $INIT_WEIGHTS \
    --gate-config configs/gate_config_v2.json \
    --gate-indicators rgb --corruption gamma_darkening --severity 1

# Build the results table and alpha plot (no GPU needed)
python scripts/ablation_indicators_analysis.py --eval-dir out/eval
```

The analysis reads `metrics.json` and `gate_log.csv` from each run directory
under `out/eval/` and writes `out/ablation_indicators_table.csv` and
`out/ablation_indicators_alpha.png`.

**6. Retraining, only if the zero-training result is not good enough.**

```bash
python src/train.py --model yolo26s --modality gated \
    --gate-config configs/gate_config.json --data-dir $DSEC
```

## Known limits

**Background noise is invisible to the gate.** Clean event density is around
2.5 events per pixel with a spread of 1.35, and the noise corruption adds 0.70.
The result sits inside normal variation, so density cannot separate it. Polarity
moves the wrong way, because noise with random polarity pushes the balance
towards 50/50 and reads as healthier. Raising the noise severities would be
needed for the gate to see it at all.

**Mild dropout is also invisible.** Removing 60% of events still leaves the
density inside the clean range. Only the heavier setting is detectable.

**Contrast only detects loss, never gain.** The score is capped at 1, so a
corruption that raises contrast cannot lower it. Brightness and saturation carry
overexposure instead.

**Night sequences behave differently.** On dark scenes, brightening genuinely
improves the camera view, so alpha can rise under overexposure. That is the gate
working as intended, but it means a single expectation across day and night
sequences will not hold.

**Thresholds are dataset-specific.** Rerun the calibration whenever the split or
the sequences change. A config with `calibrated: false` is placeholder values and
warns when used.
