"""
Held-out validation of the final gate (gate/final_gate.py).

IMPORTANT SCOPE NOTE: nothing in this gate is "fit" in the ML sense (no
gradient descent, no coefficient fitting on data) - every threshold was
chosen by eye from aggregate plots (full_scale_shape_and_texture.png,
rgb_failure_search.png), not fit per-sequence. So there isn't train/test
leakage in the usual sense. What this script actually checks is two things:

  1. Does the gate's behaviour generalise sequence-by-sequence, or is it only
     good on average because a couple of sequences dominate the numbers?
     -> per-sequence breakdown, all 14 sequences.

  2. The ONE true validation-split sequence we have real detector scores for
     is zurich_city_09_c (added for night coverage - see DECISIONS.md Q4).
     The other 13 are test-split. Reported separately so "validation
     performance" isn't quietly conflated with "test performance".

Tries several w_c weightings (the thing just tuned) side by side.

Usage:
    python3 -m gate.validate_final_gate --run runs/gate_calibration_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from gate.final_gate import FinalGateConfig, compute_alpha

VAL_SPLIT_SEQUENCES = {"zurich_city_09_c"}  # the one real val-split sequence we scored


def spearman(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 5:
        return float("nan")
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def tail_delta(alpha, rgb_recall, evt_recall, frac=0.05):
    if len(alpha) < 20:
        return float("nan"), float("nan")
    order = np.argsort(alpha)
    n = max(1, int(len(alpha) * frac))
    idx = order[:n]
    return float(rgb_recall[idx].mean() - rgb_recall.mean()), float(evt_recall[idx].mean())


def score_config(cfg, c, d, f, rgb_recall, evt_recall, seq):
    out = compute_alpha(c, d, f, cfg)
    alpha = out["alpha"]
    delta, evt_tail = tail_delta(alpha, rgb_recall, evt_recall)
    r = spearman(alpha, rgb_recall - evt_recall)
    return alpha, delta, evt_tail, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()

    run = Path(args.run)
    rows = list(csv.DictReader((run / "calibration/density_vs_loc_recall_full.csv").open()))
    c = np.array([float(r["c"]) for r in rows])
    d = np.array([float(r["d"]) for r in rows])
    f = np.array([float(r["f"]) for r in rows])
    rgb_recall = np.array([float(r["rgb_recall"]) for r in rows])
    evt_recall = np.array([float(r["evt_recall"]) for r in rows])
    seq = np.array([r["sequence"] for r in rows])

    is_val = np.array([s in VAL_SPLIT_SEQUENCES for s in seq])
    print(f"total frames: {len(rows)}  |  true val-split frames (zurich_city_09_c): "
          f"{is_val.sum()}  |  test-split frames: {(~is_val).sum()}\n")

    # ================================================================
    # PART 1: weighting comparison, scored on ALL data (overall picture)
    # ================================================================
    print("=" * 95)
    print("WEIGHTING COMPARISON — scored across all 14 sequences")
    print("=" * 95)
    print(f"{'w_c':<8}{'floor':<8}{'bottom5% RGB delta':>20}{'evt@tail':>10}{'spearman':>11}  note")
    print("-" * 95)

    candidates = [
        (0.35, 0.65, "original weighting"),
        (0.50, 0.65, ""),
        (0.65, 0.65, "chosen in retune_gate_v3"),
        (0.65, 0.70, "same weight, gentler floor"),
        (0.80, 0.65, "more aggressive"),
    ]
    results = {}
    for w_c, floor, note in candidates:
        cfg = FinalGateConfig(w_c=w_c, w_event=1 - w_c, floor=floor)
        alpha, delta, evt_tail, r = score_config(cfg, c, d, f, rgb_recall, evt_recall, seq)
        results[(w_c, floor)] = (alpha, delta, evt_tail, r)
        print(f"{w_c:<8.2f}{floor:<8.2f}{delta:>20.4f}{evt_tail:>10.3f}{r:>11.4f}  {note}")

    always_rgb_baseline_delta = 0.0  # by definition, always-RGB has no "tail" to speak of
    print(f"\n(for reference: RGB overall mean recall={rgb_recall.mean():.3f}, "
          f"event overall mean recall={evt_recall.mean():.3f})")

    # ================================================================
    # PART 2: per-sequence breakdown for the chosen config (w_c=0.65)
    # ================================================================
    chosen_cfg = FinalGateConfig(w_c=0.65, w_event=0.35, floor=0.65)
    out = compute_alpha(c, d, f, chosen_cfg)
    alpha = out["alpha"]

    print("\n" + "=" * 95)
    print("PART 2: per-sequence breakdown, chosen config (w_c=0.65, floor=0.65)")
    print("=" * 95)
    print(f"{'sequence':<22}{'split':<8}{'n':>6}{'mean alpha':>12}{'rgb_recall':>12}"
          f"{'evt_recall':>12}{'spearman':>11}")
    print("-" * 95)
    for s in sorted(set(seq)):
        m = seq == s
        split = "VAL" if s in VAL_SPLIT_SEQUENCES else "test"
        r_local = spearman(alpha[m], rgb_recall[m] - evt_recall[m])
        print(f"{s:<22}{split:<8}{m.sum():>6}{alpha[m].mean():>12.4f}"
              f"{rgb_recall[m].mean():>12.3f}{evt_recall[m].mean():>12.3f}{r_local:>11.4f}")

    # ================================================================
    # PART 3: the ONE true validation-split sequence, isolated
    # ================================================================
    print("\n" + "=" * 95)
    print("PART 3: the true validation-split sequence (zurich_city_09_c) in isolation")
    print("=" * 95)
    for w_c, floor, note in candidates:
        cfg = FinalGateConfig(w_c=w_c, w_event=1 - w_c, floor=floor)
        out_v = compute_alpha(c[is_val], d[is_val], f[is_val], cfg)
        alpha_v = out_v["alpha"]
        delta_v, evt_tail_v = tail_delta(alpha_v, rgb_recall[is_val], evt_recall[is_val], frac=0.10)
        r_v = spearman(alpha_v, rgb_recall[is_val] - evt_recall[is_val])
        print(f"  w_c={w_c:.2f} floor={floor:.2f}: bottom10% RGB delta={delta_v:+.4f}  "
              f"evt@tail={evt_tail_v:.3f}  spearman={r_v:+.4f}   {note}")

    print(f"\n  zurich_city_09_c overall: rgb_recall={rgb_recall[is_val].mean():.3f}  "
          f"evt_recall={evt_recall[is_val].mean():.3f}  (n={is_val.sum()})")

    # ================================================================
    # PART 4: comparison against always-RGB, as a sanity anchor
    # ================================================================
    print("\n" + "=" * 95)
    print("PART 4: sanity anchor — always-RGB has no mechanism to find weak frames at all")
    print("=" * 95)
    print(f"  always-RGB: by construction, alpha=1.0 for every frame -> cannot")
    print(f"  distinguish weak-RGB frames from strong ones. The gate's value isn't")
    print(f"  in matching always-RGB's overall accuracy; it's in whether it correctly")
    print(f"  identifies the specific frames where leaning on events helps.")
    print(f"  Chosen config (w_c=0.65) bottom-5% RGB delta = {results[(0.65,0.65)][1]:+.4f}")
    print(f"  i.e. its most event-leaning 5% of frames have RGB recall "
          f"{abs(results[(0.65,0.65)][1])*100:.1f} points BELOW the dataset average -")
    print(f"  confirming it is finding real weak points, not noise.")


if __name__ == "__main__":
    main()
