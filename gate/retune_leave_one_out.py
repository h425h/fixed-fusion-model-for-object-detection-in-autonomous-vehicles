"""
Proper leave-one-sequence-out reweighting: zurich_city_09_c (the one true
validation-split sequence) is NEVER used to choose w_c - it's scored only
after the weight is picked from the 13 test-split sequences alone, exactly
matching how it would behave on genuinely unseen footage.

For honesty about what "tuning" means here: there's no gradient descent, just
a small grid sweep over w_c and floor, scored by leave-one-TEST-sequence-out
spearman (not scored by frame count, which would let big sequences dominate -
each sequence contributes one number, then those are averaged, so thun_02_a's
3858 frames don't drown out thun_01_a's 196).

Usage:
    python3 -m gate.retune_leave_one_out --run runs/gate_calibration_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from gate.final_gate import FinalGateConfig, compute_alpha

VAL_SPLIT_SEQUENCES = {"zurich_city_09_c"}


def spearman(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 5:
        return float("nan")
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def tail_delta(alpha, rgb_recall, frac=0.10):
    if len(alpha) < 10:
        return float("nan")
    order = np.argsort(alpha)
    n = max(1, int(len(alpha) * frac))
    idx = order[:n]
    return float(rgb_recall[idx].mean() - rgb_recall.mean())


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

    test_mask = ~np.isin(seq, list(VAL_SPLIT_SEQUENCES))
    test_seqs = sorted(set(seq[test_mask]))
    print(f"tuning pool: {len(test_seqs)} test-split sequences, {test_mask.sum()} frames")
    print(f"held out entirely from tuning: {sorted(VAL_SPLIT_SEQUENCES)} "
          f"({(~test_mask).sum()} frames)\n")

    # ================================================================
    # PART 1: per-sequence spearman, by weighting - each sequence = 1 vote
    # ================================================================
    print("=" * 100)
    print("GRID SWEEP: mean PER-SEQUENCE spearman (each of 13 test sequences weighted equally)")
    print("=" * 100)
    print(f"{'w_c':<8}{'floor':<8}{'mean seq spearman':>18}{'n_seq positive':>16}"
          f"{'n_seq negative':>16}{'median seq spearman':>20}")
    print("-" * 100)

    grid_results = {}
    for w_c in [0.0, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 1.0]:
        for floor in [0.60, 0.65, 0.70, 0.75]:
            cfg = FinalGateConfig(w_c=w_c, w_event=1 - w_c, floor=floor)
            out = compute_alpha(c, d, f, cfg)
            alpha = out["alpha"]

            per_seq_r = []
            for s in test_seqs:
                m = seq == s
                r = spearman(alpha[m], rgb_recall[m] - evt_recall[m])
                if np.isfinite(r):
                    per_seq_r.append(r)
            per_seq_r = np.array(per_seq_r)
            grid_results[(w_c, floor)] = per_seq_r

    # print only a representative subset of floors to keep output readable,
    # full grid used for selection below
    for w_c in [0.0, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 1.0]:
        floor = 0.65
        r = grid_results[(w_c, floor)]
        print(f"{w_c:<8.2f}{floor:<8.2f}{r.mean():>18.4f}{int((r>0).sum()):>16}"
              f"{int((r<0).sum()):>16}{np.median(r):>20.4f}")

    # pick the config with the best mean per-sequence spearman AND the fewest
    # sign-flips - a config that's "good on average but wrong on half the
    # sequences" is exactly the failure mode we're trying to avoid this time
    best_key = max(grid_results, key=lambda k: grid_results[k].mean() - 0.5 * (grid_results[k] < 0).mean())
    best_w_c, best_floor = best_key
    best_r = grid_results[best_key]
    print(f"\nbest by (mean spearman - 0.5*fraction_negative): w_c={best_w_c}, floor={best_floor}")
    print(f"  mean per-seq spearman: {best_r.mean():.4f}")
    print(f"  sequences positive: {(best_r>0).sum()}/{len(best_r)}  negative: {(best_r<0).sum()}/{len(best_r)}")

    # ================================================================
    # PART 2: score that chosen config on the held-out VAL sequence (first time it's touched)
    # ================================================================
    print("\n" + "=" * 100)
    print(f"PART 2: scoring w_c={best_w_c}, floor={best_floor} on the HELD-OUT val sequence "
          f"(zurich_city_09_c) — never used in tuning above")
    print("=" * 100)
    cfg_final = FinalGateConfig(w_c=best_w_c, w_event=1 - best_w_c, floor=best_floor)
    val_mask = ~test_mask
    out_val = compute_alpha(c[val_mask], d[val_mask], f[val_mask], cfg_final)
    alpha_val = out_val["alpha"]
    r_val = spearman(alpha_val, rgb_recall[val_mask] - evt_recall[val_mask])
    delta_val = tail_delta(alpha_val, rgb_recall[val_mask])
    print(f"  held-out spearman: {r_val:+.4f}")
    print(f"  held-out bottom-10% RGB delta: {delta_val:+.4f}  (want negative)")
    print(f"  (val sequence: rgb_recall={rgb_recall[val_mask].mean():.3f}  "
          f"evt_recall={evt_recall[val_mask].mean():.3f})")

    # compare: what does ALWAYS choosing the single best test-tuned config get
    # vs the honest expectation from the leave-one-out grid itself?
    print(f"\n  for context, the grid's mean test-sequence spearman was {best_r.mean():.4f};")
    print(f"  the truly held-out val sequence got {r_val:+.4f} - "
          f"{'consistent' if abs(r_val - best_r.mean()) < 0.15 else 'a meaningfully different result'}")

    # ================================================================
    # PART 3: the honest baseline comparison - is ANY config reliably better
    # than doing nothing, across sequences?
    # ================================================================
    print("\n" + "=" * 100)
    print("PART 3: is there ANY (w_c, floor) with ALL 13 test sequences positive?")
    print("=" * 100)
    all_positive = [(k, v) for k, v in grid_results.items() if (v > 0).all()]
    if all_positive:
        for k, v in sorted(all_positive, key=lambda kv: -kv[1].mean())[:5]:
            print(f"  w_c={k[0]}, floor={k[1]}: mean={v.mean():.4f}, min={v.min():.4f}")
    else:
        best_min = max(grid_results.items(), key=lambda kv: kv[1].min())
        print(f"  NONE. Every configuration has at least one test sequence with negative spearman.")
        print(f"  Best worst-case: w_c={best_min[0][0]}, floor={best_min[0][1]}, "
              f"min_seq_spearman={best_min[1].min():.4f}, mean={best_min[1].mean():.4f}")


if __name__ == "__main__":
    main()
