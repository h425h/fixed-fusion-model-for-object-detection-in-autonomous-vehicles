"""
Does smoothing mean_Y with a running average sharpen the brightness-vs-win-rate
signal, compared to using the raw single-frame value?

For each sequence (in true frame order, not the shuffled calibration table),
compute an EMA of mean_Y, then re-run the same brightness-bin-vs-win-rate check
using the smoothed value instead of the raw one. Compares confidence interval
width and AUC, raw vs smoothed, directly.

Usage:
    python3 -m gate.test_smoothed_brightness --run runs/gate_calibration_YYYYmmdd_HHMMSS \
        --beta 0.97
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def auc(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x)
    x, y = x[mask], y[mask]
    if len(np.unique(y)) < 2:
        return float("nan")
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    n_pos, n_neg = int(y.sum()), len(y) - int(y.sum())
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--beta", type=float, default=0.97,
                    help="EMA decay; time constant ~= 1/(1-beta) frames")
    ap.add_argument("--n-bins", type=int, default=20)
    args = ap.parse_args()

    run = Path(args.run)
    rows = list(csv.DictReader((run / "calibration/table.csv").open()))
    print(f"loaded {len(rows)} frames")
    print(f"EMA beta={args.beta}  time constant ~= {1/(1-args.beta):.0f} frames "
          f"(~{1/(1-args.beta)*0.05:.1f}s at 20fps)\n")

    by_seq = {}
    for r in rows:
        by_seq.setdefault(r["sequence"], []).append(r)

    # compute EMA in true frame order within each sequence
    for seq, rs in by_seq.items():
        rs.sort(key=lambda r: int(r["frame_idx"]))
        ema = None
        for r in rs:
            v = float(r["mean_Y"])
            ema = v if ema is None else args.beta * ema + (1 - args.beta) * v
            r["mean_Y_smoothed"] = ema

    all_rows = [r for rs in by_seq.values() for r in rs]
    raw = np.array([float(r["mean_Y"]) for r in all_rows])
    smooth = np.array([r["mean_Y_smoothed"] for r in all_rows])
    y = np.array([int(float(r["label"])) for r in all_rows])

    print(f"AUC, raw mean_Y:      {auc(raw, y):.4f}")
    print(f"AUC, smoothed mean_Y: {auc(smooth, y):.4f}")

    # also: abrupt-change detector - how often does |raw - smoothed| exceed
    # a threshold, i.e. how often would the "fall back to raw frame" branch fire
    deviation = np.abs(raw - smooth)
    for thresh in (5, 10, 15, 20):
        frac = float((deviation > thresh).mean())
        print(f"  frames where |raw - smoothed| > {thresh}: {100*frac:.1f}%")

    # bin both raw and smoothed the same way, compare CI widths bin-by-bin
    print(f"\n{'bin index':<10}{'raw CI width':>14}{'smoothed CI width':>19}{'n':>8}")
    print("-" * 55)
    lo, hi = raw.min(), raw.max()
    edges = np.linspace(lo, hi, args.n_bins + 1)
    raw_widths, smooth_widths = [], []
    for i in range(args.n_bins):
        b_lo, b_hi = edges[i], edges[i + 1]
        m_raw = (raw >= b_lo) & (raw < b_hi if i < args.n_bins - 1 else raw <= b_hi)
        m_smooth = (smooth >= b_lo) & (smooth < b_hi if i < args.n_bins - 1 else smooth <= b_hi)
        n_raw, n_smooth = int(m_raw.sum()), int(m_smooth.sum())
        if n_raw > 0:
            ci_lo, ci_hi = wilson_ci(int(y[m_raw].sum()), n_raw)
            raw_widths.append(ci_hi - ci_lo)
        if n_smooth > 0:
            ci_lo2, ci_hi2 = wilson_ci(int(y[m_smooth].sum()), n_smooth)
            smooth_widths.append(ci_hi2 - ci_lo2)
        if n_raw > 0 or n_smooth > 0:
            rw = f"{100*raw_widths[-1]:.1f}%" if n_raw > 0 else "n/a"
            sw = f"{100*smooth_widths[-1]:.1f}%" if n_smooth > 0 else "n/a"
            print(f"{i:<10}{rw:>14}{sw:>19}{n_raw:>8}")

    print(f"\nmean CI width, raw bins:      {100*np.mean(raw_widths):.1f}%")
    print(f"mean CI width, smoothed bins: {100*np.mean(smooth_widths):.1f}%")

    # darkest-bin specific check, since that's where the effect lives
    dark_mask_raw = raw < 25
    dark_mask_smooth = smooth < 25
    print(f"\ndarkest region (mean_Y < 25):")
    print(f"  raw:      n={int(dark_mask_raw.sum())}  RGB win rate={100*y[dark_mask_raw].mean():.1f}%")
    print(f"  smoothed: n={int(dark_mask_smooth.sum())}  RGB win rate={100*y[dark_mask_smooth].mean():.1f}%")

    out = run / "calibration" / "smoothed_brightness_test.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sequence", "frame_idx", "mean_Y_raw", "mean_Y_smoothed", "label"])
        for r in all_rows:
            w.writerow([r["sequence"], r["frame_idx"], r["mean_Y"], r["mean_Y_smoothed"], r["label"]])
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
