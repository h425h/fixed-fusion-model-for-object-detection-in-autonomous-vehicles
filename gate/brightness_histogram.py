"""
Fine-grained version of the brightness-vs-RGB-win-rate check: full calibration
table (no subsampling), fixed-width brightness bins (not quantile bins, so bin
width is honest and comparable), confidence intervals per bin, and a per-bin
breakdown of which sequence(s) contribute - so a cliff in the darkest bin can't
be quietly just one sequence's quirk in disguise.

Usage:
    python3 -m gate.brightness_histogram --run runs/gate_calibration_YYYYmmdd_HHMMSS \
        --n-bins 20
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion - valid even for
    small n or p near 0/1, unlike the naive normal approximation."""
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
    ap.add_argument("--n-bins", type=int, default=20)
    args = ap.parse_args()

    run = Path(args.run)
    rows = list(csv.DictReader((run / "calibration/table.csv").open()))
    print(f"using the full calibration table: {len(rows)} frames (no subsampling)")

    mean_y = np.array([float(r["mean_Y"]) for r in rows])
    label = np.array([int(float(r["label"])) for r in rows])  # 1 = RGB won
    seq = np.array([r["sequence"] for r in rows])

    lo, hi = mean_y.min(), mean_y.max()
    edges = np.linspace(lo, hi, args.n_bins + 1)
    print(f"brightness range in data: [{lo:.1f}, {hi:.1f}]")
    print(f"{args.n_bins} fixed-width bins, width={edges[1]-edges[0]:.2f}\n")

    header = f"{'bin (mean_Y)':<16}{'n':>6}{'RGB win %':>11}{'95% CI':>16}{'top sequences (n)':<40}"
    print(header)
    print("-" * len(header))

    bin_rows = []
    for i in range(args.n_bins):
        b_lo, b_hi = edges[i], edges[i + 1]
        m = (mean_y >= b_lo) & (mean_y < b_hi if i < args.n_bins - 1 else mean_y <= b_hi)
        n = int(m.sum())
        if n == 0:
            bin_rows.append({"bin_lo": b_lo, "bin_hi": b_hi, "n": 0, "rgb_win_rate": np.nan,
                             "ci_lo": np.nan, "ci_hi": np.nan, "top_sequences": ""})
            print(f"[{b_lo:5.1f},{b_hi:5.1f})  {n:>5}   (empty)")
            continue
        wins = int(label[m].sum())
        rate = wins / n
        ci_lo, ci_hi = wilson_ci(wins, n)
        seq_counts = Counter(seq[m]).most_common(3)
        seq_str = ", ".join(f"{s}({c})" for s, c in seq_counts)
        print(f"[{b_lo:5.1f},{b_hi:5.1f})  {n:>5}  {100*rate:>9.1f}%  "
              f"[{100*ci_lo:4.1f},{100*ci_hi:4.1f}]  {seq_str}")
        bin_rows.append({"bin_lo": b_lo, "bin_hi": b_hi, "n": n, "rgb_win_rate": rate,
                         "ci_lo": ci_lo, "ci_hi": ci_hi,
                         "top_sequences": seq_str})

    # also: unique sequence count per bin, to flag single-sequence bins explicitly
    print("\nsequence diversity per non-empty bin (flagging single-sequence bins):")
    for i, br in enumerate(bin_rows):
        if br["n"] == 0:
            continue
        m = (mean_y >= br["bin_lo"]) & (mean_y < br["bin_hi"] if i < args.n_bins - 1 else mean_y <= br["bin_hi"])
        n_seqs = len(set(seq[m]))
        flag = "  <-- SINGLE SEQUENCE" if n_seqs == 1 else ""
        print(f"  [{br['bin_lo']:5.1f},{br['bin_hi']:5.1f})  n_sequences={n_seqs}{flag}")

    # --------------------------------------------------------------- csv
    out_csv = run / "calibration" / "brightness_histogram.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["bin_lo", "bin_hi", "n", "rgb_win_rate",
                                           "ci_lo", "ci_hi", "top_sequences"])
        w.writeheader(); w.writerows(bin_rows)
    print(f"\nwrote {out_csv}")

    # --------------------------------------------------------------- figure
    centres = [(r["bin_lo"] + r["bin_hi"]) / 2 for r in bin_rows]
    rates = [r["rgb_win_rate"] * 100 if r["n"] > 0 else np.nan for r in bin_rows]
    ci_lo = [r["ci_lo"] * 100 if r["n"] > 0 else np.nan for r in bin_rows]
    ci_hi = [r["ci_hi"] * 100 if r["n"] > 0 else np.nan for r in bin_rows]
    counts = [r["n"] for r in bin_rows]
    err_lo = [rates[i] - ci_lo[i] if np.isfinite(rates[i]) else 0 for i in range(len(rates))]
    err_hi = [ci_hi[i] - rates[i] if np.isfinite(rates[i]) else 0 for i in range(len(rates))]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), dpi=180,
                                   gridspec_kw={"height_ratios": [2.2, 1]}, sharex=True)

    ax1.errorbar(centres, rates, yerr=[err_lo, err_hi], fmt="o-", color="#2f6fb5",
                capsize=3, ms=5, lw=1.8, ecolor="#9ab4d6")
    overall = 100 * label.mean()
    ax1.axhline(overall, color="#888", ls="--", lw=1.2,
               label=f"overall RGB win rate ({overall:.1f}%)")
    ax1.set_ylabel("RGB win rate (%)", fontsize=10.5)
    ax1.set_title(f"RGB win rate vs brightness — full calibration set, "
                 f"{args.n_bins} bins, n={len(rows):,} frames, 95% Wilson CI",
                 fontsize=12.5, weight="bold")
    ax1.legend(fontsize=9, frameon=False)
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", color="#eee", lw=0.8)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    ax2.bar(centres, counts, width=(edges[1] - edges[0]) * 0.9, color="#bbb")
    ax2.set_xlabel("mean_Y (frame brightness, 0=black, 255=white)", fontsize=10.5)
    ax2.set_ylabel("frames in bin", fontsize=10.5)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    ax2.grid(axis="y", color="#eee", lw=0.8)

    fig.tight_layout()
    out_png = run / "figures" / "brightness_vs_rgb_win_rate.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor="white", bbox_inches="tight")
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
