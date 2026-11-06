"""
Full-dataset brightness histogram: every frame across train+val+test that is
actually present on disk (30,548 frames, 24 sequences - not the full 54-
sequence DSEC split, since the other 30 were never downloaded).

Two things layered on the same brightness axis:
  1. RGB win rate - only computable where we have real detector scores
     (the 15,018-frame calibration table). Honest about where this line does
     and does not have data.
  2. Day / Night / Dusk / Not-classified - from the team's manual spreadsheet,
     which only covers the 41 train+val sequences. All 13 test sequences are
     correctly "not classified" since they're outside that document's scope.

Usage:
    python3 -m gate.brightness_histogram_full --run runs/gate_calibration_YYYYmmdd_HHMMSS \
        --n-bins 20
"""

from __future__ import annotations

import argparse
import csv
import warnings
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl

warnings.filterwarnings("ignore")


def load_classification(xlsx_path: Path) -> dict[str, str]:
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb.worksheets[0]
    out = {}
    for r in ws.iter_rows(values_only=True):
        c0 = str(r[0]) if r[0] else ""
        if c0.startswith(("interlaken", "thun", "zurich")):
            out[c0] = str(r[1]).strip() if r[1] else "?"
    return out


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def frame_brightness(img_path: Path) -> float:
    im = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    return float(im.mean()) if im is not None else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n-bins", type=int, default=20)
    ap.add_argument("--stride", type=int, default=1,
                    help="sample every Nth frame per sequence (1 = all frames)")
    ap.add_argument("--split-xlsx", default="docs/data/Train_val manual split.xlsx")
    args = ap.parse_args()

    run = Path(args.run)
    classification = load_classification(Path(args.split_xlsx))
    print(f"loaded classification for {len(classification)} sequences from spreadsheet")

    # ---------------------------------------------------- 1. brightness, every frame
    print("\nscanning every frame on disk for brightness (train + test, no inference needed)...")
    rows = []
    for split in ("test", "train"):
        split_dir = Path("dsec", split)
        if not split_dir.is_dir():
            continue
        for seq_dir in sorted(split_dir.glob("*")):
            if not seq_dir.is_dir():
                continue
            img_dir = seq_dir / "images/left/distorted"
            if not img_dir.is_dir():
                continue
            imgs = sorted(p for p in img_dir.glob("*.png") if not p.name.startswith("."))
            label = classification.get(seq_dir.name, "Not classified")
            n_seq = 0
            for img_path in imgs[::args.stride]:
                b = frame_brightness(img_path)
                if np.isfinite(b):
                    rows.append({"sequence": seq_dir.name, "split": split,
                                "mean_Y": b, "classification": label})
                    n_seq += 1
            print(f"  {split}/{seq_dir.name:<22} {n_seq:>5} frames  [{label}]")

    print(f"\ntotal frames scanned: {len(rows):,}")

    # ---------------------------------------------------- 2. attach win-rate where known
    table_path = run / "calibration/table.csv"
    win_by_key = {}
    if table_path.exists():
        with table_path.open() as fh:
            for r in csv.DictReader(fh):
                win_by_key[(r["sequence"], int(r["frame_idx"]))] = int(float(r["label"]))
    print(f"real win-rate labels available for {len(win_by_key):,} of these frames "
          f"(from the scored calibration table)")

    # ---------------------------------------------------- bins
    mean_y = np.array([r["mean_Y"] for r in rows])
    lo, hi = mean_y.min(), mean_y.max()
    edges = np.linspace(lo, hi, args.n_bins + 1)
    print(f"\nbrightness range across ALL {len(rows):,} frames: [{lo:.1f}, {hi:.1f}]")

    # win-rate table, re-derived directly from table.csv (has its own mean_Y, exact)
    win_rows = []
    if table_path.exists():
        with table_path.open() as fh:
            win_rows = list(csv.DictReader(fh))
    win_y = np.array([float(r["mean_Y"]) for r in win_rows])
    win_label = np.array([int(float(r["label"])) for r in win_rows])

    classes = ["Day", "Night", "Dusk", "Not classified", "?"]
    class_colors = {"Day": "#e0a030", "Night": "#2c3e50", "Dusk": "#8e6bb5",
                    "Not classified": "#aaaaaa", "?": "#cccccc"}

    print(f"\n{'bin (mean_Y)':<16}{'n_all':>8}{'RGB win %':>11}{'95% CI':>15}  class breakdown")
    print("-" * 95)

    bin_records = []
    class_counts_per_bin = []
    for i in range(args.n_bins):
        b_lo, b_hi = edges[i], edges[i + 1]
        m_all = (mean_y >= b_lo) & (mean_y < b_hi if i < args.n_bins - 1 else mean_y <= b_hi)
        n_all = int(m_all.sum())

        m_win = (win_y >= b_lo) & (win_y < b_hi if i < args.n_bins - 1 else win_y <= b_hi)
        n_win = int(m_win.sum())
        if n_win > 0:
            wins = int(win_label[m_win].sum())
            rate = wins / n_win
            ci_lo, ci_hi = wilson_ci(wins, n_win)
        else:
            rate, ci_lo, ci_hi = np.nan, np.nan, np.nan

        cc = Counter(r["classification"] for j, r in enumerate(rows) if m_all[j])
        class_counts_per_bin.append(cc)
        cc_str = ", ".join(f"{k}:{v}" for k, v in cc.most_common())
        rate_str = f"{100*rate:.1f}%" if np.isfinite(rate) else "  n/a"
        ci_str = f"[{100*ci_lo:.1f},{100*ci_hi:.1f}]" if np.isfinite(rate) else ""
        print(f"[{b_lo:5.1f},{b_hi:5.1f})  {n_all:>7}  {rate_str:>9}  {ci_str:>15}  {cc_str}")

        bin_records.append({"bin_lo": b_lo, "bin_hi": b_hi, "n_all": n_all,
                            "n_scored": n_win, "rgb_win_rate": rate,
                            "ci_lo": ci_lo, "ci_hi": ci_hi,
                            **{f"n_{c}": cc.get(c, 0) for c in classes}})

    out_csv = run / "calibration" / "brightness_histogram_full.csv"
    with open(out_csv, "w", newline="") as fh:
        fieldnames = list(bin_records[0].keys())
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader(); w.writerows(bin_records)
    print(f"\nwrote {out_csv}")

    # ---------------------------------------------------------------- figure
    centres = [(r["bin_lo"] + r["bin_hi"]) / 2 for r in bin_records]
    width = (edges[1] - edges[0]) * 0.9

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(12, 10), dpi=180,
        gridspec_kw={"height_ratios": [2, 1.3, 1]}, sharex=True
    )

    # panel 1: RGB win rate (only where scored)
    rates = [r["rgb_win_rate"] * 100 if np.isfinite(r["rgb_win_rate"]) else np.nan for r in bin_records]
    ci_lo = [r["ci_lo"] * 100 if np.isfinite(r["ci_lo"]) else np.nan for r in bin_records]
    ci_hi = [r["ci_hi"] * 100 if np.isfinite(r["ci_hi"]) else np.nan for r in bin_records]
    err_lo = [rates[i] - ci_lo[i] if np.isfinite(rates[i]) else 0 for i in range(len(rates))]
    err_hi = [ci_hi[i] - rates[i] if np.isfinite(rates[i]) else 0 for i in range(len(rates))]
    ax1.errorbar(centres, rates, yerr=[err_lo, err_hi], fmt="o-", color="#2f6fb5",
                capsize=3, ms=5, lw=1.8, ecolor="#9ab4d6")
    if len(win_label):
        overall = 100 * win_label.mean()
        ax1.axhline(overall, color="#888", ls="--", lw=1.2,
                   label=f"overall RGB win rate, scored frames only ({overall:.1f}%)")
    ax1.set_ylabel("RGB win rate (%)", fontsize=10.5)
    ax1.set_title(f"RGB win rate vs brightness — {len(win_rows):,} scored frames  |  "
                 f"brightness distribution below from ALL {len(rows):,} frames on disk "
                 f"(train+test, {len(set(r['sequence'] for r in rows))} sequences)",
                 fontsize=11.5, weight="bold")
    ax1.legend(fontsize=8.5, frameon=False)
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", color="#eee", lw=0.8)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    # panel 2: stacked day/night/dusk/not-classified
    bottoms = np.zeros(len(centres))
    for c in classes:
        vals = np.array([cc.get(c, 0) for cc in class_counts_per_bin])
        if vals.sum() == 0:
            continue
        ax2.bar(centres, vals, width=width, bottom=bottoms, color=class_colors[c], label=c)
        bottoms += vals
    ax2.set_ylabel("frames (by\nclassification)", fontsize=10)
    ax2.legend(fontsize=8.5, frameon=False, ncol=4, loc="upper left")
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    ax2.grid(axis="y", color="#eee", lw=0.8)

    # panel 3: total frame count
    totals = [r["n_all"] for r in bin_records]
    ax3.bar(centres, totals, width=width, color="#999")
    ax3.set_xlabel("mean_Y (frame brightness, 0=black, 255=white)", fontsize=10.5)
    ax3.set_ylabel("total frames", fontsize=10)
    for s in ("top", "right"):
        ax3.spines[s].set_visible(False)
    ax3.grid(axis="y", color="#eee", lw=0.8)

    fig.tight_layout()
    out_png = run / "figures" / "brightness_full_dataset.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor="white", bbox_inches="tight")
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
