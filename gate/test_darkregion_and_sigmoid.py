"""
Two experiments from the literature review, run together since both reuse the
same RGB frames:

Experiment 1 (dark-region percentile): replace frame-mean brightness with the
10th percentile of the per-pixel max(R,G,B) map - a standard low-light-
enhancement illumination proxy (LIME, Guo et al. 2017). Frame-mean brightness
is dominated by sky/road; this targets the darkest meaningful regions instead,
which is plausibly closer to where RGB detection actually fails.

Experiment 2 (sigmoid gate): refit the brightness-alpha relationship as a
smooth two-parameter sigmoid (as in Li et al., Pattern Recognition 2019)
instead of the previous hard-threshold ramp, heavily biased toward RGB, with
the inflection anchored near mean_Y=40 per the user's request. The literature
found hard switching ~5 points worse than soft gating - this tests whether the
functional form alone helps on our data.

Both are evaluated the same way as every other feature in this investigation:
single-feature AUC, GroupKFold(sequence)-held-out accuracy, and comparison
against the always-RGB baseline. No model training - these are cheap formulas
computed directly from pixels already on disk.

Usage:
    python3 -m gate.test_darkregion_and_sigmoid --run runs/gate_calibration_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import argparse
import csv
import time
import warnings
from pathlib import Path

import numpy as np

from gate.io import find_sequence

warnings.filterwarnings("ignore")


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
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    a = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(a)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def dark_region_percentile(rgb: np.ndarray, pct: float = 10.0) -> float:
    """
    LIME-style illumination proxy: per-pixel max(R,G,B), then a low percentile
    of that map. Measures 'how dark are the darkest meaningful regions' rather
    than frame-average brightness, which is washed out by sky/road.
    """
    max_rgb = rgb.max(axis=2).astype(np.float64)  # (H, W)
    return float(np.percentile(max_rgb, pct))


def sigmoid_gate(mean_y: np.ndarray, inflection: float = 40.0, steepness: float = 8.0,
                 floor: float = 0.65, ceiling: float = 0.9) -> np.ndarray:
    """
    Smooth sigmoid blend, heavily RGB-biased, inflecting near mean_Y=inflection.
    floor/ceiling keep alpha in a sane range even at the extremes - this is
    still 'heavily weighted towards RGB': even the floor (darkest frames) only
    drops to 0.65, not down to 0.5 or below.
    """
    t = 1.0 / (1.0 + np.exp(-(mean_y - inflection) / steepness))
    return floor + (ceiling - floor) * t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n-bins", type=int, default=20)
    args = ap.parse_args()

    run = Path(args.run)
    rows = list(csv.DictReader((run / "calibration/table.csv").open()))
    print(f"loaded {len(rows)} frames from calibration table\n")

    y = np.array([int(float(r["label"])) for r in rows])
    mean_y_existing = np.array([float(r["mean_Y"]) for r in rows])
    groups = np.array([r["sequence"] for r in rows])

    # ================================================================
    # EXPERIMENT 1: dark-region percentile (LIME max-RGB, p10)
    # ================================================================
    print("=" * 70)
    print("EXPERIMENT 1: dark-region percentile (max-RGB, 10th percentile)")
    print("=" * 70)

    seq_cache = {}
    dark_p10 = np.full(len(rows), np.nan)
    t0 = time.time()
    for i, r in enumerate(rows):
        sname = r["sequence"]
        if sname not in seq_cache:
            try:
                seq_cache[sname] = find_sequence(sname)
            except FileNotFoundError:
                seq_cache[sname] = None
        seq = seq_cache[sname]
        if seq is None:
            continue
        fi = int(r["frame_idx"])
        try:
            rgb = seq.load_rgb(fi)
        except Exception:
            continue
        dark_p10[i] = dark_region_percentile(rgb, pct=10.0)
        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{len(rows)}  ({time.time()-t0:.0f}s)")
    for s in seq_cache.values():
        if s is not None:
            s.close()
    print(f"computed dark-region p10 for {np.isfinite(dark_p10).sum()}/{len(rows)} frames "
          f"in {time.time()-t0:.0f}s\n")

    print(f"AUC, existing mean_Y (frame average):     {auc(mean_y_existing, y):.4f}")
    print(f"AUC, dark-region p10 (max-RGB, 10th pct):  {auc(dark_p10, y):.4f}")

    # bucket comparison for the dark-region metric
    print(f"\n{'bin (dark p10)':<18}{'n':>7}{'RGB win %':>11}{'95% CI':>16}")
    print("-" * 55)
    valid = np.isfinite(dark_p10)
    dv, yv = dark_p10[valid], y[valid]
    lo, hi = dv.min(), dv.max()
    edges = np.linspace(lo, hi, args.n_bins + 1)
    for i in range(args.n_bins):
        b_lo, b_hi = edges[i], edges[i + 1]
        m = (dv >= b_lo) & (dv < b_hi if i < args.n_bins - 1 else dv <= b_hi)
        n = int(m.sum())
        if n == 0:
            continue
        wins = int(yv[m].sum())
        rate = wins / n
        ci_lo, ci_hi = wilson_ci(wins, n)
        print(f"[{b_lo:6.1f},{b_hi:6.1f})  {n:>6}  {100*rate:>9.1f}%  [{100*ci_lo:5.1f},{100*ci_hi:5.1f}]")

    # sequence-held-out check
    from sklearn.model_selection import GroupKFold
    print("\nsequence-held-out (GroupKFold=5) - does dark-region p10 beat always-RGB?")
    gkf = GroupKFold(n_splits=5)
    accs = []
    for tr, te in gkf.split(dv.reshape(-1, 1), yv, groups[valid]):
        thresh = np.median(dv[tr])  # simple: below-median -> lean event, else RGB
        pred = (dv[te] >= thresh).astype(int)
        accs.append(float((pred == yv[te]).mean()))
    print(f"  mean accuracy: {np.mean(accs):.4f}   always-RGB: {max(yv.mean(), 1-yv.mean()):.4f}")

    # ================================================================
    # EXPERIMENT 2: smooth sigmoid gate
    # ================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: smooth sigmoid gate (inflection=40, heavily RGB-biased)")
    print("=" * 70)

    alpha = sigmoid_gate(mean_y_existing, inflection=40.0, steepness=8.0, floor=0.65, ceiling=0.9)
    print(f"alpha range in data: [{alpha.min():.3f}, {alpha.max():.3f}]  mean={alpha.mean():.3f}")
    print(f"frames with alpha < 0.75 (meaningfully leaning off pure RGB): "
          f"{100*(alpha < 0.75).mean():.1f}%")

    # score: does (1-alpha), i.e. event-lean, separate event-wins from RGB-wins?
    event_lean = 1 - alpha
    a = auc(event_lean, 1 - y)
    print(f"\nAUC (event-lean vs event-actually-wins): {a:.4f}")

    # accuracy if we hard-decide at alpha=0.5 (for comparison only - not how
    # you'd deploy a soft gate, but useful as a classification sanity check)
    pred_hard = (alpha >= 0.5).astype(int)
    acc_hard = float((pred_hard == y).mean())
    print(f"accuracy treating alpha>=0.5 as 'predict RGB wins': {acc_hard:.4f}  "
          f"(always-RGB baseline: {max(y.mean(), 1-y.mean()):.4f})")

    # sweep inflection/steepness/floor to see if a better config exists nearby
    print("\nsweeping nearby configs (inflection, steepness, floor):")
    best = None
    for infl in (25, 30, 35, 40, 45, 50):
        for steep in (4, 8, 12, 16):
            for floor in (0.5, 0.6, 0.65, 0.7):
                a_cfg = sigmoid_gate(mean_y_existing, infl, steep, floor, 0.9)
                score = auc(1 - a_cfg, 1 - y)
                if best is None or (np.isfinite(score) and score > best[0]):
                    best = (score, infl, steep, floor)
    print(f"  best found: AUC={best[0]:.4f}  inflection={best[1]}  steepness={best[2]}  floor={best[3]}")
    print(f"  (requested config: inflection=40, steepness=8, floor=0.65 -> AUC={a:.4f})")

    # write outputs
    out = run / "calibration" / "darkregion_and_sigmoid_test.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sequence", "frame_idx", "label", "mean_Y", "dark_region_p10",
                    "alpha_sigmoid"])
        for i, r in enumerate(rows):
            w.writerow([r["sequence"], r["frame_idx"], r["label"], r["mean_Y"],
                       dark_p10[i] if np.isfinite(dark_p10[i]) else "", alpha[i]])
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
