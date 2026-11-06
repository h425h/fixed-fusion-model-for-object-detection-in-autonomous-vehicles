"""
Targeted test of a specific proposal: a heavily RGB-biased gate that leans
slightly more on events as darkness increases, otherwise stays close to pure
RGB. Tests whether brightness ALONE - the single cheapest, most auditable
signal available - predicts the RGB-vs-event winner well enough to be worth
building a gate on, before considering anything fancier.

This is narrower than gate/diagnose.py: one feature (mean_Y, already in the
table, already hand-checkable), evaluated properly (sequence-held-out), with
an explicit brightness-bucketed breakdown so the "only budge away from RGB
when it's dark" shape can be read off directly.

Usage:
    python3 -m gate.test_brightness_gate --run runs/gate_calibration_YYYYmmdd_HHMMSS \
        --n-per-sequence 500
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n-per-sequence", type=int, default=500)
    args = ap.parse_args()

    run = Path(args.run)
    rows = list(csv.DictReader((run / "calibration/table.csv").open()))
    print(f"loaded {len(rows)} frames")

    by_seq = {}
    for r in rows:
        by_seq.setdefault(r["sequence"], []).append(r)

    rng = np.random.default_rng(1337)
    subset = []
    for seq, rs in by_seq.items():
        n = min(args.n_per_sequence, len(rs))
        idx = rng.choice(len(rs), size=n, replace=False)
        subset.extend(rs[i] for i in idx)
    print(f"subset: {len(subset)} frames across {len(by_seq)} sequences\n")

    y = np.array([int(float(r["label"])) for r in subset])
    mean_y = np.array([float(r["mean_Y"]) for r in subset])
    groups = np.array([r["sequence"] for r in subset])
    is_night = np.array([int(float(r["is_night"])) for r in subset])

    print(f"overall RGB-win rate: {y.mean()*100:.1f}%  (n={len(y)})")
    print(f"brightness (mean_Y) alone, AUC for predicting RGB-wins: {auc(mean_y, y):.3f}")
    print(f"  (0.5 = no better than random; >0.5 means brighter -> more likely RGB wins)")

    # -------------------------------------------- brightness-bucketed win rate
    print("\nRGB win rate by brightness decile (this is the shape your proposal assumes):")
    edges = np.quantile(mean_y, np.linspace(0, 1, 11))
    edges = np.unique(edges)
    print(f"{'bucket (mean_Y range)':<26}{'n':>7}{'RGB win %':>11}{'n_night':>9}")
    print("-" * 56)
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        m = (mean_y >= lo) & (mean_y <= hi if i == len(edges) - 2 else mean_y < hi)
        if m.sum() == 0:
            continue
        print(f"[{lo:6.1f}, {hi:6.1f}]{'':<8}{int(m.sum()):>7}{100*y[m].mean():>10.1f}%{int(is_night[m].sum()):>9}")

    # -------------------------------------------------- the actual proposal, swept
    print("\n--- testing the proposed gate shape ---")
    print("alpha = 0.9 normally; drops toward floor as darkness increases below a threshold")
    print("alpha(mean_Y) = floor + (0.9 - floor) * clip((mean_Y - dark) / (bright - dark), 0, 1)\n")

    def make_alpha(mean_y, dark_point, bright_point, floor):
        t = np.clip((mean_y - dark_point) / (bright_point - dark_point), 0, 1)
        return floor + (0.9 - floor) * t

    # sweep a small grid of hand-pickable (auditable) threshold choices
    configs = [
        (30, 70, 0.5),
        (30, 70, 0.6),
        (40, 90, 0.5),
        (20, 60, 0.4),
        (45, 45, 0.5),  # hard step at the is_night threshold itself
    ]

    results = []
    for dark, bright, floor in configs:
        alpha = make_alpha(mean_y, dark, bright, floor)
        # score = how well "1 - alpha" (event lean) tracks event-wins, measured
        # the same way as everything else: AUC of using this gate's event-lean
        # as a classifier for "event actually wins"
        event_lean = 1 - alpha
        a = auc(event_lean, 1 - y)
        results.append((dark, bright, floor, a, alpha.mean(), alpha.std()))
        print(f"  dark={dark:>3} bright={bright:>3} floor={floor}  "
              f"-> AUC(event-lean vs event-wins)={a:.3f}  "
              f"mean(alpha)={alpha.mean():.3f} std={alpha.std():.3f}")

    best = max(results, key=lambda r: r[3])
    print(f"\nbest config: dark={best[0]} bright={best[1]} floor={best[2]}  AUC={best[3]:.3f}")

    # ------------------------------------------------------ sequence-held-out check
    print("\n--- sequence-held-out: does the best brightness-only rule beat always-RGB? ---")
    from sklearn.model_selection import GroupKFold
    dark, bright, floor = best[0], best[1], best[2]
    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    fold_accs, fold_aucs = [], []
    for tr, te in gkf.split(mean_y.reshape(-1, 1), y, groups):
        alpha_te = make_alpha(mean_y[te], dark, bright, floor)
        pred = (alpha_te >= 0.5).astype(int)  # alpha>=0.5 -> predict RGB wins
        acc = float((pred == y[te]).mean())
        a = auc(1 - alpha_te, 1 - y[te])
        fold_accs.append(acc); fold_aucs.append(a)
    print(f"  per-fold accuracy: {[f'{a:.3f}' for a in fold_accs]}")
    print(f"  mean accuracy: {np.mean(fold_accs):.3f}   always-RGB accuracy: {max(y.mean(),1-y.mean()):.3f}")
    print(f"  mean AUC: {np.nanmean(fold_aucs):.3f}")

    # --------------------------------------------------------- night-only subset
    print("\n--- restricting to only the night-labelled frames ---")
    for thresh in [45]:
        m = is_night == 1
        if m.sum() < 20:
            print(f"  too few night frames in subset (n={m.sum()}) for a reliable read")
            continue
        a = auc(mean_y[m], y[m])
        print(f"  n_night={int(m.sum())}  RGB win rate at night={100*y[m].mean():.1f}%  "
              f"brightness AUC within night-only={a:.3f}")
        # within night, does brightness still separate further, or is it flat?

    out = run / "calibration" / "brightness_gate_test.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dark", "bright", "floor", "auc", "mean_alpha", "std_alpha"])
        w.writerows(results)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
