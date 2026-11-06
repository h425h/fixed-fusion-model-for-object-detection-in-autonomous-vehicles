"""
Follow-up to the localization/classification split: the whole-frame win/loss
label is noisy because F1 mixes localization and classification together, and
RGB dominates almost entirely through localization recall (83.7% vs 56.6% on
the 2100-frame check), not classification (95.9% vs 95.0%, basically tied).

This asks a narrower question: do the ALREADY-COMPUTED event-side indicators
(d = event density, f = signal fraction) correlate with event's localization
recall specifically - a cleaner, less noisy target than the whole-frame F1
win/loss label - rather than with the noisy label we've been chasing all
along? If d/f were ever going to predict anything, this is the most direct
test: they were designed to measure "is there enough usable event signal",
and localization recall is the most direct behavioural consequence of that.

Joins gate/test_loc_vs_cls.py's output (has per-frame evt_loc, n_gt) against
calibration/table.csv's c/g/d/f columns by (sequence, frame_idx).

Usage:
    python3 -m gate.test_density_vs_loc_recall --run runs/gate_calibration_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FEATURES = ["c", "g", "d", "f"]
LABELS = {
    "c": "clipped fraction  c",
    "g": "contrast range  g",
    "d": "event density  d  (events/pixel)",
    "f": "signal fraction  f",
}


def auc(x: np.ndarray, y: np.ndarray) -> float:
    """y here is CONTINUOUS (a recall rate in [0,1]), not binary - use Spearman
    rank correlation instead of the binary-label AUC used elsewhere."""
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 10:
        return float("nan")
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def wilson_ci(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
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
    ap.add_argument("--n-bins", type=int, default=15)
    ap.add_argument("--source", default="loc_vs_cls_quickcheck.csv",
                    help="which loc/cls CSV to use, e.g. loc_vs_cls_full.csv")
    args = ap.parse_args()

    run = Path(args.run)
    loc_rows = list(csv.DictReader((run / "calibration" / args.source).open()))
    table_rows = {
        (r["sequence"], r["frame_idx"]): r
        for r in csv.DictReader((run / "calibration/table.csv").open())
    }
    print(f"loc/cls quick-check rows: {len(loc_rows)}")

    merged = []
    for r in loc_rows:
        key = (r["sequence"], r["frame_idx"])
        t = table_rows.get(key)
        if t is None or int(r["n_gt"]) == 0:
            continue
        evt_recall = int(r["evt_loc"]) / int(r["n_gt"])
        rgb_recall = int(r["rgb_loc"]) / int(r["n_gt"])
        merged.append({
            "sequence": r["sequence"], "frame_idx": r["frame_idx"], "n_gt": int(r["n_gt"]),
            "evt_recall": evt_recall, "rgb_recall": rgb_recall,
            "c": float(t["c"]), "g": float(t["g"]), "d": float(t["d"]), "f": float(t["f"]),
            "mean_Y": float(t["mean_Y"]),
        })
    print(f"merged (has n_gt>0 and table match): {len(merged)}\n")

    evt_recall = np.array([m["evt_recall"] for m in merged])
    print(f"event localization recall: mean={evt_recall.mean():.3f}  "
          f"std={evt_recall.std():.3f}  "
          f"(0={evt_recall.tolist().count(0.0)} frames, 1={evt_recall.tolist().count(1.0)} frames)")

    print(f"\n{'feature':<10}{'Spearman r':>12}  interpretation")
    print("-" * 50)
    corrs = {}
    for feat in FEATURES:
        x = np.array([m[feat] for m in merged])
        r = auc(x, evt_recall)
        corrs[feat] = r
        tag = ("near-zero" if abs(r) < 0.15 else
               "weak" if abs(r) < 0.30 else
               "moderate" if abs(r) < 0.50 else "strong")
        print(f"{feat:<10}{r:>12.4f}  {tag}")

    # ---------------------------------------------- linear vs quadratic shape test
    # Does a quadratic fit meaningfully beat a straight line? Tests whether the
    # relationship rises then plateaus/falls (a real peak) vs is roughly
    # monotonic and the apparent fall-off at the extremes is just small-n noise.
    print(f"\n{'feature':<10}{'linear R2':>12}{'quadratic R2':>14}{'peak at':>10}  shape")
    print("-" * 62)
    for feat in ("d", "f"):
        x = np.array([m[feat] for m in merged])
        mask = np.isfinite(x)
        xv, yv = x[mask], evt_recall[mask]

        lin = np.polyfit(xv, yv, 1)
        lin_pred = np.polyval(lin, xv)
        ss_res_lin = np.sum((yv - lin_pred) ** 2)
        ss_tot = np.sum((yv - yv.mean()) ** 2)
        r2_lin = 1 - ss_res_lin / ss_tot

        quad = np.polyfit(xv, yv, 2)
        quad_pred = np.polyval(quad, xv)
        ss_res_quad = np.sum((yv - quad_pred) ** 2)
        r2_quad = 1 - ss_res_quad / ss_tot

        a, b, c = quad
        vertex_x = -b / (2 * a) if abs(a) > 1e-12 else float("nan")
        in_range = xv.min() <= vertex_x <= xv.max()
        opens_down = a < 0  # concave down = has a genuine interior peak

        if opens_down and in_range and (r2_quad - r2_lin) > 0.01:
            shape = f"PEAKS near {vertex_x:.2f}, real improvement over linear"
        elif (r2_quad - r2_lin) < 0.005:
            shape = "quadratic adds ~nothing -> treat as monotonic/linear"
        else:
            shape = "quadratic fits better but no interior peak in range"
        print(f"{feat:<10}{r2_lin:>12.4f}{r2_quad:>14.4f}{vertex_x:>10.2f}  {shape}")

    # also check against the mean brightness, for comparison
    my = np.array([m["mean_Y"] for m in merged])
    r_my = auc(my, evt_recall)
    print(f"{'mean_Y':<10}{r_my:>12.4f}  (for reference)")

    # bucket d and f against event recall - the two we actually care about
    print("\n" + "=" * 70)
    print("event density (d) vs event localization recall, binned")
    print("=" * 70)
    d = np.array([m["d"] for m in merged])
    lo, hi = np.percentile(d, [0.5, 99.5])
    edges_d = np.linspace(lo, hi, args.n_bins + 1)
    print(f"{'bin (d)':<20}{'n':>6}{'mean evt recall':>18}{'95% CI':>16}")
    for i in range(args.n_bins):
        b_lo, b_hi = edges_d[i], edges_d[i+1]
        m = (d >= b_lo) & (d < b_hi if i < args.n_bins-1 else d <= b_hi)
        n = int(m.sum())
        if n == 0: continue
        rate = evt_recall[m].mean()
        ci_lo, ci_hi = wilson_ci(evt_recall[m].sum(), n)
        print(f"[{b_lo:7.2f},{b_hi:7.2f})  {n:>5}  {rate:>17.3f}  [{ci_lo:.3f},{ci_hi:.3f}]")

    print("\n" + "=" * 70)
    print("signal fraction (f) vs event localization recall, binned")
    print("=" * 70)
    f = np.array([m["f"] for m in merged])
    lo, hi = np.percentile(f, [0.5, 99.5])
    edges_f = np.linspace(lo, hi, args.n_bins + 1)
    print(f"{'bin (f)':<20}{'n':>6}{'mean evt recall':>18}{'95% CI':>16}")
    for i in range(args.n_bins):
        b_lo, b_hi = edges_f[i], edges_f[i+1]
        m = (f >= b_lo) & (f < b_hi if i < args.n_bins-1 else f <= b_hi)
        n = int(m.sum())
        if n == 0: continue
        rate = evt_recall[m].mean()
        ci_lo, ci_hi = wilson_ci(evt_recall[m].sum(), n)
        print(f"[{b_lo:7.4f},{b_hi:7.4f})  {n:>5}  {rate:>17.3f}  [{ci_lo:.3f},{ci_hi:.3f}]")

    # -------------------------------------------------------------- figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=180)

    for ax, feat in zip(axes.flat, FEATURES):
        x = np.array([m[feat] for m in merged])
        lo, hi = np.percentile(x, [0.5, 99.5])
        edges = np.linspace(lo, hi, args.n_bins + 1)
        centres, rates, ci_los, ci_his, ns = [], [], [], [], []
        for i in range(args.n_bins):
            b_lo, b_hi = edges[i], edges[i+1]
            m = (x >= b_lo) & (x < b_hi if i < args.n_bins-1 else x <= b_hi)
            n = int(m.sum())
            if n < 3: continue
            rate = evt_recall[m].mean()
            ci_lo, ci_hi = wilson_ci(evt_recall[m].sum(), n)
            centres.append((b_lo+b_hi)/2); rates.append(rate)
            ci_los.append(rate-ci_lo); ci_his.append(ci_hi-rate); ns.append(n)
        ax.errorbar(centres, rates, yerr=[ci_los, ci_his], fmt="o-", color="#c0392b",
                   capsize=2.5, ms=4.5, lw=1.6, ecolor="#e8a5a0")
        ax2 = ax.twinx()
        ax2.bar(centres, ns, width=(edges[1]-edges[0])*0.85, color="#ccc", alpha=0.35, zorder=0)
        ax2.set_ylabel("n frames", fontsize=8, color="#999")
        ax2.tick_params(labelsize=7, colors="#999")
        for s in ("top",):
            ax2.spines[s].set_visible(False)

        ax.set_xlabel(LABELS[feat], fontsize=9.5)
        ax.set_ylabel("event localization recall", fontsize=9.5)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"r_spearman = {corrs[feat]:+.3f}", fontsize=10.5, weight="bold")
        ax.grid(axis="y", color="#eee", lw=0.7, zorder=0)
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    fig.suptitle(f"Event localization recall vs c/g/d/f  (n={len(merged)} frames, "
                f"grey bars = frame count per bin)",
                fontsize=13, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    tag = "_full" if "full" in args.source else ""
    out_png = run / "figures" / f"density_vs_loc_recall{tag}.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor="white", bbox_inches="tight")
    print(f"\nwrote {out_png}")

    out_csv = run / "calibration" / f"density_vs_loc_recall{tag}.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(merged[0].keys()))
        w.writeheader(); w.writerows(merged)
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
