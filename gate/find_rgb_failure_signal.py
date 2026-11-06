"""
Everything tried against RGB's OWN recall so far (c, g, texture) came back
flat (full_scale_shape_and_texture.png bottom row, all |r|<0.06). This is a
harder, more targeted search specifically for the RGB-failure cases, rather
than the whole distribution.

Strategy: isolate the frames where RGB actually does badly (recall < 0.5,
~3.4% of data; recall == 0, ~1.1%) and ask what's DIFFERENT about them versus
everything else - not just correlation over the whole range, but a direct
comparison of failure vs non-failure frames across every candidate we have,
plus two new ones that specifically target "hard scene content" rather than
"bad image quality": n_gt (object count/clutter) and object scale (from GT
box sizes, already available free from tracks.npy - no new inference needed).

Usage:
    python3 -m gate.find_rgb_failure_signal --run runs/gate_calibration_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import argparse
import csv
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gate.io import find_sequence

warnings.filterwarnings("ignore")


def spearman(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 10 or len(np.unique(y)) < 2:
        return float("nan")
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def mannwhitney_auc(fail_vals, ok_vals):
    """Probability a random failure-frame value is lower than a random
    ok-frame value (0.5 = no separation, >0.5 = failures have lower values)."""
    fail_vals = fail_vals[np.isfinite(fail_vals)]
    ok_vals = ok_vals[np.isfinite(ok_vals)]
    if len(fail_vals) < 5 or len(ok_vals) < 5:
        return float("nan")
    combined = np.concatenate([fail_vals, ok_vals])
    ranks = np.argsort(np.argsort(combined))
    rank_fail = ranks[: len(fail_vals)].sum() + len(fail_vals)
    n1, n2 = len(fail_vals), len(ok_vals)
    u = rank_fail - n1 * (n1 + 1) / 2
    return float(u / (n1 * n2))


def box_scale_features(tracks, width=640, height=480):
    """Free from tracks.npy - no inference needed. Object scale and count,
    the 'hard scene content' hypothesis rather than 'bad image quality'."""
    if len(tracks) == 0:
        return np.nan, np.nan, 0
    x1 = np.clip(tracks["x"].astype(np.float64), 0, width)
    y1 = np.clip(tracks["y"].astype(np.float64), 0, height)
    x2 = np.clip(tracks["x"] + tracks["w"], 0, width)
    y2 = np.clip(tracks["y"] + tracks["h"], 0, height)
    w, h = x2 - x1, y2 - y1
    keep = (w > 0) & (h > 0)
    if not keep.any():
        return np.nan, np.nan, 0
    diag = np.hypot(w[keep], h[keep])
    return float(np.median(diag)), float(np.min(diag)), int(keep.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--fail-threshold", type=float, default=0.5)
    args = ap.parse_args()

    run = Path(args.run)
    rows = list(csv.DictReader((run / "calibration/density_vs_loc_recall_full.csv").open()))
    print(f"loaded {len(rows)} frames\n")

    rgb_recall = np.array([float(r["rgb_recall"]) for r in rows])
    c = np.array([float(r["c"]) for r in rows])
    g = np.array([float(r["g"]) for r in rows])
    d = np.array([float(r["d"]) for r in rows])
    f = np.array([float(r["f"]) for r in rows])
    mean_y = np.array([float(r["mean_Y"]) for r in rows])
    n_gt = np.array([int(r["n_gt"]) for r in rows])

    fail = rgb_recall < args.fail_threshold
    print(f"RGB-failure frames (recall < {args.fail_threshold}): {fail.sum()} "
          f"({100*fail.mean():.1f}%)")
    print(f"zero-recall frames: {(rgb_recall==0).sum()} ({100*(rgb_recall==0).mean():.1f}%)\n")

    # ---------------------------------------------- existing features, failure-split
    print("=" * 78)
    print("EXISTING FEATURES: failure frames vs ok frames (AUC = P(failure value < ok value))")
    print("=" * 78)
    print(f"{'feature':<12}{'fail mean':>12}{'ok mean':>12}{'AUC':>8}  interpretation")
    print("-" * 70)
    existing = {"c": c, "g": g, "d": d, "f": f, "mean_Y": mean_y, "n_gt": n_gt}
    for name, arr in existing.items():
        auc = mannwhitney_auc(arr[fail], arr[~fail])
        tag = ("near-random" if abs(auc-0.5)<0.05 else
               "weak" if abs(auc-0.5)<0.10 else
               "moderate" if abs(auc-0.5)<0.20 else "STRONG")
        print(f"{name:<12}{arr[fail].mean():>12.3f}{arr[~fail].mean():>12.3f}{auc:>8.3f}  {tag}")

    # ---------------------------------------------- NEW: object scale (free, from GT)
    print("\ncomputing object-scale features from ground truth (no inference, reading tracks.npy)...")
    seq_cache = {}
    box_median = np.full(len(rows), np.nan)
    box_min = np.full(len(rows), np.nan)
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
        tracks = seq.boxes_for_frame(int(r["frame_idx"]))
        bm, bmin, _ = box_scale_features(tracks)
        box_median[i] = bm
        box_min[i] = bmin
    for s in seq_cache.values():
        if s is not None:
            s.close()
    print("done\n")

    print("=" * 78)
    print("NEW: object scale (free from GT boxes) - failure vs ok")
    print("=" * 78)
    for name, arr in [("box_diag_median", box_median), ("box_diag_min", box_min)]:
        auc = mannwhitney_auc(arr[fail], arr[~fail])
        tag = ("near-random" if abs(auc-0.5)<0.05 else
               "weak" if abs(auc-0.5)<0.10 else
               "moderate" if abs(auc-0.5)<0.20 else "STRONG")
        print(f"{name:<18}fail_mean={np.nanmean(arr[fail]):>8.2f}  "
              f"ok_mean={np.nanmean(arr[~fail]):>8.2f}  AUC={auc:.3f}  {tag}")

    # ---------------------------------------------- summary ranking
    print("\n" + "=" * 78)
    print("RANKED by |AUC - 0.5| (distance from random)")
    print("=" * 78)
    all_feats = {**existing, "box_diag_median": box_median, "box_diag_min": box_min}
    ranked = sorted(all_feats.items(), key=lambda kv: -abs(mannwhitney_auc(kv[1][fail], kv[1][~fail]) - 0.5))
    for name, arr in ranked:
        auc = mannwhitney_auc(arr[fail], arr[~fail])
        print(f"  {name:<18} AUC={auc:.3f}  |delta|={abs(auc-0.5):.3f}")

    # -------------------------------------------------------------- figure
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), dpi=160)
    feats_fig = [("c", c), ("g", g), ("d", d), ("f", f),
                ("mean_Y", mean_y), ("n_gt", n_gt.astype(float)),
                ("box_diag_median", box_median), ("box_diag_min", box_min)]
    for ax, (name, arr) in zip(axes.flat, feats_fig):
        valid = np.isfinite(arr)
        fv, ov = arr[fail & valid], arr[~fail & valid]
        if len(fv) < 3 or len(ov) < 3:
            ax.set_title(f"{name}: insufficient data"); continue
        parts = ax.violinplot([ov, fv], positions=[0, 1], showmeans=True, showextrema=False)
        for pc, col in zip(parts['bodies'], ["#2f6fb5", "#c0392b"]):
            pc.set_facecolor(col); pc.set_alpha(0.6)
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"OK\n(n={len(ov)})", f"RGB fails\n(n={len(fv)})"], fontsize=8.5)
        auc = mannwhitney_auc(fv, ov)
        ax.set_title(f"{name}  (AUC={auc:.3f})", fontsize=10, weight="bold")
        ax.tick_params(labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    fig.suptitle(f"What's different about frames where RGB recall < {args.fail_threshold}? "
                f"(n_fail={fail.sum()}, n_ok={(~fail).sum()})", fontsize=13, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = run / "figures" / "rgb_failure_search.png"
    fig.savefig(out_png, facecolor="white", bbox_inches="tight")
    print(f"\nwrote {out_png}")


if __name__ == "__main__":
    main()
