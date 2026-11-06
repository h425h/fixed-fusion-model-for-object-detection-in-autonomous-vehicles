"""
Three things on the full 15,018-frame scoring:

1. Shape check on d (event density) and f (signal fraction) vs event
   localization recall - does the apparent peak/fall-off in d survive at full
   scale, or was it small-n noise in the 2,100-frame subset? Linear vs
   quadratic fit, same method as test_density_vs_loc_recall.py.

2. Same shape check on c (clipped fraction) vs event recall - the user
   noticed c's binned curve resembles a mirrored/concave-up version of d's.
   Worth checking directly rather than assuming from eyeballing.

3. NEW: does RGB have an analogous "texture" signal that predicts RGB's own
   localization recall, the way d/f predict event's? c and g are exposure/
   contrast statistics, not texture - texture specifically means spatial detail
   (edges/gradients), which event cameras structurally cannot see but RGB can.
   Adds a real texture statistic (mean gradient magnitude via Sobel) and tests
   it against rgb_recall, the direct analogue of the d/f-vs-evt_recall test.

Usage:
    python3 -m gate.test_full_shape_and_texture \
        --run runs/gate_calibration_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import argparse
import csv
import time
import warnings
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gate.io import find_sequence
from gate.metrics import to_luma

warnings.filterwarnings("ignore")


def spearman(x: np.ndarray, y: np.ndarray) -> float:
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


def shape_test(x: np.ndarray, y: np.ndarray, label: str) -> dict:
    """Linear vs quadratic fit - does a real interior peak/trough exist?"""
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]

    lin = np.polyfit(xv, yv, 1)
    r2_lin = 1 - np.sum((yv - np.polyval(lin, xv)) ** 2) / np.sum((yv - yv.mean()) ** 2)

    quad = np.polyfit(xv, yv, 2)
    r2_quad = 1 - np.sum((yv - np.polyval(quad, xv)) ** 2) / np.sum((yv - yv.mean()) ** 2)

    a, b, c = quad
    vertex_x = -b / (2 * a) if abs(a) > 1e-12 else float("nan")
    in_range = xv.min() <= vertex_x <= xv.max()
    opens_down = a < 0

    if (r2_quad - r2_lin) < 0.005:
        shape = "quadratic adds ~nothing -> effectively monotonic/flat"
    elif opens_down and in_range:
        shape = f"REAL interior PEAK near x={vertex_x:.3f} (concave down)"
    elif (not opens_down) and in_range:
        shape = f"REAL interior TROUGH near x={vertex_x:.3f} (concave up)"
    else:
        shape = "quadratic fits better but no interior extremum in range (edge effect)"

    print(f"  {label:<40} r2_lin={r2_lin:.4f}  r2_quad={r2_quad:.4f}  "
          f"delta={r2_quad-r2_lin:+.4f}  vertex_x={vertex_x:.3f}")
    print(f"    -> {shape}")
    return {"r2_lin": r2_lin, "r2_quad": r2_quad, "vertex_x": vertex_x,
            "opens_down": opens_down, "in_range": in_range, "shape": shape}


def binned(x, y, n_bins, pct_clip=(0.5, 99.5)):
    lo, hi = np.percentile(x, pct_clip)
    edges = np.linspace(lo, hi, n_bins + 1)
    centres, rates, ci_los, ci_his, ns = [], [], [], [], []
    for i in range(n_bins):
        b_lo, b_hi = edges[i], edges[i + 1]
        m = (x >= b_lo) & (x < b_hi if i < n_bins - 1 else x <= b_hi)
        n = int(m.sum())
        if n < 3:
            continue
        rate = y[m].mean()
        ci_lo, ci_hi = wilson_ci(y[m].sum(), n)
        centres.append((b_lo + b_hi) / 2); rates.append(rate)
        ci_los.append(rate - ci_lo); ci_his.append(ci_hi - rate); ns.append(n)
    return np.array(centres), np.array(rates), np.array(ci_los), np.array(ci_his), np.array(ns)


def mean_gradient_magnitude(rgb: np.ndarray) -> float:
    """
    A genuine texture statistic: mean Sobel gradient magnitude on luma.
    This is spatial detail - edges, surface patterning - which is exactly the
    kind of information RGB has and events structurally cannot capture (events
    only fire on TEMPORAL brightness change, not static spatial texture).
    Different from g (contrast range, a brightness-histogram spread) and
    different from c (clipped-pixel exposure failure).
    """
    y = to_luma(rgb).astype(np.float32)
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return float(mag.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n-bins", type=int, default=20)
    ap.add_argument("--texture-stride", type=int, default=1,
                    help="compute texture on every Nth frame (1=all 15018)")
    args = ap.parse_args()

    run = Path(args.run)
    rows = list(csv.DictReader((run / "calibration/density_vs_loc_recall_full.csv").open()))
    print(f"loaded {len(rows)} fully-scored frames\n")

    evt_recall = np.array([float(r["evt_recall"]) for r in rows])
    rgb_recall = np.array([float(r["rgb_recall"]) for r in rows])
    c = np.array([float(r["c"]) for r in rows])
    g = np.array([float(r["g"]) for r in rows])
    d = np.array([float(r["d"]) for r in rows])
    f = np.array([float(r["f"]) for r in rows])

    print(f"event recall: mean={evt_recall.mean():.3f}  rgb recall: mean={rgb_recall.mean():.3f}\n")

    # ================================================================
    # PART 1 - d and f shape check at full scale (does the peak survive?)
    # ================================================================
    print("=" * 78)
    print("PART 1: shape check at FULL scale (n=15,018) - does the d-peak survive?")
    print("=" * 78)
    print(f"Spearman r:  d vs evt_recall = {spearman(d, evt_recall):+.4f}   "
          f"f vs evt_recall = {spearman(f, evt_recall):+.4f}")
    print(f"             c vs evt_recall = {spearman(c, evt_recall):+.4f}   "
          f"(user's question: does c mirror d's shape?)\n")

    shapes = {}
    shapes["d"] = shape_test(d, evt_recall, "event density (d) vs event recall")
    shapes["f"] = shape_test(f, evt_recall, "signal fraction (f) vs event recall")
    shapes["c_vs_evt"] = shape_test(c, evt_recall, "clipped fraction (c) vs EVENT recall")

    # ================================================================
    # PART 2 - RGB side: does clipped fraction / contrast predict RGB's OWN recall?
    # the direct analogue of the d/f -> evt_recall test, but for RGB -> rgb_recall
    # ================================================================
    print("\n" + "=" * 78)
    print("PART 2: do RGB-side stats (c, g) predict RGB's OWN localization recall?")
    print("        (direct analogue of d/f predicting event's own recall)")
    print("=" * 78)
    print(f"Spearman r:  c vs rgb_recall = {spearman(c, rgb_recall):+.4f}   "
          f"g vs rgb_recall = {spearman(g, rgb_recall):+.4f}")
    shapes["c_vs_rgb"] = shape_test(c, rgb_recall, "clipped fraction (c) vs RGB's OWN recall")
    shapes["g_vs_rgb"] = shape_test(g, rgb_recall, "contrast range (g) vs RGB's OWN recall")

    # ================================================================
    # PART 3 - NEW: a real texture statistic (Sobel gradient magnitude)
    # ================================================================
    print("\n" + "=" * 78)
    print("PART 3: texture (Sobel gradient magnitude) vs RGB's own recall - NEW")
    print("=" * 78)
    print("computing mean gradient magnitude per frame (reads RGB images again)...")

    seq_cache = {}
    texture = np.full(len(rows), np.nan)
    t0 = time.time()
    for i, r in enumerate(rows[::args.texture_stride]):
        idx_global = i * args.texture_stride
        sname = r["sequence"]
        if sname not in seq_cache:
            try:
                seq_cache[sname] = find_sequence(sname)
            except FileNotFoundError:
                seq_cache[sname] = None
        seq = seq_cache[sname]
        if seq is None:
            continue
        try:
            rgb = seq.load_rgb(int(r["frame_idx"]))
        except Exception:
            continue
        texture[idx_global] = mean_gradient_magnitude(rgb)
        if (i + 1) % 3000 == 0:
            print(f"  {i+1}/{len(rows)//args.texture_stride}  ({time.time()-t0:.0f}s)")
    for s in seq_cache.values():
        if s is not None:
            s.close()
    print(f"computed texture for {np.isfinite(texture).sum()} frames in {time.time()-t0:.0f}s\n")

    valid = np.isfinite(texture)
    print(f"Spearman r:  texture vs rgb_recall = {spearman(texture[valid], rgb_recall[valid]):+.4f}")
    print(f"             texture vs evt_recall = {spearman(texture[valid], evt_recall[valid]):+.4f}  "
          f"(control: should be weaker/unrelated)")
    print(f"             texture vs mean_Y     = "
          f"{spearman(texture[valid], np.array([float(r['mean_Y']) for r in rows])[valid]):+.4f}  "
          f"(control: is texture just re-measuring brightness?)")
    shapes["texture_vs_rgb"] = shape_test(texture[valid], rgb_recall[valid],
                                          "texture (Sobel) vs RGB's OWN recall")

    # ================================================================
    # FIGURE - 2x3 grid: top row = d/f/c vs event recall, bottom row = c/g/texture vs rgb recall
    # ================================================================
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=170)

    panels_top = [
        ("d", d, evt_recall, "event density  d  (events/pixel)", "event localization recall", "#c0392b"),
        ("f", f, evt_recall, "signal fraction  f", "event localization recall", "#c0392b"),
        ("c_evt", c, evt_recall, "clipped fraction  c", "event localization recall", "#c0392b"),
    ]
    panels_bot = [
        ("c_rgb", c, rgb_recall, "clipped fraction  c", "RGB localization recall", "#2f6fb5"),
        ("g_rgb", g, rgb_recall, "contrast range  g", "RGB localization recall", "#2f6fb5"),
        ("texture", texture[valid], rgb_recall[valid], "texture: mean |gradient|  (Sobel)",
         "RGB localization recall", "#2f6fb5"),
    ]

    for ax, (key, x, y, xl, yl, col) in zip(axes[0], panels_top):
        cx, cr, elo, ehi, ns = binned(x, y, args.n_bins)
        ax.errorbar(cx, cr, yerr=[elo, ehi], fmt="o-", color=col, capsize=2.5, ms=4.5, lw=1.6,
                   ecolor=col, alpha=0.9, elinewidth=1)
        ax2 = ax.twinx()
        ax2.bar(cx, ns, width=(cx[1]-cx[0])*0.85 if len(cx) > 1 else 1, color="#ccc", alpha=0.3, zorder=0)
        ax2.set_ylabel("n frames", fontsize=7.5, color="#999"); ax2.tick_params(labelsize=7, colors="#999")
        ax2.spines["top"].set_visible(False)
        r = spearman(x, y)
        ax.set_xlabel(xl, fontsize=9.5); ax.set_ylabel(yl, fontsize=9)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"r = {r:+.3f}", fontsize=10.5, weight="bold")
        ax.grid(axis="y", color="#eee", lw=0.7, zorder=0)
        ax.set_zorder(ax2.get_zorder()+1); ax.patch.set_visible(False)
        for s in ("top", "right"): ax.spines[s].set_visible(False)

    for ax, (key, x, y, xl, yl, col) in zip(axes[1], panels_bot):
        cx, cr, elo, ehi, ns = binned(x, y, args.n_bins)
        ax.errorbar(cx, cr, yerr=[elo, ehi], fmt="o-", color=col, capsize=2.5, ms=4.5, lw=1.6,
                   ecolor=col, alpha=0.9, elinewidth=1)
        ax2 = ax.twinx()
        ax2.bar(cx, ns, width=(cx[1]-cx[0])*0.85 if len(cx) > 1 else 1, color="#ccc", alpha=0.3, zorder=0)
        ax2.set_ylabel("n frames", fontsize=7.5, color="#999"); ax2.tick_params(labelsize=7, colors="#999")
        ax2.spines["top"].set_visible(False)
        r = spearman(x, y)
        ax.set_xlabel(xl, fontsize=9.5); ax.set_ylabel(yl, fontsize=9)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"r = {r:+.3f}", fontsize=10.5, weight="bold")
        ax.grid(axis="y", color="#eee", lw=0.7, zorder=0)
        ax.set_zorder(ax2.get_zorder()+1); ax.patch.set_visible(False)
        for s in ("top", "right"): ax.spines[s].set_visible(False)

    fig.suptitle(f"Top: event-side stats vs EVENT recall  |  Bottom: RGB-side stats vs RGB recall  "
                f"(n={len(rows):,} frames, full scale)", fontsize=13, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = run / "figures" / "full_scale_shape_and_texture.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor="white", bbox_inches="tight")
    print(f"\nwrote {out_png}")

    out_csv = run / "calibration" / "texture_vs_recall.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sequence", "frame_idx", "c", "g", "d", "f", "texture",
                    "evt_recall", "rgb_recall", "mean_Y"])
        for i, r in enumerate(rows):
            w.writerow([r["sequence"], r["frame_idx"], r["c"], r["g"], r["d"], r["f"],
                       texture[i] if np.isfinite(texture[i]) else "",
                       r["evt_recall"], r["rgb_recall"], r["mean_Y"]])
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
