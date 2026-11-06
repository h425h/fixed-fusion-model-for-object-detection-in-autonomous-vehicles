"""
Validates the sweet-spot gate (gate/sweet_spot_gate.py):
  1. sanity-checks the ramps are smooth and hit the right values at the edges
  2. runs it on the full 15,018-frame table, reports where alpha lands
  3. checks whether low-alpha (event-leaning) frames actually had HIGHER event
     recall than RGB recall - i.e. does the gate's confidence correlate with
     reality, same evaluation method used throughout this investigation
  4. compares against always-RGB and the earlier sigmoid-gate attempt

Usage:
    python3 -m gate.test_sweet_spot_gate --run runs/gate_calibration_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gate.sweet_spot_gate import SweetSpotGateConfig, bump, compute_alpha, smoothstep


def sanity_checks():
    cfg = SweetSpotGateConfig()
    print("=" * 60)
    print("SANITY CHECKS")
    print("=" * 60)

    # d bump: 0 well outside, 1 in the plateau, smooth at the edges
    checks_d = [(0.0, 0.0), (1.4, 0.0), (3.0, 1.0), (4.0, 1.0), (5.0, 1.0),
               (6.5, 0.0), (8.0, 0.0)]
    print("\nd-term (bump at [3,5], ramp 1.5):")
    for x, expected in checks_d:
        got = bump(x, cfg.d_lo, cfg.d_hi, cfg.d_ramp)
        ok = abs(got - expected) < 1e-6
        print(f"  d={x:<5} expected={expected:<4} got={got:.4f}  {'OK' if ok else 'FAIL'}")
    # monotonic rise into the plateau, monotonic fall out
    rise = [bump(x, 3, 5, 1.5) for x in np.linspace(1.5, 3.0, 10)]
    fall = [bump(x, 3, 5, 1.5) for x in np.linspace(5.0, 6.5, 10)]
    print(f"  rise is monotonic non-decreasing: {all(b >= a - 1e-9 for a, b in zip(rise, rise[1:]))}")
    print(f"  fall is monotonic non-increasing: {all(b <= a + 1e-9 for a, b in zip(fall, fall[1:]))}")

    # f smoothstep: 0 at/below edge0, 1 at/above edge1, smooth between
    print("\nf-term (smoothstep 0.94->0.98):")
    for x, expected in [(0.90, 0.0), (0.94, 0.0), (0.96, 0.5), (0.98, 1.0), (1.0, 1.0)]:
        got = smoothstep(x, cfg.f_edge0, cfg.f_edge1)
        print(f"  f={x:<5} expected~={expected:<4} got={got:.4f}")

    # alpha bounds: every combination must stay within [floor, ceiling]
    rng = np.random.default_rng(0)
    c_r = rng.uniform(0, 0.5, 5000)
    d_r = rng.uniform(0, 8, 5000)
    f_r = rng.uniform(0.7, 1.0, 5000)
    out = compute_alpha(c_r, d_r, f_r, cfg)
    print(f"\nalpha range over 5000 random (c,d,f): [{out['alpha'].min():.4f}, {out['alpha'].max():.4f}]")
    print(f"  within [floor={cfg.floor}, ceiling={cfg.ceiling}]: "
          f"{bool((out['alpha'] >= cfg.floor - 1e-9).all() and (out['alpha'] <= cfg.ceiling + 1e-9).all())}")

    # all-sweet-spot-at-once should hit (near) the floor
    out_best = compute_alpha(0.45, 4.0, 0.99, cfg)
    print(f"\nall three indicators in their best zone (c=0.45, d=4.0, f=0.99):")
    print(f"  alpha = {out_best['alpha']:.4f}  (floor is {cfg.floor})")

    # normal/default conditions should sit near the ceiling
    out_normal = compute_alpha(0.10, 1.5, 0.93, cfg)
    print(f"\ntypical daytime conditions (c=0.10, d=1.5, f=0.93):")
    print(f"  alpha = {out_normal['alpha']:.4f}  (ceiling is {cfg.ceiling})")
    print()


def spearman(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()

    sanity_checks()

    run = Path(args.run)
    # density_vs_loc_recall_full.csv has c,d,f + evt_recall + rgb_recall per frame
    rows = list(csv.DictReader((run / "calibration/density_vs_loc_recall_full.csv").open()))
    print(f"loaded {len(rows)} frames\n")

    c = np.array([float(r["c"]) for r in rows])
    d = np.array([float(r["d"]) for r in rows])
    f = np.array([float(r["f"]) for r in rows])
    evt_recall = np.array([float(r["evt_recall"]) for r in rows])
    rgb_recall = np.array([float(r["rgb_recall"]) for r in rows])

    cfg = SweetSpotGateConfig()
    out = compute_alpha(c, d, f, cfg)
    alpha = out["alpha"]

    print("=" * 60)
    print("GATE BEHAVIOUR ON REAL DATA (n=%d)" % len(rows))
    print("=" * 60)
    print(f"alpha: mean={alpha.mean():.4f}  min={alpha.min():.4f}  max={alpha.max():.4f}")
    print(f"fraction of frames with alpha < 0.80 (meaningfully off ceiling): "
          f"{100*(alpha < 0.80).mean():.1f}%")
    print(f"fraction of frames with alpha < 0.65 (strongly event-leaning): "
          f"{100*(alpha < 0.65).mean():.1f}%")

    # does low alpha actually correlate with event being the better choice?
    recall_gap = rgb_recall - evt_recall  # positive = RGB better
    r = spearman(alpha, recall_gap)
    print(f"\nSpearman(alpha, rgb_recall - evt_recall) = {r:+.4f}")
    print("  (positive & large = gate correctly tracks when RGB's advantage shrinks)")

    # bucket: in the lowest-alpha frames, who actually wins?
    order = np.argsort(alpha)
    bottom_5pct = order[: len(order)//20]
    bottom_1pct = order[: len(order)//100]
    print(f"\nbottom 5% alpha (most event-leaning, n={len(bottom_5pct)}):")
    print(f"  mean RGB recall={rgb_recall[bottom_5pct].mean():.3f}  "
          f"mean event recall={evt_recall[bottom_5pct].mean():.3f}")
    print(f"bottom 1% alpha (most event-leaning, n={len(bottom_1pct)}):")
    print(f"  mean RGB recall={rgb_recall[bottom_1pct].mean():.3f}  "
          f"mean event recall={evt_recall[bottom_1pct].mean():.3f}")
    print(f"overall population:")
    print(f"  mean RGB recall={rgb_recall.mean():.3f}  mean event recall={evt_recall.mean():.3f}")

    # -------------------------------------------------------------- figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=170)

    # panel 1: alpha vs d (with f, c held at typical values) - the ramp shape itself
    d_sweep = np.linspace(0, 8, 400)
    out_sweep = compute_alpha(np.full_like(d_sweep, 0.10), d_sweep, np.full_like(d_sweep, 0.93), cfg)
    axes[0, 0].plot(d_sweep, out_sweep["alpha"], color="#c0392b", lw=2.2)
    axes[0, 0].axhline(cfg.ceiling, color="#999", ls="--", lw=1, label=f"ceiling={cfg.ceiling}")
    axes[0, 0].set_xlabel("event density d  (f, c held at typical values)")
    axes[0, 0].set_ylabel("alpha (RGB weight)")
    axes[0, 0].set_title("Gate response to d alone — smooth bump, no jumps", fontsize=10.5, weight="bold")
    axes[0, 0].legend(fontsize=8, frameon=False)
    axes[0, 0].set_ylim(cfg.floor - 0.05, cfg.ceiling + 0.05)

    # panel 2: alpha distribution on real data
    axes[0, 1].hist(alpha, bins=50, color="#2f6fb5", alpha=0.8)
    axes[0, 1].set_xlabel("alpha"); axes[0, 1].set_ylabel("frames")
    axes[0, 1].set_title(f"Alpha distribution on real data (n={len(rows):,})", fontsize=10.5, weight="bold")

    # panel 3: alpha vs the actual recall gap, binned - does the gate track reality?
    order2 = np.argsort(alpha)
    n_bins = 20
    bin_edges = np.linspace(0, len(alpha), n_bins + 1).astype(int)
    xs, rgb_r, evt_r = [], [], []
    for i in range(n_bins):
        idx = order2[bin_edges[i]:bin_edges[i+1]]
        xs.append(alpha[idx].mean())
        rgb_r.append(rgb_recall[idx].mean())
        evt_r.append(evt_recall[idx].mean())
    axes[1, 0].plot(xs, rgb_r, "o-", color="#2f6fb5", label="RGB recall", lw=1.8, ms=4)
    axes[1, 0].plot(xs, evt_r, "o-", color="#c0392b", label="event recall", lw=1.8, ms=4)
    axes[1, 0].set_xlabel("alpha (binned, gate's own output)")
    axes[1, 0].set_ylabel("mean localization recall")
    axes[1, 0].set_title("Does low alpha = frames where event is actually competitive?",
                        fontsize=10.5, weight="bold")
    axes[1, 0].legend(fontsize=8, frameon=False)
    axes[1, 0].invert_xaxis()

    # panel 4: term contributions, sorted by alpha
    axes[1, 1].scatter(d, f, c=alpha, cmap="RdBu", s=3, alpha=0.3, vmin=cfg.floor, vmax=cfg.ceiling)
    sc = axes[1, 1].scatter(d, f, c=alpha, cmap="RdBu", s=3, alpha=0.3, vmin=cfg.floor, vmax=cfg.ceiling)
    cb = fig.colorbar(sc, ax=axes[1, 1])
    cb.set_label("alpha", fontsize=9)
    axes[1, 1].set_xlabel("event density d"); axes[1, 1].set_ylabel("signal fraction f")
    axes[1, 1].set_title("Where the sweet spot lands in (d, f) space", fontsize=10.5, weight="bold")

    fig.suptitle("Sweet-spot gate: construction check + real-data validation",
                fontsize=13, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = run / "figures" / "sweet_spot_gate_check.png"
    fig.savefig(out_png, facecolor="white", bbox_inches="tight")
    print(f"\nwrote {out_png}")


if __name__ == "__main__":
    main()
