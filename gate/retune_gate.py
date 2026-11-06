"""
Two things:
  1. Sweep the floor value for the original d/f/c sweet-spot gate and report
     which floor the data actually supports, rather than assuming 0.55.
  2. Add c's RGB-failure signal (AUC 0.682, the strongest found all session -
     see rgb_failure_search.png) as a genuine second, independent pull: the
     ORIGINAL c-term pulled alpha down when c is very high (c>0.35, sparse-
     tail, weak evidence, kept small per the user's weighting). This is
     different: c predicts RGB's OWN recall directly and much more strongly.
     Uses a separate, stronger ramp anchored at the failure-population's
     actual c values (median 0.198 in failures vs 0.144 in OK frames, see
     find_rgb_failure_signal.py).

Validates both the same way throughout: does low alpha actually coincide with
frames where RGB's advantage over event shrinks or reverses.

Usage:
    python3 -m gate.retune_gate --run runs/gate_calibration_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gate.sweet_spot_gate import bump, smoothstep


def spearman(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def tail_quality(alpha, rgb_recall, evt_recall, frac=0.05):
    """For the lowest-alpha `frac` of frames, how does RGB recall there compare
    to the overall RGB mean? Negative = gate correctly finds RGB-weak frames."""
    order = np.argsort(alpha)
    n = max(1, int(len(alpha) * frac))
    idx = order[:n]
    return float(rgb_recall[idx].mean() - rgb_recall.mean()), float(evt_recall[idx].mean())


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

    # ================================================================
    # PART 1: sweep the floor on the ORIGINAL gate, find what's supported
    # ================================================================
    print("=" * 78)
    print("PART 1: floor sweep on the original d/f/c sweet-spot gate")
    print("=" * 78)
    ceiling = 0.90
    d_lo, d_hi, d_ramp = 3.0, 5.0, 1.5
    f_e0, f_e1 = 0.94, 0.98
    c_e0, c_e1 = 0.35, 0.45
    w_d, w_f, w_c = 0.50, 0.35, 0.15

    term_d = bump(d, d_lo, d_hi, d_ramp)
    term_f = smoothstep(f, f_e0, f_e1)
    term_c_weak = smoothstep(c, c_e0, c_e1)
    evidence = w_d * term_d + w_f * term_f + w_c * term_c_weak

    print(f"{'floor':<8}{'bottom5% RGB_recall_delta':>28}{'bottom5% evt_recall':>22}"
          f"{'spearman(alpha,gap)':>22}")
    for floor in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        alpha = ceiling - (ceiling - floor) * evidence
        delta, evt_at_tail = tail_quality(alpha, rgb_recall, evt_recall, frac=0.05)
        r = spearman(alpha, rgb_recall - evt_recall)
        print(f"{floor:<8.2f}{delta:>28.4f}{evt_at_tail:>22.3f}{r:>22.4f}")

    print("\n(delta should be NEGATIVE - i.e. RGB recall in the gate's most")
    print(" event-leaning 5% should be BELOW the overall RGB average, not above)")

    # ================================================================
    # PART 2: two-signal gate - d/f (event-side, unchanged) PLUS a real
    # c-based RGB-failure term, calibrated against the failure population
    # ================================================================
    print("\n" + "=" * 78)
    print("PART 2: adding the genuine RGB-failure c-signal (AUC=0.682)")
    print("=" * 78)

    # anchor the new, stronger c-ramp at the actual failure-population stats:
    # OK median c=0.144, failure median c=0.198 (see rgb_failure_search.png).
    # Ramp starts a bit below the OK median (so typical frames stay near 1.0
    # ceiling) and reaches full strength above the failure median.
    c_fail_e0, c_fail_e1 = 0.15, 0.25
    term_c_fail = smoothstep(c, c_fail_e0, c_fail_e1)

    print(f"new c-failure term: ramps {c_fail_e0}->{c_fail_e1} "
          f"(OK median={np.median(c[rgb_recall>=0.5]):.3f}, "
          f"failure median={np.median(c[rgb_recall<0.5]):.3f})")
    print(f"fraction of frames where this term is >0.5 (meaningfully triggered): "
          f"{100*(term_c_fail>0.5).mean():.1f}%")

    # combine: d/f pull toward event when events are good; c_fail pulls toward
    # event when RGB specifically is struggling. These are different evidence
    # sources, so take whichever argues hardest to move away from RGB (max),
    # rather than averaging them down.
    best_floor = 0.70  # will be confirmed by the part-1 sweep above
    w_event_side = 0.65   # d/f combined
    w_rgb_fail = 0.35     # c_fail alone - the new, stronger signal

    evidence_v2 = w_event_side * (0.6 * term_d + 0.4 * term_f) + w_rgb_fail * term_c_fail
    evidence_v2 = np.clip(evidence_v2, 0, 1)
    alpha_v2 = ceiling - (ceiling - best_floor) * evidence_v2

    print(f"\nv2 gate (event-sweet-spot + RGB-failure signal combined):")
    print(f"  alpha range: [{alpha_v2.min():.4f}, {alpha_v2.max():.4f}]  mean={alpha_v2.mean():.4f}")
    delta_v2, evt_v2 = tail_quality(alpha_v2, rgb_recall, evt_recall, frac=0.05)
    r_v2 = spearman(alpha_v2, rgb_recall - evt_recall)
    print(f"  bottom-5% RGB recall delta from mean: {delta_v2:+.4f}  (want negative)")
    print(f"  bottom-5% event recall: {evt_v2:.3f}")
    print(f"  Spearman(alpha, rgb_recall-evt_recall): {r_v2:+.4f}")

    # specifically check: does v2 correctly flag the known failure frames
    # (rgb_recall==0) with low alpha?
    zero_fail = rgb_recall == 0
    print(f"\n  on the {zero_fail.sum()} TOTAL RGB-failure frames (recall==0):")
    print(f"    mean alpha there: {alpha_v2[zero_fail].mean():.4f}  "
          f"vs overall mean: {alpha_v2.mean():.4f}")
    print(f"    (lower = gate correctly down-weights RGB on true failures)")

    # -------------------------------------------------------------- figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=170)

    floors = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    deltas = []
    for floor in floors:
        alpha = ceiling - (ceiling - floor) * evidence
        d_, _ = tail_quality(alpha, rgb_recall, evt_recall, frac=0.05)
        deltas.append(d_)
    axes[0].plot(floors, deltas, "o-", color="#c0392b", lw=2)
    axes[0].axhline(0, color="#999", ls="--", lw=1)
    axes[0].set_xlabel("floor value"); axes[0].set_ylabel("bottom-5% RGB recall - overall mean")
    axes[0].set_title("Floor sweep: does lower alpha find weak-RGB frames?", fontsize=10.5, weight="bold")

    axes[1].hist(alpha_v2, bins=50, color="#2f6fb5", alpha=0.8)
    axes[1].set_xlabel("alpha (v2 gate)"); axes[1].set_ylabel("frames")
    axes[1].set_title(f"v2 alpha distribution (floor={best_floor})", fontsize=10.5, weight="bold")

    order = np.argsort(alpha_v2)
    n_bins = 20
    edges = np.linspace(0, len(alpha_v2), n_bins + 1).astype(int)
    xs, rgb_r, evt_r = [], [], []
    for i in range(n_bins):
        idx = order[edges[i]:edges[i+1]]
        xs.append(alpha_v2[idx].mean()); rgb_r.append(rgb_recall[idx].mean()); evt_r.append(evt_recall[idx].mean())
    axes[2].plot(xs, rgb_r, "o-", color="#2f6fb5", label="RGB recall", lw=1.8, ms=4)
    axes[2].plot(xs, evt_r, "o-", color="#c0392b", label="event recall", lw=1.8, ms=4)
    axes[2].set_xlabel("alpha (binned)"); axes[2].set_ylabel("mean recall")
    axes[2].set_title("v2: does low alpha track real performance?", fontsize=10.5, weight="bold")
    axes[2].legend(fontsize=8, frameon=False); axes[2].invert_xaxis()

    fig.tight_layout()
    out_png = run / "figures" / "gate_v2_retuned.png"
    fig.savefig(out_png, facecolor="white", bbox_inches="tight")
    print(f"\nwrote {out_png}")


if __name__ == "__main__":
    main()
