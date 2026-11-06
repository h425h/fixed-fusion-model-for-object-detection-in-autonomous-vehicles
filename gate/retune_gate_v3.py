"""
Tries several weightings of the combined gate (event sweet-spot from d/f, plus
the RGB-failure signal from c) and a version that also adds box_diag_median
(object scale) as a third, independent term. Scores each the same way as
everything else in this investigation: does low alpha land on frames where
RGB's recall advantage over event actually shrinks.

Usage:
    python3 -m gate.retune_gate_v3 --run runs/gate_calibration_YYYYmmdd_HHMMSS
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
from gate.sweet_spot_gate import bump, smoothstep

warnings.filterwarnings("ignore")


def spearman(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def tail_report(alpha, rgb_recall, evt_recall, zero_fail, frac=0.05):
    order = np.argsort(alpha)
    n = max(1, int(len(alpha) * frac))
    idx = order[:n]
    delta = float(rgb_recall[idx].mean() - rgb_recall.mean())
    evt_at_tail = float(evt_recall[idx].mean())
    alpha_on_true_fail = float(alpha[zero_fail].mean())
    return delta, evt_at_tail, alpha_on_true_fail


def box_diag_median_per_frame(rows):
    seq_cache = {}
    out = np.full(len(rows), np.nan)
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
        if len(tracks) == 0:
            continue
        x1 = np.clip(tracks["x"].astype(np.float64), 0, 640)
        y1 = np.clip(tracks["y"].astype(np.float64), 0, 480)
        x2 = np.clip(tracks["x"] + tracks["w"], 0, 640)
        y2 = np.clip(tracks["y"] + tracks["h"], 0, 480)
        w, h = x2 - x1, y2 - y1
        keep = (w > 0) & (h > 0)
        if keep.any():
            out[i] = float(np.median(np.hypot(w[keep], h[keep])))
    for s in seq_cache.values():
        if s is not None:
            s.close()
    return out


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
    zero_fail = rgb_recall == 0

    print(f"loaded {len(rows)} frames, {zero_fail.sum()} total RGB failures\n")

    ceiling = 0.90
    floor = 0.65  # kept fixed - part 1 of the previous script showed floor alone doesn't change WHICH frames rank low, only how far
    term_d = bump(d, 3.0, 5.0, 1.5)
    term_f = smoothstep(f, 0.94, 0.98)
    term_c_fail = smoothstep(c, 0.15, 0.25)  # anchored at OK/failure medians found earlier

    print("=" * 90)
    print("WEIGHTING SWEEP: how much should c-failure count vs the d/f event-sweet-spot?")
    print("=" * 90)
    print(f"{'w_c_fail':<10}{'w_event':<10}{'bottom5% RGB delta':>20}{'evt@tail':>10}"
          f"{'alpha@true-fail':>17}{'spearman':>11}")
    event_term = 0.6 * term_d + 0.4 * term_f  # unchanged internal mix of d/f

    configs = []
    for w_c in [0.35, 0.50, 0.65, 0.80, 1.0]:
        w_event = 1.0 - w_c
        evidence = np.clip(w_event * event_term + w_c * term_c_fail, 0, 1)
        alpha = ceiling - (ceiling - floor) * evidence
        delta, evt_tail, alpha_fail = tail_report(alpha, rgb_recall, evt_recall, zero_fail)
        r = spearman(alpha, rgb_recall - evt_recall)
        configs.append((w_c, w_event, delta, evt_tail, alpha_fail, r, alpha))
        print(f"{w_c:<10.2f}{w_event:<10.2f}{delta:>20.4f}{evt_tail:>10.3f}{alpha_fail:>17.4f}{r:>11.4f}")

    print("\n(delta more negative = better: means the gate's most event-leaning")
    print(" 5% of frames genuinely have below-average RGB recall)")
    print("(alpha@true-fail: lower = gate correctly distrusts RGB on total failures)")

    # ================================================================
    # PART 2: add box_diag_median as a third term
    # ================================================================
    print("\n" + "=" * 90)
    print("PART 2: adding box_diag_median (object scale) as a third term")
    print("=" * 90)
    print("computing object scale per frame (free, from GT boxes already on disk)...")
    box_median = box_diag_median_per_frame(rows)
    valid_box = np.isfinite(box_median)
    print(f"  computed for {valid_box.sum()}/{len(rows)} frames\n")

    # small objects -> trust RGB less. AUC was 0.328, meaning SMALL diag = more
    # likely failure, so the term should ramp UP as box size DECREASES.
    # anchor near the failure/ok medians found earlier: fail median=35.5, ok median=45.1
    box_filled = np.where(valid_box, box_median, np.nanmedian(box_median))
    term_box_small = 1.0 - smoothstep(box_filled, 30.0, 45.0)  # 1.0 when small, 0.0 when normal+

    print(f"term_box_small: fraction of frames >0.5 (meaningfully small objects): "
          f"{100*(term_box_small > 0.5).mean():.1f}%")

    best_w_c = max(configs, key=lambda cfg: -cfg[2])[0]  # most negative delta
    print(f"\nusing best w_c_fail from part 1: {best_w_c}")

    print(f"\n{'w_box':<10}{'bottom5% RGB delta':>20}{'evt@tail':>10}"
          f"{'alpha@true-fail':>17}{'spearman':>11}")
    w_event_fixed = 1.0 - best_w_c
    for w_box in [0.0, 0.15, 0.25, 0.35]:
        remaining = 1.0 - w_box
        evidence = np.clip(
            remaining * (w_event_fixed * event_term + best_w_c * term_c_fail) + w_box * term_box_small,
            0, 1
        )
        alpha = ceiling - (ceiling - floor) * evidence
        delta, evt_tail, alpha_fail = tail_report(alpha, rgb_recall, evt_recall, zero_fail)
        r = spearman(alpha, rgb_recall - evt_recall)
        print(f"{w_box:<10.2f}{delta:>20.4f}{evt_tail:>10.3f}{alpha_fail:>17.4f}{r:>11.4f}")

    # ------------------------------------------------------ pick the best overall, make the figure
    best_w_c_val, best_w_event_val = best_w_c, w_event_fixed
    best_evidence_no_box = np.clip(best_w_event_val * event_term + best_w_c_val * term_c_fail, 0, 1)
    alpha_best_no_box = ceiling - (ceiling - floor) * best_evidence_no_box

    best_w_box = 0.25
    best_evidence_box = np.clip(
        (1 - best_w_box) * best_evidence_no_box + best_w_box * term_box_small, 0, 1
    )
    alpha_best_box = ceiling - (ceiling - floor) * best_evidence_box

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=170)
    for ax, alpha, title in [
        (axes[0], alpha_best_no_box, f"Best 2-term gate (w_c_fail={best_w_c_val})"),
        (axes[1], alpha_best_box, f"3-term gate (+ box size, w_box={best_w_box})"),
    ]:
        order = np.argsort(alpha)
        n_bins = 20
        edges = np.linspace(0, len(alpha), n_bins + 1).astype(int)
        xs, rr, er = [], [], []
        for i in range(n_bins):
            idx = order[edges[i]:edges[i+1]]
            xs.append(alpha[idx].mean()); rr.append(rgb_recall[idx].mean()); er.append(evt_recall[idx].mean())
        ax.plot(xs, rr, "o-", color="#2f6fb5", label="RGB recall", lw=1.8, ms=4)
        ax.plot(xs, er, "o-", color="#c0392b", label="event recall", lw=1.8, ms=4)
        ax.set_xlabel("alpha (binned)"); ax.set_ylabel("mean recall")
        ax.set_title(title, fontsize=10.5, weight="bold")
        ax.legend(fontsize=8, frameon=False); ax.invert_xaxis()
        ax.set_ylim(0, 1)

    fig.tight_layout()
    out_png = run / "figures" / "gate_v3_weighted.png"
    fig.savefig(out_png, facecolor="white", bbox_inches="tight")
    print(f"\nwrote {out_png}")


if __name__ == "__main__":
    main()
