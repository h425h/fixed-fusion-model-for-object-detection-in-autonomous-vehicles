"""
Stage 4 (read-only) — range check on corrupted data.

Computes only the four measurements (no model scoring, no labels) on
dynamically-corrupted frames from the calibration sequences, and reports what
fraction fall outside the min-max range seen during calibration.

This NEVER feeds back into any parameter. It is a report, not a tuning step.

Corruption code is vendored read-only from origin/feat/rgb_corruptions
(unmerged at the time of writing) into gate/_vendor/, with exact parameters
preserved: gamma_levels=(1.8,2.8), overexposure scale=(1.4,2.0)/shift=(0.05,0.15),
event dropout=(25%,50%), background noise densities from that module.

Usage:
    python3 -m gate.range_check --run runs/gate_calibration_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gate._vendor.corruptions_rgb import apply_gamma_darkening, apply_overexposure
from gate._vendor.corruptions_events import apply_event_dropout, apply_background_noise
from gate.io import find_sequence
from gate.metrics import compute_all

SEED = 1337
FEATURES = ["c", "g", "d", "f"]

# same 14-sequence calibration set, subsampled for speed (metrics-only, no model)
from gate.build_table import CALIBRATION_SEQUENCES

CORRUPTIONS = {
    "clean": None,
    "rgb_gamma_darkening_s1": ("rgb", lambda img: apply_gamma_darkening(img, severity=1)),
    "rgb_gamma_darkening_s2": ("rgb", lambda img: apply_gamma_darkening(img, severity=2)),
    "rgb_overexposure_s1": ("rgb", lambda img: apply_overexposure(img, severity=1)),
    "rgb_overexposure_s2": ("rgb", lambda img: apply_overexposure(img, severity=2)),
    "event_dropout_s1": ("event", lambda ev, rng: apply_event_dropout(ev, severity=1, rng=rng)),
    "event_dropout_s2": ("event", lambda ev, rng: apply_event_dropout(ev, severity=2, rng=rng)),
    "event_bg_noise_s1": ("event", lambda ev, rng: apply_background_noise(ev, severity=1, rng=rng)),
    "event_bg_noise_s2": ("event", lambda ev, rng: apply_background_noise(ev, severity=2, rng=rng)),
}


def rgb_to_unit_float(rgb_uint8: np.ndarray) -> np.ndarray:
    return rgb_uint8.astype(np.float64) / 255.0


def unit_float_to_rgb(img: np.ndarray) -> np.ndarray:
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stride", type=int, default=8,
                    help="subsample every Nth frame per sequence")
    args = ap.parse_args()

    run = Path(args.run)
    calib_csv = run / "calibration/table.csv"
    out_dir = run / "range_check"
    out_dir.mkdir(parents=True, exist_ok=True)

    calib_rows = list(csv.DictReader(calib_csv.open()))
    calib_range = {}
    for f in FEATURES:
        v = np.array([float(r[f]) for r in calib_rows])
        calib_range[f] = (float(v.min()), float(v.max()))
    print("calibration range:", calib_range)

    rng = random.Random(SEED)
    np_rng = np.random.default_rng(SEED)

    results = {}  # corruption_name -> list of metric dicts
    for cname, spec in CORRUPTIONS.items():
        rows = []
        for seq_name in CALIBRATION_SEQUENCES:
            seq = find_sequence(seq_name)
            n = seq.n_frames
            for idx in range(1, n, args.stride):
                rgb = seq.load_rgb(idx)
                events = seq.events_for_frame(idx)

                if spec is not None:
                    modality, fn = spec
                    if modality == "rgb":
                        unit = rgb_to_unit_float(rgb)
                        rgb = unit_float_to_rgb(fn(unit))
                    else:
                        events = fn(events, np_rng)

                m = compute_all(rgb, events)
                rows.append({"sequence": seq_name, "frame_idx": idx,
                            **{f: m[f] for f in FEATURES}})
            seq.close()
        results[cname] = rows
        print(f"{cname}: {len(rows)} frames")

    # ---------------------------------------------------------- out-of-range table
    oor_table = []
    for cname, rows in results.items():
        if cname == "clean":
            continue
        row = {"corruption": cname, "n_frames": len(rows)}
        for f in FEATURES:
            v = np.array([r[f] for r in rows])
            lo, hi = calib_range[f]
            oor = np.count_nonzero((v < lo) | (v > hi))
            row[f"{f}_frac_out_of_range"] = round(oor / len(rows), 4)
        oor_table.append(row)

    with open(out_dir / "out_of_range.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(oor_table[0].keys()))
        w.writeheader(); w.writerows(oor_table)

    print("\nout-of-range fractions:")
    for row in oor_table:
        print(" ", row["corruption"], {k: v for k, v in row.items()
                                        if k.endswith("_frac_out_of_range")})

    # ------------------------------------------------------------------- figures
    for f in FEATURES:
        fig, ax = plt.subplots(figsize=(9, 5), dpi=180)
        clean_v = np.array([r[f] for r in results["clean"]])
        lo, hi = np.percentile(clean_v, [0.5, 99.5])
        pad = (hi - lo) * 0.3
        bins = np.linspace(lo - pad, hi + pad, 70)
        ax.hist(clean_v, bins=bins, alpha=0.55, color="#2f6fb5", label="clean (calibration)")

        cal_lo, cal_hi = calib_range[f]
        ax.axvline(cal_lo, color="#333", ls="--", lw=1.2)
        ax.axvline(cal_hi, color="#333", ls="--", lw=1.2, label="calibration min/max")

        colors = plt.cm.autumn(np.linspace(0.1, 0.9, len(CORRUPTIONS) - 1))
        for (cname, rows), col in zip(
            [(k, v) for k, v in results.items() if k != "clean"], colors
        ):
            v = np.array([r[f] for r in rows])
            ax.hist(v, bins=bins, histtype="step", lw=1.6, color=col, label=cname)

        ax.set_xlabel(f, fontsize=10)
        ax.set_ylabel("frames", fontsize=10)
        ax.set_title(f"Range check: {f}", fontsize=12.5, weight="bold")
        ax.legend(fontsize=7, frameon=False, ncol=2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_dir / f"range_check_{f}.png", facecolor="white", bbox_inches="tight")
        plt.close(fig)

    print("\nwrote", out_dir)


if __name__ == "__main__":
    main()
