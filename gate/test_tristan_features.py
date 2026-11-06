"""
Tests Tristan's revised feature proposal against the F1-ratio target used
throughout this investigation, and separately checks whether his proposed
"density of raw event clusters" proxy actually correlates with the real
ground-truth signal it's meant to replace (median GT box diagonal).

This does NOT test his actual proposal (end-to-end training against
detection loss, inside the fusion backbone) - that requires a real training
job and isn't something a frozen-feature CPU fit can simulate. It tests the
two things that CAN be checked offline, cheaply, before GPU time is spent:

  (A) Does dropping brightness/contrast (flat, per the earlier investigation)
      and adding Sobel gradient + a box-scale signal change anything, when
      fed into the same frame-level-F1-ratio target as before?
  (B) Does the proposed inference-time-safe proxy for object scale
      (event-cluster density) actually track the real ground-truth box size
      it's substituting for?

Usage:
    python3 -m gate.test_tristan_features --run runs/gate_calibration_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold

from gate.io import find_sequence
from gate.learned_gate_mlp import GateMLP, r2_score, spearman, train_fold

SEED = 1337


def sobel_mean_gradient(rgb: np.ndarray) -> float:
    """Mean gradient magnitude - a cheap texture/edge-density proxy, proposed
    as an optional addition to clipped fraction on the RGB side."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return float(mag.mean())


def event_cluster_scale_proxy(events: dict, height=480, width=640,
                               grid=16) -> float:
    """
    Inference-safe proxy for 'scene object scale', built from raw events only
    (no ground truth). Bins the event cloud into a coarse spatial grid,
    treats each occupied cell as part of a blob, and reports the median
    connected-blob size in pixels - the idea being that a frame with a few
    big moving objects produces a few large contiguous event blobs, while a
    frame with many small/distant objects produces many small scattered ones.

    This is ONE reasonable implementation of "density of raw event
    clusters" - Tristan's phrase doesn't pin down a specific algorithm, so
    this is a concrete, inspectable choice for testing the idea, not a claim
    that it's the only or best version.
    """
    x = np.asarray(events["x"])
    y = np.asarray(events["y"])
    if x.size == 0:
        return 0.0
    gh, gw = height // grid, width // grid
    occ = np.zeros((gh + 1, gw + 1), dtype=np.uint8)
    gx = np.clip(x // grid, 0, gw).astype(np.int32)
    gy = np.clip(y // grid, 0, gh).astype(np.int32)
    occ[gy, gx] = 1
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
    if n_labels <= 1:
        return 0.0
    # stats[0] is the background component - skip it
    areas_cells = stats[1:, cv2.CC_STAT_AREA]
    # convert "cell count" to an approximate pixel diagonal of that blob
    widths_cells = stats[1:, cv2.CC_STAT_WIDTH]
    heights_cells = stats[1:, cv2.CC_STAT_HEIGHT]
    diag_px = np.hypot(widths_cells * grid, heights_cells * grid)
    return float(np.median(diag_px))


def ground_truth_box_diag_median(tracks: np.ndarray, width=640, height=480) -> float:
    if len(tracks) == 0:
        return np.nan
    x1 = np.clip(tracks["x"].astype(np.float64), 0, width)
    y1 = np.clip(tracks["y"].astype(np.float64), 0, height)
    x2 = np.clip(tracks["x"] + tracks["w"], 0, width)
    y2 = np.clip(tracks["y"] + tracks["h"], 0, height)
    w, h = x2 - x1, y2 - y1
    keep = (w > 0) & (h > 0)
    if not keep.any():
        return np.nan
    return float(np.median(np.hypot(w[keep], h[keep])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", default="team_indicators.csv",
                     help="held-out set by default")
    ap.add_argument("--hidden", type=int, default=16,
                     help="Tristan's example uses 16, vs the brief's generic 'small'")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.01)
    args = ap.parse_args()

    run = Path(args.run)
    rows = list(csv.DictReader((run / "calibration" / args.source).open()))
    print(f"loaded {len(rows)} frames from {args.source}\n")

    # ---------------------------------------------------- compute new features
    print("computing Sobel gradient, event-cluster proxy, and real GT box scale "
          "(reads raw images/events — this is the slow part)...")
    seq_cache: dict = {}
    sobel = np.full(len(rows), np.nan)
    cluster_proxy = np.full(len(rows), np.nan)
    gt_box_scale = np.full(len(rows), np.nan)

    t0 = time.time()
    for i, r in enumerate(rows):
        sname = r["sequence"]
        if sname not in seq_cache:
            seq_cache[sname] = find_sequence(sname)
        seq = seq_cache[sname]
        idx = int(r["frame_idx"])
        rgb = seq.load_rgb(idx)
        events = seq.events_for_frame(idx)
        sobel[i] = sobel_mean_gradient(rgb)
        cluster_proxy[i] = event_cluster_scale_proxy(events)
        gt_box_scale[i] = ground_truth_box_diag_median(seq.boxes_for_frame(idx))
        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{len(rows)}  ({time.time()-t0:.0f}s)")
    for s in seq_cache.values():
        s.close()
    print(f"done in {time.time()-t0:.0f}s\n")

    # ---------------------------------------------------- CHECK B: proxy vs real
    print("=" * 78)
    print("CHECK B — does the event-cluster proxy actually track real GT box scale?")
    print("(this is the substitution Tristan proposes for the inference-time gap)")
    print("=" * 78)
    valid = np.isfinite(gt_box_scale) & np.isfinite(cluster_proxy)
    r_proxy = spearman(cluster_proxy[valid], gt_box_scale[valid])
    print(f"Spearman(event-cluster proxy, real GT box diagonal) = {r_proxy:+.4f}")
    print(f"  n={int(valid.sum())} frames with >=1 GT box")
    if abs(r_proxy) < 0.15:
        print("  -> WEAK/NO relationship: the proxy does not appear to carry the "
              "signal it is meant to substitute for.")
    elif abs(r_proxy) < 0.35:
        print("  -> WEAK-MODERATE relationship: some signal survives the substitution, "
              "but a meaningful amount is likely lost.")
    else:
        print("  -> MODERATE-STRONG relationship: the proxy is a reasonable stand-in.")

    # ---------------------------------------------------- CHECK A: revised features
    print("\n" + "=" * 78)
    print("CHECK A — Tristan's revised feature set vs the F1-ratio target")
    print("(q_r = [c, sobel_gradient], q_e = [d, f, event_cluster_proxy])")
    print("=" * 78)

    c = np.array([float(r["clip_fraction"]) for r in rows])
    d = np.array([float(r["density"]) for r in rows])
    f = np.array([float(r["polarity_balance"]) for r in rows])  # closest match; see note below
    # NOTE: team_indicators.csv's "polarity_balance" is NOT the same as the
    # earlier "signal fraction" (f) from the diagnosis investigation - that
    # one measured spatial clustering of fired pixels, not polarity balance.
    # Recomputing the ORIGINAL signal-fraction definition for a fair test:
    sig_frac = np.full(len(rows), np.nan)
    seq_cache2: dict = {}
    for i, r in enumerate(rows):
        sname = r["sequence"]
        if sname not in seq_cache2:
            seq_cache2[sname] = find_sequence(sname)
        seq = seq_cache2[sname]
        events = seq.events_for_frame(int(r["frame_idx"]))
        x, y = np.asarray(events["x"]), np.asarray(events["y"])
        if x.size == 0:
            sig_frac[i] = 0.0
            continue
        img = np.zeros((480, 640), dtype=np.uint8)
        img[np.clip(y, 0, 479), np.clip(x, 0, 639)] = 1
        kernel = np.ones((3, 3), dtype=np.uint8)
        dil = cv2.dilate(img, kernel) - img  # neighbours excluding self
        fired_with_neighbour = (img.astype(bool)) & (
            cv2.filter2D(img.astype(np.float32), -1,
                         np.array([[1,1,1],[1,0,1],[1,1,1]], dtype=np.float32)) > 0
        )
        sig_frac[i] = float(fired_with_neighbour.sum()) / max(1, img.sum())
    for s in seq_cache2.values():
        s.close()

    rgb_f1 = np.array([float(r["rgb_f1"]) for r in rows], dtype=np.float32)
    evt_f1 = np.array([float(r["evt_f1"]) for r in rows], dtype=np.float32)
    denom = rgb_f1 + evt_f1
    target = np.where(denom > 0, rgb_f1 / np.maximum(denom, 1e-8), 0.5).astype(np.float32)
    groups = np.array([r["sequence"] for r in rows])
    is_night = np.array([int(r["is_night"]) for r in rows])

    feature_sets = {
        "original (5 feats: brightness/clip/contrast/density/polarity)": None,
        "Tristan's revised (c, sobel, d, f, event-cluster proxy)":
            np.column_stack([c, sobel, d, sig_frac, cluster_proxy]).astype(np.float32),
    }
    # original set, recomputed exactly as learned_gate_mlp.py used it
    from gate.learned_gate_mlp import FEATURES as ORIG_FEATURES
    X_orig = np.array([[float(r[feat]) for feat in ORIG_FEATURES] for r in rows], dtype=np.float32)
    feature_sets["original (5 feats: brightness/clip/contrast/density/polarity)"] = X_orig

    results = {}
    for name, X in feature_sets.items():
        valid_rows = np.isfinite(X).all(axis=1)
        Xv, yv, gv = X[valid_rows], target[valid_rows], groups[valid_rows]
        n_splits = min(5, len(set(gv)))
        gkf = GroupKFold(n_splits=n_splits)
        oof = np.full(len(Xv), np.nan, dtype=np.float32)
        for tr, te in gkf.split(Xv, yv, gv):
            _, pred, _, _ = train_fold(Xv[tr], yv[tr], Xv[te], yv[te],
                                       n_hidden=args.hidden, epochs=args.epochs,
                                       lr=args.lr, weight_decay=1e-4, seed=SEED)
            oof[te] = pred
        r2 = r2_score(yv, oof)
        mae = float(np.mean(np.abs(yv - oof)))
        mae_base = float(np.mean(np.abs(yv - yv.mean())))
        rgb_wins = rgb_f1[valid_rows] >= evt_f1[valid_rows]
        acc = float(np.mean((oof >= 0.5) == rgb_wins))
        baseline_acc = float(np.mean(rgb_wins))
        results[name] = dict(r2=r2, mae=mae, mae_base=mae_base, acc=acc, baseline_acc=baseline_acc, n=len(Xv))
        print(f"\n{name}")
        print(f"  n={len(Xv)}  held-out R^2={r2:+.4f}  MAE={mae:.4f} (baseline {mae_base:.4f})")
        print(f"  accuracy@0.5={acc:.4f}  (always-RGB baseline={baseline_acc:.4f})")

    out = {
        "proxy_vs_real_spearman": r_proxy,
        "feature_set_results": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in results.items()},
    }
    out_path = run / "calibration" / "tristan_feature_test.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
