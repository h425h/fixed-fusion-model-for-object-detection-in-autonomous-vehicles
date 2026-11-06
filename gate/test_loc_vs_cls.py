"""
Experiment 3: does RGB-vs-event "who wins" split into two different questions
- localization (finding the right place) and classification (naming it right)?

Motivated by Wang et al. (AERODet, arXiv:2608.01302), who report events
substantially stronger at class-agnostic localization and RGB substantially
stronger at classification-given-correct-localization on a different dataset
(FRED, small-object). This script checks whether the same asymmetry shows up
on DSEC traffic detection, using the existing YOLO26s RGB/event checkpoints.

Two new per-frame metrics, both class-agnostic for localization:

  loc_recall  = fraction of GT boxes that have >=1 prediction (any class)
                overlapping at IoU >= 0.5
  cls_acc     = of the GT boxes that WERE localized by this modality,
                fraction where the best-IoU prediction's class matches

This is a genuinely different question from the existing rgb_f1/evt_f1 label,
which conflates both failure modes into one number. If loc_recall and cls_acc
favour different modalities, that's evidence the single win/loss label is a
noisy mixture - which would explain why nothing predicted it well.

Quick/cheap mode by default: runs on a stratified subset, not the full 15k
frames, to check promise before committing to a full re-score (which requires
new inference, ~130ms/frame, same cost as the original table build).

Usage:
    python3 -m gate.test_loc_vs_cls --run runs/gate_calibration_YYYYmmdd_HHMMSS \
        --n-per-sequence 150
"""

from __future__ import annotations

import argparse
import csv
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from gate.io import find_sequence
from gate.scoring import (
    build_model,
    event_tensor,
    gt_boxes,
    iou_matrix,
    predict,
    rgb_tensor,
)

warnings.filterwarnings("ignore")

SEED = 1337
IOU_THRESHOLD = 0.5
CONF_THRES = 0.25


def loc_and_cls(pred_boxes, pred_cls, pred_conf, gt_bx, gt_cls, iou_thr=0.5):
    """
    Class-agnostic localization + conditional classification.

    For each GT box: find the highest-confidence prediction (ANY class) with
    IoU >= iou_thr. If one exists, the GT is "localized" by this modality.
    Among localized GT boxes, classification is correct if that best-IoU
    prediction's class matches the GT class.

    Returns (n_localized, n_gt, n_cls_correct) - n_cls_correct is only
    meaningful relative to n_localized, not n_gt.
    """
    n_gt = len(gt_bx)
    if n_gt == 0:
        return 0, 0, 0
    if len(pred_boxes) == 0:
        return 0, n_gt, 0

    ious = iou_matrix(gt_bx, pred_boxes)  # (n_gt, n_pred), class-agnostic
    n_localized = 0
    n_cls_correct = 0
    for gi in range(n_gt):
        candidates = np.where(ious[gi] >= iou_thr)[0]
        if len(candidates) == 0:
            continue
        # highest-confidence candidate among those meeting the IoU bar
        best = candidates[np.argmax(pred_conf[candidates])]
        n_localized += 1
        if pred_cls[best] == gt_cls[gi]:
            n_cls_correct += 1
    return n_localized, n_gt, n_cls_correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n-per-sequence", type=int, default=150,
                    help="stratified subset per sequence for the quick check; 0 = use all frames")
    ap.add_argument("--rgb-ckpt", default="models_new/rgb/best.pt")
    ap.add_argument("--event-ckpt", default="models_new/event/best.pt")
    args = ap.parse_args()

    run = Path(args.run)
    table_rows = list(csv.DictReader((run / "calibration/table.csv").open()))
    by_seq = {}
    for r in table_rows:
        by_seq.setdefault(r["sequence"], []).append(r)

    if args.n_per_sequence == 0:
        subset = table_rows
        print(f"using ALL frames: {len(subset)} across {len(by_seq)} sequences\n")
    else:
        rng = np.random.default_rng(SEED)
        subset = []
        for seq, rs in by_seq.items():
            idx = rng.choice(len(rs), size=min(args.n_per_sequence, len(rs)), replace=False)
            subset.extend(rs[i] for i in idx)
        print(f"quick-check subset: {len(subset)} frames across {len(by_seq)} sequences "
              f"(full table has {len(table_rows)})\n")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device={device}")
    rgb_model = build_model("rgb", args.rgb_ckpt, device)
    evt_model = build_model("event", args.event_ckpt, device)
    print("models loaded\n")

    seq_cache = {}
    results = []
    t0 = time.time()
    for i, r in enumerate(subset):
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
            rgb_img = seq.load_rgb(fi)
            events = seq.events_for_frame(fi)
        except Exception:
            continue

        gt_bx, gt_cls = gt_boxes(seq.boxes_for_frame(fi))
        if len(gt_bx) == 0:
            continue

        with torch.no_grad():
            rp = predict(rgb_model, rgb_tensor(rgb_img), device, CONF_THRES)
            ep = predict(evt_model, event_tensor(events), device, CONF_THRES)

        rgb_loc, n_gt, rgb_cls_correct = loc_and_cls(*rp, gt_bx, gt_cls, IOU_THRESHOLD)
        evt_loc, _, evt_cls_correct = loc_and_cls(*ep, gt_bx, gt_cls, IOU_THRESHOLD)

        results.append({
            "sequence": sname, "frame_idx": fi, "n_gt": n_gt,
            "rgb_loc": rgb_loc, "rgb_cls_correct": rgb_cls_correct,
            "evt_loc": evt_loc, "evt_cls_correct": evt_cls_correct,
            "mean_Y": float(r["mean_Y"]),
            "existing_label": int(float(r["label"])),  # old whole-frame F1 winner
        })
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(subset)}  ({time.time()-t0:.0f}s)")

    for s in seq_cache.values():
        if s is not None:
            s.close()
    print(f"\nscored {len(results)} frames in {time.time()-t0:.0f}s\n")

    # -------------------------------------------------------------- aggregate
    total_gt = sum(r["n_gt"] for r in results)
    rgb_loc_total = sum(r["rgb_loc"] for r in results)
    evt_loc_total = sum(r["evt_loc"] for r in results)
    rgb_cls_total = sum(r["rgb_cls_correct"] for r in results)
    evt_cls_total = sum(r["evt_cls_correct"] for r in results)

    print("=" * 66)
    print("AGGREGATE: localization recall (class-agnostic, any GT box found)")
    print("=" * 66)
    print(f"  RGB:   {rgb_loc_total}/{total_gt} = {100*rgb_loc_total/total_gt:.1f}%")
    print(f"  Event: {evt_loc_total}/{total_gt} = {100*evt_loc_total/total_gt:.1f}%")

    print("\n" + "=" * 66)
    print("AGGREGATE: classification accuracy (GIVEN localized by that modality)")
    print("=" * 66)
    rgb_cls_pct = 100 * rgb_cls_total / rgb_loc_total if rgb_loc_total else float("nan")
    evt_cls_pct = 100 * evt_cls_total / evt_loc_total if evt_loc_total else float("nan")
    print(f"  RGB:   {rgb_cls_total}/{rgb_loc_total} = {rgb_cls_pct:.1f}%")
    print(f"  Event: {evt_cls_total}/{evt_loc_total} = {evt_cls_pct:.1f}%")

    print("\n" + "=" * 66)
    print("INTERPRETATION")
    print("=" * 66)
    loc_gap = (100*rgb_loc_total/total_gt) - (100*evt_loc_total/total_gt)
    cls_gap = rgb_cls_pct - evt_cls_pct
    print(f"  localization gap (RGB - event):     {loc_gap:+.1f} points")
    print(f"  classification gap (RGB - event):   {cls_gap:+.1f} points")
    if loc_gap < 0 and cls_gap > 0:
        print("  -> MATCHES the AERODet pattern: event better at localization, RGB better at classification")
    elif loc_gap > 0 and cls_gap > 0:
        print("  -> RGB wins BOTH sub-tasks here - no asymmetry to exploit; doesn't match AERODet")
    elif loc_gap < 0 and cls_gap < 0:
        print("  -> Event wins BOTH sub-tasks here - unexpected, worth double-checking")
    else:
        print("  -> mixed/unclear pattern")

    # per-frame correlation: does the existing single-F1 label actually track
    # localization, classification, both, or neither?
    print("\n" + "=" * 66)
    print("Does the OLD single win/loss label track localization or classification better?")
    print("=" * 66)
    existing = np.array([r["existing_label"] for r in results])
    rgb_loc_rate = np.array([r["rgb_loc"] / r["n_gt"] if r["n_gt"] else np.nan for r in results])
    evt_loc_rate = np.array([r["evt_loc"] / r["n_gt"] if r["n_gt"] else np.nan for r in results])
    loc_diff = rgb_loc_rate - evt_loc_rate  # positive = RGB localizes more

    def auc_quick(x, y):
        mask = np.isfinite(x)
        x, y = x[mask], y[mask]
        if len(np.unique(y)) < 2:
            return float("nan")
        order = np.argsort(x, kind="mergesort")
        ranks = np.empty(len(x), float)
        sx = x[order]; i = 0
        while i < len(sx):
            j = i
            while j + 1 < len(sx) and sx[j+1] == sx[i]: j += 1
            ranks[order[i:j+1]] = 0.5*(i+j)+1; i = j+1
        n_pos = int(y.sum()); n_neg = len(y) - n_pos
        if n_pos == 0 or n_neg == 0: return float("nan")
        return float((ranks[y==1].sum() - n_pos*(n_pos+1)/2) / (n_pos*n_neg))

    print(f"  AUC: old label vs (RGB localization rate - event localization rate): "
          f"{auc_quick(loc_diff, existing):.4f}")

    out_name = "loc_vs_cls_full.csv" if args.n_per_sequence == 0 else "loc_vs_cls_quickcheck.csv"
    out = run / "calibration" / out_name
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        w.writeheader(); w.writerows(results)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
