"""
Stage 2 — build the calibration table.

For every usable frame in the calibration set:
  * compute the four reliability measurements (gate/metrics.py)
  * run the RGB-only and event-only YOLO26s detectors
  * score each independently with per-frame F1 at IoU 0.5

Scores are computed at three confidence thresholds in a single forward pass
(predictions are taken once at the lowest threshold and re-filtered), so the
label-sensitivity analysis costs no extra compute.

Writes metrics.csv, scores.csv and table.csv into <run>/calibration/.

Usage:
    python3 -m gate.build_table --run runs/gate_calibration_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch

from gate.io import find_sequence
from gate.metrics import compute_all
from gate.scoring import (
    build_model,
    event_tensor,
    f1,
    gt_boxes,
    match_frame,
    rgb_tensor,
)

SEED = 1337
IOU_THRESHOLD = 0.5
CONF_THRESHOLDS = [0.15, 0.25, 0.40]
PRIMARY_CONF = 0.25
NIGHT_LUMA = 45.0  # mean Y below this = night, measured in Stage 0

# 13 held-out comparison sequences + one validation night sequence (see DECISIONS.md Q4)
CALIBRATION_SEQUENCES = [
    "interlaken_00_a", "interlaken_00_b", "interlaken_01_a",
    "thun_01_a", "thun_01_b", "thun_02_a",
    "zurich_city_12_a", "zurich_city_13_a", "zurich_city_13_b",
    "zurich_city_14_a", "zurich_city_14_b", "zurich_city_14_c",
    "zurich_city_15_a",
    "zurich_city_09_c",  # val split, night supplement
]


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_multi(model, tensor, device, thresholds):
    """
    One forward pass, detections filtered at each threshold.

    NMS is run once at the lowest threshold; higher thresholds are a strict
    subset of that result, so re-filtering by confidence is equivalent to
    re-running NMS (IoU suppression is unaffected by removing low-score boxes
    that never suppressed anything above them).
    """
    from ultralytics.utils.nms import non_max_suppression
    from gate.scoring import NMS_IOU, NUM_CLASSES

    out = model(tensor.to(device))
    raw = out[0] if isinstance(out, (list, tuple)) else out
    det = non_max_suppression(
        raw, conf_thres=min(thresholds), iou_thres=NMS_IOU, nc=NUM_CLASSES
    )[0].cpu().numpy()

    result = {}
    for t in thresholds:
        if len(det) == 0:
            result[t] = (
                np.zeros((0, 4), np.float32),
                np.zeros((0,), np.int64),
                np.zeros((0,), np.float32),
            )
        else:
            keep = det[:, 4] >= t
            d = det[keep]
            result[t] = (d[:, :4], d[:, 5].astype(np.int64), d[:, 4])
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run folder created in Stage 0")
    ap.add_argument("--rgb-ckpt", default="models_new/rgb/best.pt")
    ap.add_argument("--event-ckpt", default="models_new/event/best.pt")
    ap.add_argument("--limit", type=int, default=0, help="debug: cap frames per sequence")
    args = ap.parse_args()

    run = Path(args.run)
    calib = run / "calibration"
    calib.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(run / "run.log", mode="a"),
            logging.StreamHandler(),
        ],
    )
    log = logging.getLogger("build_table")

    seed_everything()
    device = pick_device()
    log.info("=== Stage 2: build calibration table ===")
    log.info("device=%s seed=%d iou=%.2f conf=%s", device, SEED, IOU_THRESHOLD, CONF_THRESHOLDS)

    rgb_model = build_model("rgb", args.rgb_ckpt, device)
    evt_model = build_model("event", args.event_ckpt, device)
    log.info("loaded %s and %s", args.rgb_ckpt, args.event_ckpt)

    metrics_rows, scores_rows = [], []
    n_zero_fired = 0
    t_start = time.time()

    for seq_name in CALIBRATION_SEQUENCES:
        seq = find_sequence(seq_name)
        n = seq.n_frames
        last = min(n, args.limit + 1) if args.limit else n
        log.info("--- %s: frames 1..%d ---", seq_name, last - 1)
        t_seq = time.time()

        for idx in range(1, last):
            try:
                rgb = seq.load_rgb(idx)
                events = seq.events_for_frame(idx)
            except Exception as exc:  # unreadable frame -> skip, but record it
                log.warning("%s frame %d unreadable: %s", seq_name, idx, exc)
                continue

            m = compute_all(rgb, events)
            if m["n_fired_pixels"] == 0:
                n_zero_fired += 1
                log.warning("%s frame %d: zero fired pixels, f set to 0.0", seq_name, idx)

            is_night = int(m["mean_Y"] < NIGHT_LUMA)
            metrics_rows.append({
                "sequence": seq_name, "frame_idx": idx,
                "timestamp_us": int(seq.timestamps[idx]),
                "c": m["c"], "g": m["g"], "d": m["d"], "f": m["f"],
                "n_events": m["n_events"], "n_fired_pixels": m["n_fired_pixels"],
                "mean_Y": m["mean_Y"], "is_night": is_night,
            })

            gt_bx, gt_cls = gt_boxes(seq.boxes_for_frame(idx))
            rgb_p = predict_multi(rgb_model, rgb_tensor(rgb), device, CONF_THRESHOLDS)
            evt_p = predict_multi(evt_model, event_tensor(events), device, CONF_THRESHOLDS)

            row = {"sequence": seq_name, "frame_idx": idx, "n_gt": len(gt_bx)}
            for t in CONF_THRESHOLDS:
                tag = f"{int(t * 100):02d}"
                for name, preds in (("rgb", rgb_p[t]), ("evt", evt_p[t])):
                    tp, fp, fn = match_frame(*preds, gt_bx, gt_cls, IOU_THRESHOLD)
                    row[f"{name}_tp_{tag}"] = tp
                    row[f"{name}_fp_{tag}"] = fp
                    row[f"{name}_fn_{tag}"] = fn
                    row[f"{name}_f1_{tag}"] = f1(tp, fp, fn)
            scores_rows.append(row)

            if idx % 250 == 0:
                rate = (time.time() - t_seq) / idx
                log.info("  %s %d/%d  %.0f ms/frame", seq_name, idx, last - 1, rate * 1000)

        seq.close()
        log.info("  %s done in %.1f min", seq_name, (time.time() - t_seq) / 60)

    log.info("scored %d frames in %.1f min", len(metrics_rows), (time.time() - t_start) / 60)
    log.info("frames with zero fired pixels: %d", n_zero_fired)

    # ---------------------------------------------------------------- write
    with open(calib / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(metrics_rows[0].keys()))
        w.writeheader(); w.writerows(metrics_rows)

    with open(calib / "scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(scores_rows[0].keys()))
        w.writeheader(); w.writerows(scores_rows)

    # ------------------------------------------------- label + merge + report
    by_key = {(r["sequence"], r["frame_idx"]): r for r in scores_rows}
    table, dropped = [], 0
    flips = {t: 0 for t in CONF_THRESHOLDS}
    ties = both_zero = 0

    primary = f"{int(PRIMARY_CONF * 100):02d}"
    for m in metrics_rows:
        s = by_key[(m["sequence"], m["frame_idx"])]
        if s["n_gt"] == 0:
            dropped += 1
            continue
        rf, ef = s[f"rgb_f1_{primary}"], s[f"evt_f1_{primary}"]
        label = int(rf >= ef)
        tie = int(rf == ef)
        ties += tie
        if tie and rf == 0.0:
            both_zero += 1
        for t in CONF_THRESHOLDS:
            tag = f"{int(t * 100):02d}"
            if int(s[f"rgb_f1_{tag}"] >= s[f"evt_f1_{tag}"]) != label:
                flips[t] += 1
        table.append({
            **{k: m[k] for k in ("sequence", "frame_idx", "timestamp_us",
                                 "c", "g", "d", "f", "n_events",
                                 "n_fired_pixels", "mean_Y", "is_night")},
            "n_gt": s["n_gt"],
            "rgb_f1": rf, "evt_f1": ef,
            "label": label, "tie": tie,
        })

    with open(calib / "table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
        w.writeheader(); w.writerows(table)

    n = len(table)
    log.info("dropped %d frames with n_gt == 0", dropped)
    log.info("labelled frames: %d", n)
    log.info("label balance: RGB-wins %d (%.1f%%), event-wins %d (%.1f%%)",
             sum(r["label"] for r in table), 100 * sum(r["label"] for r in table) / n,
             n - sum(r["label"] for r in table), 100 * (n - sum(r["label"] for r in table)) / n)
    log.info("ties: %d (%.1f%%), of which both-zero: %d (%.1f%%)",
             ties, 100 * ties / n, both_zero, 100 * both_zero / n)
    for t in CONF_THRESHOLDS:
        log.info("label flips vs conf=%.2f: %d (%.1f%%)", t, flips[t], 100 * flips[t] / n)

    summary = {
        "n_frames_scored": len(metrics_rows),
        "n_dropped_no_gt": dropped,
        "n_labelled": n,
        "n_rgb_wins": sum(r["label"] for r in table),
        "n_ties": ties,
        "n_both_zero_ties": both_zero,
        "n_zero_fired_pixels": n_zero_fired,
        "label_flips_by_conf": {str(t): flips[t] for t in CONF_THRESHOLDS},
        "primary_conf": PRIMARY_CONF,
        "iou_threshold": IOU_THRESHOLD,
        "seed": SEED,
        "device": str(device),
    }
    (calib / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("wrote metrics.csv, scores.csv, table.csv, summary.json")


if __name__ == "__main__":
    main()
