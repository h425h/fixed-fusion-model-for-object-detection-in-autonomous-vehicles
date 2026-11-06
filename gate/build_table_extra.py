"""
Extends the calibration table to the 10 additional DSEC sequences present on
disk that gate/build_table.py deliberately excluded.

IMPORTANT — these 10 sequences are NOT held-out. Cross-referenced against
docs/data/Train_val manual split.xlsx:
    interlaken_00_c, interlaken_00_d, interlaken_00_e, interlaken_00_f,
    zurich_city_01_e, zurich_city_10_b          -> TRAIN split
    interlaken_00_g, thun_00_a, zurich_city_00_a, zurich_city_02_b
                                                 -> VALIDATION split
Both the rgb_best.pt and event_best.pt checkpoints were trained on the train
split, and validation-split performance is what the team used to pick the
best checkpoint epoch during training — so BOTH groups have already
influenced or been seen by the models being scored here.

This script exists to produce an honest "in-sample" comparison figure, never
to be pooled with the genuine held-out result in runs/*/calibration/table.csv.
Output goes to a separate file (table_insample.csv) specifically so the two
can never be silently merged.

Otherwise identical methodology to gate/build_table.py: same checkpoints,
same IOU/confidence thresholds, same per-frame F1 matching.

Usage:
    python3 -m gate.build_table_extra --run runs/gate_calibration_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from pathlib import Path

from gate.build_table import (
    CONF_THRESHOLDS,
    IOU_THRESHOLD,
    NIGHT_LUMA,
    PRIMARY_CONF,
    SEED,
    pick_device,
    predict_multi,
    seed_everything,
)
from gate.io import find_sequence
from gate.metrics import compute_all
from gate.scoring import build_model, event_tensor, f1, gt_boxes, match_frame, rgb_tensor

# All on-disk sequences NOT in gate.build_table.CALIBRATION_SEQUENCES, split by
# which half of training they belong to (see docstring above).
TRAIN_SPLIT_SEQUENCES = [
    "interlaken_00_c", "interlaken_00_d", "interlaken_00_e", "interlaken_00_f",
    "zurich_city_01_e", "zurich_city_10_b",
]
VAL_SPLIT_SEQUENCES = [
    "interlaken_00_g", "thun_00_a", "zurich_city_00_a", "zurich_city_02_b",
]
EXTRA_SEQUENCES = TRAIN_SPLIT_SEQUENCES + VAL_SPLIT_SEQUENCES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--rgb-ckpt", default="models/rgb_best.pt")
    ap.add_argument("--event-ckpt", default="models/event_best.pt")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    run = Path(args.run)
    calib = run / "calibration"
    calib.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(run / "run.log", mode="a"), logging.StreamHandler()],
    )
    log = logging.getLogger("build_table_extra")

    seed_everything()
    device = pick_device()
    log.info("=== Stage 2b: build IN-SAMPLE table for %d extra sequences ===", len(EXTRA_SEQUENCES))
    log.info("device=%s seed=%d iou=%.2f conf=%s", device, SEED, IOU_THRESHOLD, CONF_THRESHOLDS)
    log.info("train-split (checkpoints trained on this): %s", TRAIN_SPLIT_SEQUENCES)
    log.info("val-split (checkpoint selection used this): %s", VAL_SPLIT_SEQUENCES)

    rgb_model = build_model("rgb", args.rgb_ckpt, device)
    evt_model = build_model("event", args.event_ckpt, device)
    log.info("loaded %s and %s", args.rgb_ckpt, args.event_ckpt)

    metrics_rows, scores_rows = [], []
    t_start = time.time()

    for seq_name in EXTRA_SEQUENCES:
        seq = find_sequence(seq_name)
        n = seq.n_frames
        last = min(n, args.limit + 1) if args.limit else n
        split_tag = "train" if seq_name in TRAIN_SPLIT_SEQUENCES else "val"
        log.info("--- %s (%s split): frames 1..%d ---", seq_name, split_tag, last - 1)
        t_seq = time.time()

        for idx in range(1, last):
            try:
                rgb = seq.load_rgb(idx)
                events = seq.events_for_frame(idx)
            except Exception as exc:
                log.warning("%s frame %d unreadable: %s", seq_name, idx, exc)
                continue

            m = compute_all(rgb, events)
            is_night = int(m["mean_Y"] < NIGHT_LUMA)
            metrics_rows.append({
                "sequence": seq_name, "frame_idx": idx, "split": split_tag,
                "timestamp_us": int(seq.timestamps[idx]),
                "c": m["c"], "g": m["g"], "d": m["d"], "f": m["f"],
                "n_events": m["n_events"], "n_fired_pixels": m["n_fired_pixels"],
                "mean_Y": m["mean_Y"], "is_night": is_night,
            })

            gt_bx, gt_cls = gt_boxes(seq.boxes_for_frame(idx))
            rgb_p = predict_multi(rgb_model, rgb_tensor(rgb), device, CONF_THRESHOLDS)
            evt_p = predict_multi(evt_model, event_tensor(events), device, CONF_THRESHOLDS)

            row = {"sequence": seq_name, "frame_idx": idx, "split": split_tag, "n_gt": len(gt_bx)}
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

    with open(calib / "metrics_insample.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(metrics_rows[0].keys()))
        w.writeheader(); w.writerows(metrics_rows)
    with open(calib / "scores_insample.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(scores_rows[0].keys()))
        w.writeheader(); w.writerows(scores_rows)

    by_key = {(r["sequence"], r["frame_idx"]): r for r in scores_rows}
    table, dropped = [], 0
    primary = f"{int(PRIMARY_CONF * 100):02d}"
    for m in metrics_rows:
        s = by_key[(m["sequence"], m["frame_idx"])]
        if s["n_gt"] == 0:
            dropped += 1
            continue
        rf, ef = s[f"rgb_f1_{primary}"], s[f"evt_f1_{primary}"]
        table.append({
            **{k: m[k] for k in ("sequence", "frame_idx", "split", "timestamp_us",
                                 "c", "g", "d", "f", "n_events",
                                 "n_fired_pixels", "mean_Y", "is_night")},
            "n_gt": s["n_gt"], "rgb_f1": rf, "evt_f1": ef,
            "label": int(rf >= ef), "tie": int(rf == ef),
        })

    with open(calib / "table_insample.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
        w.writeheader(); w.writerows(table)

    log.info("dropped %d frames with n_gt==0; wrote table_insample.csv with %d rows",
             dropped, len(table))
    print(f"\nWrote {len(table)} in-sample rows to {calib / 'table_insample.csv'}")
    print(f"({dropped} frames dropped for n_gt==0)")


if __name__ == "__main__":
    main()
