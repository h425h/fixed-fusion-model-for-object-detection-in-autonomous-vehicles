"""
Usage is sth like:
    python explore_dataset.py --data_dir /Users/harry/Downloads/dsec --split train
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dataset import CLASS_NAMES, DSECSequence

UNDEREXPOSED_THRESH = 30  # grayscale value below which a pixel counts as underexposed
OVEREXPOSED_THRESH = 250  # yea

parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", default="/Users/harry/Downloads/dsec")
parser.add_argument("--split", default="train")
parser.add_argument(
    "--out_csv",
    default=str(Path(__file__).resolve().parents[1] / "out" / "sequence_stats_new.csv"),
)
args = parser.parse_args()

split_dir = Path(args.data_dir) / args.split
seq_dirs = sorted(d for d in split_dir.iterdir() if d.is_dir())

rows = []
for d in seq_dirs:
    seq = DSECSequence(d)
    n_frames = len(seq)
    duration_s = (seq.timestamps[-1] - seq.timestamps[0]) / 1e6

    tracks = seq.tracks
    n_boxes = len(tracks)
    class_counts = np.bincount(tracks["class_id"], minlength=len(CLASS_NAMES))

    slices = seq.frame_to_track_slices
    boxes_per_frame = slices[:, 1] - slices[:, 0]
    pct_background = (boxes_per_frame == 0).mean() * 100

    mid_img = cv2.imread(str(seq.images[n_frames // 2]))
    img_h, img_w = mid_img.shape[:2]
    box_area_pct = (
        (tracks["w"] * tracks["h"]) / (img_w * img_h) * 100 if n_boxes else np.array([])
    )

    gray = cv2.cvtColor(mid_img, cv2.COLOR_BGR2GRAY)
    brightness_mean = gray.mean()
    underexposed_pct = (gray < UNDEREXPOSED_THRESH).mean() * 100
    overexposed_pct = (gray > OVEREXPOSED_THRESH).mean() * 100

    n_oob_boxes = (
        int(
            (
                (tracks["x"] < 0)
                | (tracks["y"] < 0)
                | (tracks["x"] + tracks["w"] > img_w)
                | (tracks["y"] + tracks["h"] > img_h)
            ).sum()
        )
        if n_boxes
        else 0
    )
    oob_pct = (n_oob_boxes / n_boxes * 100) if n_boxes else 0.0

    rows.append(
        {
            "name": seq.name,
            "n_frames": n_frames,
            "duration_s": round(duration_s, 4),
            "brightness_mean": round(brightness_mean, 4),
            "underexposed_pct": round(underexposed_pct, 4),
            "overexposed_pct": round(overexposed_pct, 4),
            "n_boxes": n_boxes,
            "boxes_per_frame_mean": round(boxes_per_frame.mean(), 4),
            "pct_background_frames": round(pct_background, 4),
            "box_area_pct_median": round(np.median(box_area_pct), 4)
            if n_boxes
            else float("nan"),
            "n_oob_boxes": n_oob_boxes,
            "oob_pct": round(oob_pct, 4),
            **{
                f"cls_{name}": int(class_counts[i])
                for i, name in enumerate(CLASS_NAMES)
            },
        }
    )
    print(
        f"{seq.name:20s} frames={n_frames:6d}  dur={duration_s:6.1f}s  "
        f"boxes={n_boxes:6d}  bg%={pct_background:5.1f}  brightness={brightness_mean:5.1f}  "
        f"under%={underexposed_pct:5.1f}  over%={overexposed_pct:5.1f}  oob%={oob_pct:5.1f}"
    )

# write CSV
out_path = Path(args.out_csv)
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"\nwrote {out_path}")

# summary
total_frames = sum(r["n_frames"] for r in rows)
total_boxes = sum(r["n_boxes"] for r in rows)
print(f"\n{len(rows)} sequences, {total_frames} frames, {total_boxes} boxes")
print(
    f"brightness range: {min(r['brightness_mean'] for r in rows):.1f} - {max(r['brightness_mean'] for r in rows):.1f}"
)
night_seqs = [r["name"] for r in rows if r["brightness_mean"] < 60]
print(f"likely-night sequences (brightness<60): {night_seqs}")

print("\nper-sequence class presence (which classes appear in ANY frame):")
for r in rows:
    missing = [name for name in CLASS_NAMES if r[f"cls_{name}"] == 0]
    print(f"  {r['name']:20s} missing: {missing}")
