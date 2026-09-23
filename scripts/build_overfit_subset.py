"""
Steps 1-3: build a tiny, reproducible, YOLO11-ready subset from DSEC-Detection
train sequences.

Deliberately does NOT import dataset.py / torch / h5py / hdf5plugin - this
task only touches RGB images + tracks.npy, so it re-implements just the
frame<->track lookup dataset.py already does (searchsorted on tracks["t"]
vs the frame timestamps), using numpy + cv2 only. Runs anywhere those two
are installed, no venv needed.

Usage:
    python build_overfit_subset.py \
        --data_dir "/path/to/DSEC dataset" \
        --split train \
        --n_subset 200 \
        --seed 42 \
        --out_dir "/path/to/DSEC dataset/overfit_subset"

Layout produced (Ultralytics-compatible):
    out_dir/
        images/train/<seq>_<frame_idx>.png
        labels/train/<seq>_<frame_idx>.txt      # class cx cy w h, normalized
        data.yaml
        manifest.json                            # seed + exact indices + drop stats
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load_sequence(seq_dir: Path):
    """Load just what we need: timestamps, tracks, and the per-frame track
    index ranges - the same computation as dataset.py's frame_to_track_slices,
    without needing DSECSequence's events/H5 machinery."""
    timestamps = np.genfromtxt(seq_dir / "images/timestamps.txt", dtype="int64")
    tracks = np.load(seq_dir / "object_detections/left/tracks.npy")

    start_idxs = np.searchsorted(tracks["t"], timestamps, side="left")
    end_idxs = np.searchsorted(tracks["t"], timestamps, side="right")
    frame_to_track_slices = np.column_stack([start_idxs, end_idxs])

    images_dir = seq_dir / "images/left/distorted"
    images = sorted(images_dir.glob("*.png"))

    return {
        "name": seq_dir.name,
        "timestamps": timestamps,
        "tracks": tracks,
        "frame_to_track_slices": frame_to_track_slices,
        "images": images,
        "n_samples": len(timestamps) - 1,
    }


def discover_sequences(data_dir: Path, split: str):
    split_dir = data_dir / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")
    seq_dirs = sorted(
        d
        for d in split_dir.iterdir()
        if d.is_dir() and (d / "images/timestamps.txt").is_file()
    )
    if not seq_dirs:
        raise FileNotFoundError(f"No DSEC sequences found under {split_dir}")
    return [load_sequence(d) for d in seq_dirs]


def get_subset_global_indices(n_total, n_subset, seed):
    rng = np.random.default_rng(seed)
    n_pick = min(n_subset, n_total)
    idx = rng.choice(n_total, size=n_pick, replace=False)
    idx.sort()
    return idx.tolist()


def locate_sample(global_idx, sequences, cumulative_lens):
    seq_pos = np.searchsorted(cumulative_lens, global_idx, side="right")
    prev = cumulative_lens[seq_pos - 1] if seq_pos > 0 else 0
    local_idx = global_idx - prev
    return sequences[seq_pos], local_idx


def convert_and_filter_boxes(frame_tracks, img_w, img_h):
    yolo_lines = []
    class_ids = []
    n_dropped = 0
    for t in frame_tracks:
        x1 = max(0.0, float(t["x"]))
        y1 = max(0.0, float(t["y"]))
        x2 = min(float(img_w), float(t["x"] + t["w"]))
        y2 = min(float(img_h), float(t["y"] + t["h"]))

        if (x2 - x1) <= 0 or (y2 - y1) <= 0:
            n_dropped += 1
            continue

        cx = (x1 + x2) / 2.0 / img_w
        cy = (y1 + y2) / 2.0 / img_h
        w_n = (x2 - x1) / img_w
        h_n = (y2 - y1) / img_h
        cls = int(t["class_id"])

        yolo_lines.append(f"{cls} {cx:.6f} {cy:.6f} {w_n:.6f} {h_n:.6f}")
        class_ids.append(cls)

    return yolo_lines, n_dropped, class_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--n_subset", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    images_out = out_dir / "images" / args.split
    labels_out = out_dir / "labels" / args.split
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    print(f"Discovering sequences under {data_dir / args.split} ...")
    sequences = discover_sequences(data_dir, args.split)
    seq_lens = [s["n_samples"] for s in sequences]
    cumulative_lens = np.cumsum(seq_lens)
    n_total = int(cumulative_lens[-1])

    for s, n in zip(sequences, seq_lens):
        print(f"  {s['name']:20s} samples={n}")
    print(f"Total available samples: {n_total}")

    subset_idx = get_subset_global_indices(n_total, args.n_subset, args.seed)
    print(f"Selected {len(subset_idx)} global indices (seed={args.seed})")

    repeat_idx = get_subset_global_indices(n_total, args.n_subset, args.seed)
    assert subset_idx == repeat_idx, (
        "Seeded sampling is not reproducible - fix before trusting anything downstream."
    )
    print(
        "Reproducibility self-check passed: re-running the same seed gives identical indices."
    )

    total_boxes_written = 0
    total_boxes_dropped = 0
    class_histogram = {}
    frames_with_zero_boxes = 0
    manifest_frames = []

    for global_idx in subset_idx:
        seq, local_idx = locate_sample(global_idx, sequences, cumulative_lens)
        target_frame = local_idx + 1

        img_path = seq["images"][target_frame]
        image = cv2.imread(str(img_path))
        if image is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        img_h, img_w = image.shape[:2]

        s, e = seq["frame_to_track_slices"][target_frame]
        frame_tracks = seq["tracks"][s:e]

        yolo_lines, n_dropped, class_ids = convert_and_filter_boxes(
            frame_tracks, img_w, img_h
        )
        total_boxes_dropped += n_dropped
        total_boxes_written += len(yolo_lines)
        if len(yolo_lines) == 0:
            frames_with_zero_boxes += 1
        for c in class_ids:
            class_histogram[c] = class_histogram.get(c, 0) + 1

        stem = f"{seq['name']}_{target_frame:06d}"
        cv2.imwrite(str(images_out / f"{stem}.png"), image)
        (labels_out / f"{stem}.txt").write_text(
            "\n".join(yolo_lines) + ("\n" if yolo_lines else "")
        )

        manifest_frames.append(
            {
                "global_idx": int(global_idx),
                "sequence": seq["name"],
                "frame_idx": int(target_frame),
                "stem": stem,
                "n_boxes_written": len(yolo_lines),
                "n_boxes_dropped": n_dropped,
            }
        )

    nc = (max(class_histogram.keys()) + 1) if class_histogram else 1
    data_yaml_path = out_dir / "data.yaml"
    data_yaml_path.write_text(
        "path: .\n"
        f"train: images/{args.split}\n"
        f"val: images/{args.split}\n"
        f"nc: {nc}\n"
        "names:\n" + "\n".join(f"  {i}: class_{i}" for i in range(nc)) + "\n"
    )

    manifest = {
        "seed": args.seed,
        "n_subset_requested": args.n_subset,
        "n_subset_actual": len(subset_idx),
        "n_total_available": n_total,
        "total_boxes_written": total_boxes_written,
        "total_boxes_dropped": total_boxes_dropped,
        "frames_with_zero_boxes": frames_with_zero_boxes,
        "class_histogram": {str(k): v for k, v in sorted(class_histogram.items())},
        "frames": manifest_frames,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print()
    print(f"Wrote {len(subset_idx)} images/labels to {out_dir}")
    print(
        f"Boxes written: {total_boxes_written}, dropped (degenerate/out-of-bounds after clip): {total_boxes_dropped}"
    )
    print(f"Frames with zero boxes (background-only): {frames_with_zero_boxes}")
    print(f"Class histogram: {manifest['class_histogram']}")
    print(
        f"nc set to {nc} in data.yaml with PLACEHOLDER names (class_0..class_{nc - 1}) - fill in real names once your team locks the DSEC-Detection class list."
    )
    print(f"Manifest (seed + exact frames + drop stats): {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
