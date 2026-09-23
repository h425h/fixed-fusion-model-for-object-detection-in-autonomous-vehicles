"""
scripts/verify_annotations.py
Generates visual verification overlays showing transformed bounding boxes
drawn simultaneously on RGB frames and 2-channel event histograms.
Author: Harsh Mishra (hmis0374)
"""

import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dataset import DSECDetection
from transform_annotations import DSECAnnotationTransform, DSEC_CLASSES, yolo_to_xyxy


def render_event_histogram(events, height=480, width=640):
    """Render 2-channel event representation (Red = negative, Blue = positive)."""
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    xs = events["x"].astype(np.int64)
    ys = events["y"].astype(np.int64)
    ps = events["p"]

    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    xs, ys, ps = xs[valid], ys[valid], ps[valid]

    # BGR format for OpenCV
    for x_, y_, p_ in zip(xs, ys, ps):
        if p_ == 0:
            canvas[y_, x_] = np.array([0, 0, 255])  # Red for negative
        else:
            canvas[y_, x_] = np.array([255, 0, 0])  # Blue for positive
    return canvas


def draw_boxes_on_image(image, boxes, is_yolo=True):
    """Draw bounding boxes and class names on an image canvas."""
    vis = image.copy()
    h, w = vis.shape[:2]

    for b in boxes:
        cls_id = int(b[0])
        class_name = DSEC_CLASSES.get(cls_id, f"Class {cls_id}")

        if is_yolo:
            x1, y1, x2, y2 = yolo_to_xyxy(b, w, h)
        else:
            x1, y1, x2, y2 = int(b[1]), int(b[2]), int(b[3]), int(b[4])

        # Draw green bounding box
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            vis,
            class_name,
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return vis


def main():
    parser = argparse.ArgumentParser(description="Verify DSEC Annotation Transforms")
    parser.add_argument(
        "--data_dir", type=str, required=True, help="Path to DSEC dataset root"
    )
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument(
        "--n_samples", type=int, default=20, help="Number of visual checks (>=20)"
    )
    parser.add_argument("--out_dir", type=str, default="verification_overlays")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset from: {args.data_dir} ({args.split} split)...")
    dataset = DSECDetection(data_dir=args.data_dir, split=args.split)
    print(f"Total available frames in dataset: {len(dataset)}")

    transform = DSECAnnotationTransform(
        img_width=640,
        img_height=480,
        min_diagonal=30.0,
        to_yolo_format=True,
    )

    rng = np.random.default_rng(args.seed)
    sample_indices = rng.choice(
        len(dataset), size=min(args.n_samples, len(dataset)), replace=False
    )

    print(f"Generating {len(sample_indices)} side-by-side RGB + Event overlays...")

    for i, idx in enumerate(sample_indices, 1):
        sample = dataset[int(idx)]
        img_rgb = sample["image"]
        events = sample["events"]
        raw_tracks = sample["tracks"]

        # Apply annotation transforms
        transformed_boxes, stats = transform(raw_tracks)

        # Render modalities with bounding boxes
        event_canvas = render_event_histogram(events, height=480, width=640)
        rgb_with_boxes = draw_boxes_on_image(img_rgb, transformed_boxes, is_yolo=True)
        event_with_boxes = draw_boxes_on_image(
            event_canvas, transformed_boxes, is_yolo=True
        )

        # Create side-by-side comparison
        combined = np.hstack([rgb_with_boxes, event_with_boxes])

        save_file = (
            out_path / f"sample_{i:02d}_{sample['name']}_{sample['timestamp']}.png"
        )
        cv2.imwrite(str(save_file), combined)

        print(
            f"[{i:02d}/{len(sample_indices)}] Saved {save_file.name} | "
            f"Boxes: {stats['valid']} valid, {stats['dropped_small']} small-dropped, {stats['dropped_bounds']} bounds-dropped"
        )

    print(f"\nVerification complete! Overlays saved in: {out_path.resolve()}")


if __name__ == "__main__":
    main()
