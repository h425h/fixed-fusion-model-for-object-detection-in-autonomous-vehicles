"""
Step 4: draw the labels that actually landed on disk (not the original
tracks.npy) back onto their images, for 20 seeded samples, so you can
eyeball whether the exported YOLO format is correct - not just whether
the export script ran without crashing.

Usage:
    python verify_overlays.py --subset_dir "/path/to/DSEC dataset/overfit_subset" --n 20 --seed 7
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def draw_yolo_label(image, label_path, class_names=None):
    h, w = image.shape[:2]
    vis = image.copy()
    if not label_path.is_file() or label_path.stat().st_size == 0:
        return vis  # background-only frame, nothing to draw

    for line in label_path.read_text().strip().splitlines():
        parts = line.split()
        cls_id = int(parts[0])
        cx, cy, bw, bh = (float(p) for p in parts[1:5])

        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)

        label = (
            class_names[cls_id]
            if class_names and cls_id < len(class_names)
            else f"C{cls_id}"
        )
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 1)
        cv2.putText(
            vis,
            label,
            (x1, max(10, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1,
        )

    return vis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset_dir", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    subset_dir = Path(args.subset_dir)
    images_dir = subset_dir / "images" / args.split
    labels_dir = subset_dir / "labels" / args.split
    out_dir = subset_dir / "overlays"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = subset_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        stems = [f["stem"] for f in manifest["frames"]]
    else:
        stems = [p.stem for p in images_dir.glob("*.png")]

    rng = np.random.default_rng(args.seed)
    n_pick = min(args.n, len(stems))
    picked = rng.choice(stems, size=n_pick, replace=False)

    print(f"Drawing {n_pick} overlays (seed={args.seed}) into {out_dir}")
    for stem in picked:
        img_path = images_dir / f"{stem}.png"
        label_path = labels_dir / f"{stem}.txt"
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  WARNING: could not read {img_path}, skipping")
            continue
        vis = draw_yolo_label(image, label_path)
        out_path = out_dir / f"{stem}_overlay.png"
        cv2.imwrite(str(out_path), vis)
        n_boxes = (
            sum(1 for _ in label_path.read_text().strip().splitlines())
            if label_path.stat().st_size
            else 0
        )
        print(f"  {stem}: {n_boxes} box(es) -> {out_path.name}")

    print()
    print(f"Done. Open every file in {out_dir} and check:")
    print("  - every box sits tightly on a real object, no visible offset")
    print(
        "  - no box is comically oversized/undersized (a sign the normalization is off)"
    )
    print(
        "  - the (expected) zero-box frame, if it's in your sample, really has no objects in it"
    )


if __name__ == "__main__":
    main()
