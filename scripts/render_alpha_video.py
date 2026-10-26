"""Render one sequence as a video: predicted boxes and the gate's alpha, clean vs corrupted.

Reads the saved run directories written by scripts/evaluate_robustness.py (no GPU
or model needed) and places two columns side by side per frame, clean on the left
and corrupted on the right, each with its frame and boxes above its alpha bar.

The corrupted RGB is rebuilt with the same gamma darkening the evaluation used, so
the frame shown is the one the model saw. Frames are written as PNGs and joined
with ffmpeg.

    python scripts/render_alpha_video.py \
        --sequence-dir zurich_city_15_a \
        --clean-run yolo26s_gated_test_clean_02deaf2 \
        --corrupt-run yolo26s_gated_test_gamma_darkening_s2_02deaf2 \
        --out out/viz/zurich_city_15_a_alpha.mp4
"""

import argparse
import csv
import gzip
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from corruptions.rgb import apply_gamma_darkening
from dataset import CLASS_NAMES

# One colour per class (BGR), picked to stay distinguishable on dark frames.
CLASS_COLORS = [
    (0, 165, 255),  # pedestrian
    (255, 0, 255),  # rider
    (0, 255, 0),  # car
    (255, 255, 0),  # bus
    (0, 0, 255),  # truck
    (255, 128, 0),  # bicycle
    (0, 255, 255),  # motorcycle
    (255, 255, 255),  # train
]

BAR_H = 36
LABEL_H = 22
GAP = 8
BG = (24, 24, 24)
BAR_FILL = (77, 46, 224)  # BGR of #E02E4D
BAR_TRACK = (60, 60, 60)
FONT_PATHS = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def load_font(size):
    """A TrueType face with an unslashed zero; Hershey (cv2) draws a slashed one."""
    for path in FONT_PATHS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


FONT_BOX = load_font(13)
FONT_UI = load_font(18)


class Texts:
    """Text queued during cv2 drawing, then rendered in one PIL pass per canvas."""

    def __init__(self):
        self.items = []

    def add(self, xy, text, font, color_bgr):
        self.items.append((xy, text, font, color_bgr[::-1]))

    def render(self, canvas):
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        for xy, text, font, color_rgb in self.items:
            draw.text(xy, text, font=font, fill=color_rgb)
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def load_alpha(run_dir, sequence):
    """frame index -> alpha for one sequence."""
    with open(run_dir / "gate_log.csv", newline="") as f:
        return {
            int(r["frame"]): float(r["alpha"])
            for r in csv.DictReader(f)
            if r["sequence"] == sequence
        }


def load_boxes(run_dir, sequence, conf_thresh):
    """frame index -> list of (x1, y1, x2, y2, conf, cls) at or above conf_thresh."""
    boxes = defaultdict(list)
    with gzip.open(run_dir / "predictions.csv.gz", "rt", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r["sequence"] != sequence or float(r["conf"]) < conf_thresh:
                continue
            boxes[int(r["frame"])].append(
                (
                    float(r["x1"]),
                    float(r["y1"]),
                    float(r["x2"]),
                    float(r["y2"]),
                    float(r["conf"]),
                    int(float(r["cls"])),
                )
            )
    return boxes


def load_target_counts(run_dir, sequence):
    """frame index -> number of ground-truth boxes for one sequence."""
    counts = defaultdict(int)
    with gzip.open(run_dir / "targets.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["sequence"] == sequence:
                counts[int(r["frame"])] += 1
    return counts


def draw_boxes(img, boxes, texts, origin):
    """Draw boxes on img; queue their labels on `texts` at the panel's canvas offset."""
    ox, oy = origin
    for x1, y1, x2, y2, conf, cls in boxes:
        color = CLASS_COLORS[cls % len(CLASS_COLORS)]
        p1, p2 = (round(x1), round(y1)), (round(x2), round(y2))
        cv2.rectangle(img, p1, p2, color, 2)
        text = f"{CLASS_NAMES[cls]} {conf:.2f}"
        l, t, r, b = FONT_BOX.getbbox(text)
        tw, th = r - l, b - t
        top = max(p1[1] - th - 6, 0)
        cv2.rectangle(img, (p1[0], top), (p1[0] + tw + 6, top + th + 6), color, -1)
        texts.add((ox + p1[0] + 3 - l, oy + top + 3 - t), text, FONT_BOX, (0, 0, 0))


def draw_alpha_bar(width, alpha, texts, origin):
    """Bar of BAR_H rows: filled from the left to alpha on a 0..1 track, with the value."""
    ox, oy = origin
    bar = np.full((BAR_H, width, 3), BG, np.uint8)
    x0, x1, y0, y1 = 60, width - 12, 8, BAR_H - 8
    cv2.rectangle(bar, (x0, y0), (x1, y1), BAR_TRACK, -1)
    cv2.rectangle(bar, (x0, y0), (x0 + round((x1 - x0) * alpha), y1), BAR_FILL, -1)
    texts.add((ox + 8, oy + 8), "alpha", FONT_UI, (230, 230, 230))
    texts.add((ox + x1 - 38, oy + 8), f"{alpha:.2f}", FONT_UI, (255, 255, 255))
    return bar


def label_strip(width, text, counts, texts, origin):
    """Title on the left, 'Detected n / Ground truth m' right-aligned."""
    ox, oy = origin
    texts.add((ox + 8, oy + 2), text, FONT_UI, (255, 255, 255))
    count_text = f"Detected {counts[0]} / Ground truth {counts[1]}"
    right = FONT_UI.getbbox(count_text)[2]
    texts.add((ox + width - right - 8, oy + 2), count_text, FONT_UI, (255, 255, 255))
    return np.full((LABEL_H, width, 3), BG, np.uint8)


def render_column(image, boxes, n_gt, alpha, title, origin, texts):
    """Label strip, frame with boxes, alpha bar stacked; origin is the column's canvas offset."""
    width = image.shape[1]
    ox, oy = origin
    strip = label_strip(width, title, (len(boxes), n_gt), texts, origin)
    frame = image.copy()
    draw_boxes(frame, boxes, texts, (ox, oy + LABEL_H))
    bar = draw_alpha_bar(width, alpha, texts, (ox, oy + LABEL_H + frame.shape[0]))
    return np.vstack([strip, frame, bar])


def corrupt(image_bgr, name, severity):
    if name != "gamma_darkening":
        raise SystemExit(f"Only gamma_darkening is supported, got {name!r}")
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    out = apply_gamma_darkening(rgb, severity=severity)
    out = np.rint(np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequence-dir", type=Path, required=True, help="DSEC sequence folder (images/left/distorted/...)")
    ap.add_argument("--clean-run", type=Path, required=True)
    ap.add_argument("--corrupt-run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output .mp4")
    ap.add_argument("--conf", type=float, default=0.25, help="minimum confidence of boxes drawn")
    ap.add_argument("--fps", type=float, default=20.0, help="DSEC frames are 20 Hz")
    ap.add_argument("--max-frames", type=int, default=None, help="render only the first N frames (for testing)")
    args = ap.parse_args()

    sequence = args.sequence_dir.name
    corrupt_cfg = json.loads((args.corrupt_run / "config.json").read_text())
    corruption, severity = corrupt_cfg["corruption"], corrupt_cfg["severity"]

    alpha_clean = load_alpha(args.clean_run, sequence)
    alpha_bad = load_alpha(args.corrupt_run, sequence)
    boxes_clean = load_boxes(args.clean_run, sequence, args.conf)
    boxes_bad = load_boxes(args.corrupt_run, sequence, args.conf)
    n_gt = load_target_counts(args.clean_run, sequence)
    frames = sorted(alpha_clean)
    if args.max_frames:
        frames = frames[: args.max_frames]

    image_dir = args.sequence_dir / "images/left/distorted"
    title_clean = "Clean"
    title_bad = f"{corruption.replace('_', ' ').title()} (severity {severity})"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for i, frame in enumerate(frames):
            # Log row `frame` is the sample whose target image is frame + 1 (front sync).
            image = cv2.imread(str(image_dir / f"{frame + 1:06d}.png"))
            if image is None:
                raise SystemExit(f"Missing image for frame {frame}")
            width = image.shape[1]

            bad = corrupt(image, corruption, severity)

            texts = Texts()
            left = render_column(
                image, boxes_clean.get(frame, []), n_gt[frame], alpha_clean[frame],
                title_clean, (0, 0), texts,
            )
            right = render_column(
                bad, boxes_bad.get(frame, []), n_gt[frame], alpha_bad[frame],
                title_bad, (width + GAP, 0), texts,
            )
            gap = np.full((left.shape[0], GAP, 3), BG, np.uint8)
            canvas = texts.render(np.hstack([left, gap, right]))
            cv2.imwrite(str(Path(tmp) / f"{i:06d}.png"), canvas)

        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(args.fps),
                "-i", str(Path(tmp) / "%06d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                str(args.out),
            ],
            check=True,
        )
    print(f"Wrote {args.out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
