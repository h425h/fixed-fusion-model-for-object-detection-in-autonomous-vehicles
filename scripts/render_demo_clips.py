"""Render the client-demo clips: several models side by side on one sequence window.

Replays the run directories written by scripts/evaluate_robustness.py, so no GPU
and no model are needed. Each column is one model's predictions over the frame
that model actually saw; gated columns also carry the per-frame alpha bar.

Frame indices in gate_log.csv / predictions.csv.gz are global across the split.
This script takes global indices and resolves the sequence and image itself, so
the numbers from the run directories can be passed through unchanged.

    python scripts/render_demo_clips.py --clip v1_gamma_night
    python scripts/render_demo_clips.py --clip all --max-frames 40   # quick check

Event corruptions are applied through src/corruptions/modality.py, the same
deterministic wrapper the evaluation used, so the degraded input shown is the
input the model received.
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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from corruptions.modality import ModalityCorruptor  # noqa: E402
from dataset import CLASS_NAMES, DSECDetection, build_event_histogram  # noqa: E402

EVAL = REPO / "results_drop/Training_Configs_Results/Latest/yolo26s"
RANDALPHA = EVAL / "randalpha/eval_results"

# Per-class box colours (BGR), chosen to stay legible on dark frames.
CLASS_COLORS = [
    (0, 165, 255),   # pedestrian
    (255, 0, 255),   # rider
    (0, 255, 0),     # car
    (255, 255, 0),   # bus
    (0, 0, 255),     # truck
    (255, 128, 0),   # bicycle
    (0, 255, 255),   # motorcycle
    (255, 255, 255),  # train
]
GT_COLOR = (120, 120, 120)

BAR_H, LABEL_H, GAP, TITLE_H = 34, 24, 8, 46
BG = (24, 24, 24)
BAR_FILL = (77, 46, 224)
BAR_TRACK = (60, 60, 60)
FONT_PATHS = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def load_font(size):
    for path in FONT_PATHS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


FONT_BOX = load_font(12)
FONT_UI = load_font(17)
FONT_TITLE = load_font(21)
FONT_SUB = load_font(14)


def ffmpeg_exe():
    """System ffmpeg if present, else the imageio-ffmpeg bundled binary."""
    from shutil import which

    exe = which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


class Texts:
    """Text queued during cv2 drawing, rendered in one PIL pass per canvas."""

    def __init__(self):
        self.items = []

    def add(self, xy, text, font, color_bgr):
        self.items.append((xy, text, font, color_bgr[::-1]))

    def render(self, canvas):
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        for xy, text, font, rgb in self.items:
            draw.text(xy, text, font=font, fill=rgb)
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------- run directories

def load_alpha(run_dir, sequence):
    path = run_dir / "gate_log.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {
            int(r["frame"]): float(r["alpha"])
            for r in csv.DictReader(f)
            if r["sequence"] == sequence
        }


def load_boxes(run_dir, sequence, conf_thresh, lo, hi):
    """frame -> [(x1,y1,x2,y2,conf,cls)] for frames in [lo, hi]."""
    boxes = defaultdict(list)
    with gzip.open(run_dir / "predictions.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["sequence"] != sequence:
                continue
            frame = int(r["frame"])
            if not (lo <= frame <= hi) or float(r["conf"]) < conf_thresh:
                continue
            boxes[frame].append(
                (
                    float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]),
                    float(r["conf"]), int(float(r["cls"])),
                )
            )
    return boxes


def load_targets(run_dir, sequence, lo, hi):
    boxes = defaultdict(list)
    with gzip.open(run_dir / "targets.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["sequence"] != sequence:
                continue
            frame = int(r["frame"])
            if lo <= frame <= hi:
                boxes[frame].append(
                    (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]),
                     int(float(r["cls"])))
                )
    return boxes


def sequence_offsets(run_dir):
    """sequence -> first global frame index, from a run's gate log or targets."""
    first = {}
    path = run_dir / "gate_log.csv"
    if path.exists():
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                s, fr = r["sequence"], int(r["frame"])
                if s not in first or fr < first[s]:
                    first[s] = fr
        return first
    with gzip.open(run_dir / "targets.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            s, fr = r["sequence"], int(r["frame"])
            if s not in first or fr < first[s]:
                first[s] = fr
    return first


# --------------------------------------------------------------- drawing

def event_preview(hist):
    """2-channel normalised histogram -> BGR image. Blue positive, red negative."""
    pos = hist[0].numpy() if hasattr(hist[0], "numpy") else hist[0]
    neg = hist[1].numpy() if hasattr(hist[1], "numpy") else hist[1]
    img = np.full((*pos.shape, 3), 255, np.uint8)
    p = np.clip(pos, 0, 1)
    n = np.clip(neg, 0, 1)
    img[..., 0] = np.clip(255 - n * 255, 0, 255)      # B
    img[..., 1] = np.clip(255 - (p + n) * 180, 0, 255)  # G
    img[..., 2] = np.clip(255 - p * 255, 0, 255)      # R
    return img


def brightened_inset(image, texts, origin, frac=0.34, gain=6.0):
    """A gain-boosted corner inset, so a near-black frame stays readable on screen.

    Purely a viewing aid: the model saw the un-brightened frame.
    """
    h, w = image.shape[:2]
    iw, ih = int(w * frac), int(h * frac)
    small = cv2.resize(image, (iw, ih), interpolation=cv2.INTER_AREA)
    boosted = np.clip(small.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    x0, y0 = w - iw - 6, h - ih - 6
    image[y0:y0 + ih, x0:x0 + iw] = boosted
    cv2.rectangle(image, (x0, y0), (x0 + iw, y0 + ih), (90, 90, 90), 1)
    ox, oy = origin
    texts.add((ox + x0 + 4, oy + y0 + 2), f"x{gain:.0f} view only", FONT_BOX,
              (200, 200, 200))


def draw_boxes(img, boxes, texts, origin, draw_conf=True):
    ox, oy = origin
    for box in boxes:
        x1, y1, x2, y2 = box[:4]
        cls = box[-1]
        conf = box[4] if draw_conf and len(box) == 6 else None
        color = CLASS_COLORS[cls % len(CLASS_COLORS)]
        p1, p2 = (round(x1), round(y1)), (round(x2), round(y2))
        cv2.rectangle(img, p1, p2, color, 2)
        if conf is None:
            continue
        text = f"{CLASS_NAMES[cls]} {conf:.2f}"
        l, t, r, b = FONT_BOX.getbbox(text)
        tw, th = r - l, b - t
        top = max(p1[1] - th - 6, 0)
        cv2.rectangle(img, (p1[0], top), (p1[0] + tw + 6, top + th + 6), color, -1)
        texts.add((ox + p1[0] + 3 - l, oy + top + 3 - t), text, FONT_BOX, (0, 0, 0))


def draw_gt(img, boxes):
    for x1, y1, x2, y2, _cls in boxes:
        cv2.rectangle(img, (round(x1), round(y1)), (round(x2), round(y2)), GT_COLOR, 1)


def alpha_bar(width, alpha, texts, origin):
    ox, oy = origin
    bar = np.full((BAR_H, width, 3), BG, np.uint8)
    x0, x1, y0, y1 = 56, width - 58, 8, BAR_H - 8
    cv2.rectangle(bar, (x0, y0), (x1, y1), BAR_TRACK, -1)
    cv2.rectangle(bar, (x0, y0), (x0 + round((x1 - x0) * alpha), y1), BAR_FILL, -1)
    mid = x0 + (x1 - x0) // 2
    cv2.line(bar, (mid, y0), (mid, y1), (140, 140, 140), 1)
    texts.add((ox + 8, oy + 7), "alpha", FONT_UI, (230, 230, 230))
    texts.add((ox + x1 + 8, oy + 7), f"{alpha:.2f}", FONT_UI, (255, 255, 255))
    return bar


def flat_bar(width, text):
    return np.full((BAR_H, width, 3), BG, np.uint8), text


def column(image, preds, gts, alpha, title, counts, origin, texts, note=None,
           inset=False):
    """Label strip, frame with boxes, then an alpha bar or a static note."""
    width = image.shape[1]
    ox, oy = origin
    strip = np.full((LABEL_H, width, 3), BG, np.uint8)
    texts.add((ox + 8, oy + 3), title, FONT_UI, (255, 255, 255))
    ctext = f"{counts[0]}/{counts[1]}"
    texts.add((ox + width - FONT_UI.getbbox(ctext)[2] - 8, oy + 3), ctext,
              FONT_UI, (190, 190, 190))

    frame = image.copy()
    if inset:
        brightened_inset(frame, texts, (ox, oy + LABEL_H))
    if gts:
        draw_gt(frame, gts)
    draw_boxes(frame, preds, texts, (ox, oy + LABEL_H))

    base = oy + LABEL_H + frame.shape[0]
    if alpha is None:
        bar = np.full((BAR_H, width, 3), BG, np.uint8)
        if note:
            texts.add((ox + 8, base + 7), note, FONT_UI, (150, 150, 150))
    else:
        bar = alpha_bar(width, alpha, texts, (ox, base))
    return np.vstack([strip, frame, bar])


# --------------------------------------------------------------- clip specs

def run(name):
    return RANDALPHA / name


CLIPS = {
    "clean_all_models": dict(
        sequence="thun_02_a", lo=3204, hi=3704, corruption="clean", severity=None,
        grid=(2, 2),
        title="Clean comparison: thun_02_a (test split)",
        columns=[
            ("RGB-only", EVAL / "rgb/eval_results/yolo26s_rgb_test_clean_dd16352", "rgb", False),
            ("Event-only", EVAL / "event/eval_results/yolo26s_event_test_clean_647f58e", "event", False),
            ("Fixed fusion", run("yolo26s_fusion_test_clean_02deaf2"), "rgb", False),
            ("Deterministic gate", run("yolo26s_gated_test_clean_02deaf2"), "rgb", True),
        ],
    ),
    "gamma_darkening_s2": dict(
        sequence="zurich_city_12_a", lo=14483, hi=15047,
        corruption="gamma_darkening", severity=2, inset=True,
        title="Gamma darkening, severity 2 (I^2.8): zurich_city_12_a (test split)",
        columns=[
            ("RGB-only", EVAL / "rgb/eval_results/yolo26s_rgb_test_gamma_darkening_s2_dd16352", "rgb", False),
            ("Fixed fusion", run("yolo26s_fusion_test_gamma_darkening_s2_02deaf2"), "rgb", False),
            ("Deterministic gate", run("yolo26s_gated_test_gamma_darkening_s2_02deaf2"), "rgb", True),
        ],
    ),
    "overexposure_s2": dict(
        sequence="thun_02_a", lo=6475, hi=6975,
        corruption="overexposure", severity=2,
        title="Overexposure, severity 2 (3.5I + 0.15): thun_02_a (test split)",
        columns=[
            ("RGB-only", EVAL / "rgb/eval_results/yolo26s_rgb_test_overexposure_s2_dd16352", "rgb", False),
            ("Fixed fusion", run("yolo26s_fusion_test_overexposure_s2_02deaf2"), "rgb", False),
            ("Deterministic gate", run("yolo26s_gated_test_overexposure_s2_02deaf2"), "rgb", True),
        ],
    ),
    "event_dropout_s2": dict(
        sequence="interlaken_01_a", lo=10344, hi=10944,
        corruption="event_dropout", severity=2,
        title="Event dropout, severity 2 (85% of events removed): interlaken_01_a (test split)",
        columns=[
            ("Event-only", EVAL / "event/eval_results/yolo26s_event_test_event_dropout_s2_647f58e", "event", False),
            ("Fixed fusion", run("yolo26s_fusion_test_event_dropout_s2_02deaf2"), "rgb", False),
            ("Deterministic gate", run("yolo26s_gated_test_event_dropout_s2_02deaf2"), "rgb", True),
        ],
    ),
    "background_noise_s2": dict(
        sequence="zurich_city_12_a", lo=14328, hi=14892,
        corruption="background_noise", severity=2, inset=True,
        title="Background noise, severity 2 (0.70 noise events/pixel): zurich_city_12_a (test split)",
        columns=[
            ("Event-only", EVAL / "event/eval_results/yolo26s_event_test_background_noise_s2_647f58e", "event", False),
            ("Fixed fusion", run("yolo26s_fusion_test_background_noise_s2_02deaf2"), "rgb", False),
            ("Deterministic gate", run("yolo26s_gated_test_background_noise_s2_02deaf2"), "rgb", True),
        ],
    ),
    # Severity ladder: the same frames at clean, severity 1 and severity 2.
    "gamma_darkening_severity": dict(
        sequence="zurich_city_15_a", lo=36, hi=536,
        corruption="gamma_darkening", severity=None, severity_ladder=True,
        title="Gamma darkening severity ladder: zurich_city_15_a (test split)",
        columns=[
            ("Clean", run("yolo26s_gated_test_clean_02deaf2"), "rgb", True, None),
            ("Severity 1 (I^1.8)", run("yolo26s_gated_test_gamma_darkening_s1_02deaf2"), "rgb", True, 1),
            ("Severity 2 (I^2.8)", run("yolo26s_gated_test_gamma_darkening_s2_02deaf2"), "rgb", True, 2),
        ],
    ),
}


def render_clip(key, spec, data_dir, out_dir, conf, fps, max_frames, scale):
    sequence = spec["sequence"]
    lo, hi = spec["lo"], spec["hi"]
    corruption, severity = spec["corruption"], spec["severity"]
    ladder = spec.get("severity_ladder", False)
    grid = spec.get("grid")

    ref_run = spec["columns"][-1][1]
    offsets = sequence_offsets(ref_run)
    if sequence not in offsets:
        raise SystemExit(f"{key}: {sequence} absent from {ref_run}")
    offset = offsets[sequence]

    def make_ds(corr_name, sev):
        """A dataset whose loader applies one corruption, or none."""
        if corr_name == "clean" or sev is None:
            return DSECDetection(data_dir, "test")
        modality = "rgb" if corr_name in ("gamma_darkening", "overexposure") else "event"
        return DSECDetection(data_dir, "test", corruptor=ModalityCorruptor(
            modality, corr_name, severity=sev, seed=3888))

    shared_ds = None if ladder else make_ds(corruption, severity)

    cols = []
    for entry in spec["columns"]:
        title, run_dir, shows, gated = entry[:4]
        col_sev = entry[4] if len(entry) > 4 else None
        if not Path(run_dir).is_dir():
            raise SystemExit(f"{key}: missing run directory {run_dir}")
        cols.append(dict(
            title=title, shows=shows, gated=gated,
            ds=make_ds(corruption, col_sev) if ladder else None,
            preds=load_boxes(Path(run_dir), sequence, conf, lo, hi),
            alpha=load_alpha(Path(run_dir), sequence) if gated else {},
        ))
    targets = load_targets(Path(ref_run), sequence, lo, hi)

    frames = list(range(lo, hi + 1))
    if max_frames:
        frames = frames[:max_frames]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{key}.mp4"
    print(f"[{key}] {sequence} frames {lo}-{hi} ({len(frames)}) -> {out_path}")

    with tempfile.TemporaryDirectory() as tmp:
        for i, frame in enumerate(frames):
            gts = targets.get(frame, [])
            texts = Texts()
            panels = []

            if not ladder:
                sample = shared_ds[frame]
                rgb_img = sample["image"]
                ev_img = event_preview(build_event_histogram(sample["events"]))

            for n, col in enumerate(cols):
                if ladder:
                    sample = col["ds"][frame]
                    base = sample["image"]
                else:
                    base = rgb_img if col["shows"] == "rgb" else ev_img

                width = base.shape[1]
                if grid:
                    rows_n, cols_n = grid
                    gx, gy = n % cols_n, n // cols_n
                    ox = gx * (width + GAP)
                    oy = TITLE_H + gy * (LABEL_H + base.shape[0] + BAR_H + GAP)
                else:
                    ox, oy = n * (width + GAP), TITLE_H

                a = col["alpha"].get(frame) if col["gated"] else None
                if col["gated"]:
                    note = None
                elif "Fixed" in col["title"]:
                    note = "fixed alpha 0.50"
                else:
                    note = "single modality"
                panels.append(column(
                    base, col["preds"].get(frame, []), gts, a, col["title"],
                    (len(col["preds"].get(frame, [])), len(gts)),
                    (ox, oy), texts, note,
                    inset=spec.get("inset", False) and col["shows"] == "rgb",
                ))

            if grid:
                rows_n, cols_n = grid
                strips = []
                for r in range(rows_n):
                    row = panels[r * cols_n:(r + 1) * cols_n]
                    if not row:
                        continue
                    acc = row[0]
                    for p in row[1:]:
                        acc = np.hstack(
                            [acc, np.full((p.shape[0], GAP, 3), BG, np.uint8), p])
                    strips.append(acc)
                body = strips[0]
                for st in strips[1:]:
                    body = np.vstack(
                        [body, np.full((GAP, body.shape[1], 3), BG, np.uint8), st])
            else:
                body = panels[0]
                for p in panels[1:]:
                    body = np.hstack(
                        [body, np.full((p.shape[0], GAP, 3), BG, np.uint8), p])

            body_w = body.shape[1]
            header = np.full((TITLE_H, body_w, 3), BG, np.uint8)
            texts.add((8, 12), spec["title"], FONT_TITLE, (255, 255, 255))
            canvas = texts.render(np.vstack([header, body]))

            if scale != 1.0:
                canvas = cv2.resize(
                    canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )
            h, w = canvas.shape[:2]
            if h % 2 or w % 2:
                canvas = canvas[: h - h % 2, : w - w % 2]
            cv2.imwrite(str(Path(tmp) / f"{i:06d}.png"), canvas)

            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(frames)}")

        subprocess.run(
            [ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(fps),
             "-i", str(Path(tmp) / "%06d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "20", str(out_path)],
            check=True,
        )
    print(f"[{key}] wrote {out_path} ({len(frames)} frames)")
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", default="all", help=f"one of {', '.join(CLIPS)} or 'all'")
    ap.add_argument("--data-dir", default=str(REPO / "dsec"))
    ap.add_argument("--out-dir", type=Path, default=REPO / "media/demo")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()

    keys = list(CLIPS) if args.clip == "all" else [args.clip]
    for key in keys:
        if key not in CLIPS:
            raise SystemExit(f"unknown clip {key!r}; choose from {', '.join(CLIPS)}")
        render_clip(key, CLIPS[key], args.data_dir, args.out_dir,
                    args.conf, args.fps, args.max_frames, args.scale)


if __name__ == "__main__":
    main()
