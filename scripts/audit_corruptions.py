"""
Picks one random DSEC sample and runs every corruption defined in
src/corruptions, then exports two views of the result for a visual audit:

- "pipeline" view: exactly what the model receives. This is post log1p +
per-channel normalization.
- "raw" view: the corruption's direct output, BEFORE collate_fn ever runs

Each view gets its own contact sheet plus a diff contact sheet:
    contact_sheet_pipeline.png       contact_sheet_pipeline_diff.png
    contact_sheet_raw.png            contact_sheet_raw_diff.png

The pipeline diff is contrast-stretched per panel due to normalization.
The raw diff is NOT stretched.

Usage:
    python audit_corruptions.py --data_dir /path/to/dsec --split test --seed 0
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dataset import DSECDetection, build_event_histogram
from corruptions.modality import RGB_CORRUPTIONS, EVENT_CORRUPTIONS, ModalityCorruptor

SEVERITIES = (1, 2)


def render_event_pipeline(events, height=480, width=640):
    hist = build_event_histogram(events, height=height, width=width).numpy()
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[..., 0] = np.clip(hist[0] * 255.0, 0, 255).astype(
        np.uint8
    )  # positive -> blue
    canvas[..., 2] = np.clip(hist[1] * 255.0, 0, 255).astype(
        np.uint8
    )  # negative -> red
    return canvas


def render_event_raw(events, height=480, width=640):
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    xs = np.asarray(events["x"]).astype(np.int64)
    ys = np.asarray(events["y"]).astype(np.int64)
    ps = np.asarray(events["p"])

    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    xs, ys, ps = xs[valid], ys[valid], ps[valid]

    colours = np.where((ps == 0)[:, None], np.array([0, 0, 255]), np.array([255, 0, 0]))
    canvas[ys, xs] = colours  # duplicate (y, x) -> last event wins per pixel
    return canvas


def diff_image(a, b, stretch=True):
    """|a - b| per pixel. stretch=True contrast-stretches to its own max so a
    subtle difference isn't just near-black; stretch=False leaves it at true
    scale."""
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    if stretch:
        peak = diff.max()
        if peak > 0:
            diff = diff.astype(np.float32) / peak * 255.0
    return diff.astype(np.uint8)


def render_event_pipeline_diff(clean_events, corrupted_events, height=480, width=640):
    """per-channel |corrupted - clean| pipeline-histogram difference, each
    channel contrast-stretched to its own max."""
    clean_hist = build_event_histogram(clean_events, height=height, width=width).numpy()
    corrupted_hist = build_event_histogram(
        corrupted_events, height=height, width=width
    ).numpy()
    diff = np.abs(corrupted_hist - clean_hist)

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for channel_idx, bgr_idx in ((0, 0), (1, 2)):  # positive -> Blue, negative -> Red
        channel_diff = diff[channel_idx]
        peak = channel_diff.max()
        if peak > 1e-6:
            channel_diff = channel_diff / peak
        canvas[..., bgr_idx] = np.clip(channel_diff * 255.0, 0, 255).astype(np.uint8)
    return canvas


def label(image, text, thickness=1, max_font_scale=0.6, min_font_scale=0.3):
    labeled = image.copy()
    width = labeled.shape[1]
    font = cv2.FONT_HERSHEY_SIMPLEX

    font_scale = max_font_scale
    (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
    while text_w > width - 8 and font_scale > min_font_scale:
        font_scale -= 0.05
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)

    bar_height = text_h + 10
    cv2.rectangle(labeled, (0, 0), (width, bar_height), (0, 0, 0), -1)
    cv2.putText(
        labeled,
        text,
        (4, bar_height - 6),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    return labeled


def build_row(panels, thumb_scale):
    thumbs = []
    for image, text in panels:
        resized = cv2.resize(
            image, None, fx=thumb_scale, fy=thumb_scale, interpolation=cv2.INTER_AREA
        )
        thumbs.append(label(resized, text))
    return np.hstack(thumbs)


def write_sheet(out_dir, filename, rgb_panels, event_panels, thumb_scale):
    sheet = np.vstack(
        [build_row(rgb_panels, thumb_scale), build_row(event_panels, thumb_scale)]
    )
    cv2.imwrite(str(out_dir / filename), sheet)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="selects the sample AND seeds every corruption",
    )
    parser.add_argument("--out_dir", default="out/corruption_audit")
    parser.add_argument(
        "--thumb_scale",
        type=float,
        default=0.4,
        help="scale factor for the combined contact sheets",
    )
    args = parser.parse_args()

    dataset = DSECDetection(data_dir=args.data_dir, split=args.split)
    sample_index = int(np.random.default_rng(args.seed).integers(len(dataset)))
    sample = dataset[sample_index]
    print(
        f"Sample {sample_index}/{len(dataset)}: {sample['name']} @ t={sample['timestamp']}"
    )

    out_dir = Path(args.out_dir) / f"{args.seed}_{sample_index}"
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_rgb = sample["image"]
    clean_events = sample["events"]
    clean_event_pipeline = render_event_pipeline(clean_events)
    clean_event_raw = render_event_raw(clean_events)
    cv2.imwrite(str(out_dir / "rgb_clean.png"), clean_rgb)
    cv2.imwrite(str(out_dir / "event_clean_pipeline.png"), clean_event_pipeline)
    cv2.imwrite(str(out_dir / "event_clean_raw.png"), clean_event_raw)

    rgb_pipeline_panels = [(clean_rgb, "rgb: clean")]
    rgb_raw_panels = [(clean_rgb, "rgb: clean")]
    rgb_pipeline_diff_panels = []
    rgb_raw_diff_panels = []

    event_pipeline_panels = [(clean_event_pipeline, "event: clean")]
    event_raw_panels = [(clean_event_raw, "event: clean")]
    event_pipeline_diff_panels = []
    event_raw_diff_panels = []

    for corruption in RGB_CORRUPTIONS:
        for severity in SEVERITIES:
            corruptor = ModalityCorruptor("rgb", corruption, severity, seed=args.seed)
            corrupted = corruptor(sample, sample_index=sample_index)["image"]
            name = f"rgb_{corruption}_sev{severity}"
            cv2.imwrite(str(out_dir / f"{name}.png"), corrupted)

            rgb_pipeline_panels.append((corrupted, name))
            rgb_raw_panels.append((corrupted, name))
            rgb_pipeline_diff_panels.append(
                (diff_image(corrupted, clean_rgb, stretch=True), f"diff: {name}")
            )
            rgb_raw_diff_panels.append(
                (diff_image(corrupted, clean_rgb, stretch=False), f"diff: {name}")
            )

    for corruption in EVENT_CORRUPTIONS:
        for severity in SEVERITIES:
            corruptor = ModalityCorruptor("event", corruption, severity, seed=args.seed)
            corrupted_events = corruptor(sample, sample_index=sample_index)["events"]
            name = f"event_{corruption}_sev{severity}"

            pipeline_render = render_event_pipeline(corrupted_events)
            raw_render = render_event_raw(corrupted_events)
            cv2.imwrite(str(out_dir / f"{name}_pipeline.png"), pipeline_render)
            cv2.imwrite(str(out_dir / f"{name}_raw.png"), raw_render)

            event_pipeline_panels.append((pipeline_render, name))
            event_raw_panels.append((raw_render, name))
            event_pipeline_diff_panels.append(
                (
                    render_event_pipeline_diff(clean_events, corrupted_events),
                    f"diff: {name}",
                )
            )
            event_raw_diff_panels.append(
                (
                    diff_image(raw_render, clean_event_raw, stretch=False),
                    f"diff: {name}",
                )
            )

    write_sheet(
        out_dir,
        "contact_sheet_pipeline.png",
        rgb_pipeline_panels,
        event_pipeline_panels,
        args.thumb_scale,
    )
    write_sheet(
        out_dir,
        "contact_sheet_pipeline_diff.png",
        rgb_pipeline_diff_panels,
        event_pipeline_diff_panels,
        args.thumb_scale,
    )
    write_sheet(
        out_dir,
        "contact_sheet_raw.png",
        rgb_raw_panels,
        event_raw_panels,
        args.thumb_scale,
    )
    write_sheet(
        out_dir,
        "contact_sheet_raw_diff.png",
        rgb_raw_diff_panels,
        event_raw_diff_panels,
        args.thumb_scale,
    )
    print("done")


if __name__ == "__main__":
    main()
