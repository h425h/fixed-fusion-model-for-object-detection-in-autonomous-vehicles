#!/usr/bin/env python3
"""
compare_event_representations.py

For a single RGB frame, render the causal event window two ways and put them
side by side:

  A) ONE 50 ms window  -> all events accumulated into one histogram
  B) the same 50 ms     -> split into 5 x 10 ms bins (oldest -> newest)

Event rendering follows src/verify_annotations.py:render_event_histogram
(white background, red = negative polarity, blue = positive polarity).
Ground-truth boxes from object_detections/left/tracks.npy are drawn on every
panel when present.

Usage:
    python scripts/compare_event_representations.py --seq dsec/train/interlaken_00_c
    python scripts/compare_event_representations.py --seq dsec/train/interlaken_00_c --frame 300
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import h5py
import hdf5plugin  # noqa: F401  registers the blosc codec h5py needs for DSEC events
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

H, W = 480, 640
CLASSES = (
    "pedestrian",
    "rider",
    "car",
    "bus",
    "truck",
    "bicycle",
    "motorcycle",
    "train",
)
RED = np.array([255, 0, 0], dtype=np.uint8)  # negative polarity (p == 0)
BLUE = np.array([0, 0, 255], dtype=np.uint8)  # positive polarity (p != 0)


def open_events(seq: Path):
    f = h5py.File(seq / "events/left/events.h5", "r")
    t_offset = int(f["t_offset"][()]) if "t_offset" in f else 0
    ms_to_idx = f["ms_to_idx"][:]
    return f, t_offset, ms_to_idx


def events_in_window(f, t_offset, ms_to_idx, t_min_us, t_max_us):
    """Port of DSECSequence.get_events_in_timewindow (src/dataset.py)."""
    max_ms = len(ms_to_idx) - 1
    i0 = min(max(0, int((t_min_us - t_offset) // 1000)), max_ms)
    i1 = min(max(0, int((t_max_us - t_offset) // 1000) + 1), max_ms)
    a, b = int(ms_to_idx[i0]), int(ms_to_idx[i1])
    ev = f["events"]
    xs, ys, ps = ev["x"][a:b], ev["y"][a:b], ev["p"][a:b]
    ts = ev["t"][a:b].astype(np.int64) + t_offset
    m = (ts >= t_min_us) & (ts <= t_max_us)
    return xs[m], ys[m], ps[m]


def render_event_histogram(xs, ys, ps):
    """White canvas, red = negative, blue = positive. Vectorised form of
    src/verify_annotations.py:render_event_histogram (last event wins per pixel)."""
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    valid = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    xs, ys, ps = xs[valid].astype(np.int64), ys[valid].astype(np.int64), ps[valid]
    colours = np.where((ps == 0)[:, None], RED, BLUE)
    canvas[ys, xs] = (
        colours  # duplicate (y, x) -> last assignment wins, == the original loop
    )
    return canvas


def frame_boxes(seq: Path, t_frame: int):
    p = seq / "object_detections/left/tracks.npy"
    if not p.exists():
        return []
    tr = np.load(p)
    lo = np.searchsorted(tr["t"], t_frame, "left")
    hi = np.searchsorted(tr["t"], t_frame, "right")
    return [
        (float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"]), int(r["class_id"]))
        for r in tr[lo:hi]
    ]


def draw_boxes(ax, boxes):
    for x, y, w, h, c in boxes:
        ax.add_patch(
            Rectangle((x, y), w, h, fill=False, edgecolor="lime", linewidth=1.1)
        )
        name = CLASSES[c] if 0 <= c < len(CLASSES) else str(c)
        ax.text(
            x,
            max(0, y - 2),
            name,
            color="black",
            fontsize=6,
            bbox=dict(facecolor="lime", edgecolor="none", pad=0.4),
        )


def strip(ax):
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=Path, required=True)
    ap.add_argument(
        "--frame",
        type=int,
        default=None,
        help="frame index; default = auto-pick a high-motion frame",
    )
    ap.add_argument("--delta-us", type=int, default=50_000)
    ap.add_argument("--bins", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("docs/event-binning"))
    args = ap.parse_args()

    seq = args.seq
    ts = np.genfromtxt(seq / "images/timestamps.txt", dtype="int64")
    images = sorted((seq / "images/left/distorted").glob("*.png"))
    f, t_offset, ms_to_idx = open_events(seq)
    nb, dms = args.bins, args.delta_us / 1000
    bms = dms / nb

    if args.frame is None:
        cand = np.linspace(len(ts) * 0.15, len(ts) * 0.85, 40).astype(int)
        counts = []
        for i in cand:
            xs, _, _ = events_in_window(
                f, t_offset, ms_to_idx, int(ts[i]) - args.delta_us, int(ts[i])
            )
            counts.append(len(xs))
        frame = int(cand[int(np.argmax(counts))])
        print(
            f"auto-picked frame {frame}  ({max(counts):,} events in the {dms:.0f} ms window)"
        )
    else:
        frame = args.frame

    t_end = int(ts[frame])
    t_start = t_end - args.delta_us
    rgb = plt.imread(str(images[frame]))
    boxes = frame_boxes(seq, t_end)
    print(f"frame {frame}: t_end={t_end} us, {len(boxes)} GT box(es)")

    xs, ys, ps = events_in_window(f, t_offset, ms_to_idx, t_start, t_end)
    single = render_event_histogram(xs, ys, ps)
    n_single = len(xs)

    edges = np.linspace(t_start, t_end, nb + 1).astype(np.int64)
    bin_imgs, bin_counts = [], []
    for k in range(nb):
        bx, by, bp = events_in_window(
            f, t_offset, ms_to_idx, int(edges[k]), int(edges[k + 1])
        )
        bin_imgs.append(render_event_histogram(bx, by, bp))
        bin_counts.append(len(bx))

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{seq.name}_f{frame:04d}"

    # --- figure A: single 50 ms window ---
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.7))
    axs[0].imshow(rgb)
    axs[0].set_title(f"RGB  ·  frame {frame}")
    axs[1].imshow(single)
    axs[1].set_title(f"events  ·  one {dms:.0f} ms window  ·  {n_single:,} events")
    for a in axs:
        draw_boxes(a, boxes)
        strip(a)
    fig.suptitle(
        f"{seq.name}  —  single-window event histogram (verify_annotations.py style)"
    )
    fig.tight_layout()
    pA = args.out / f"{stem}_A_single_{dms:.0f}ms.png"
    fig.savefig(pA, dpi=150)
    plt.close(fig)

    # --- figure B: 5 x 10 ms bins ---
    fig, axs = plt.subplots(1, nb + 1, figsize=(3.15 * (nb + 1), 3.7))
    axs[0].imshow(rgb)
    axs[0].set_title(f"RGB  ·  frame {frame}")
    draw_boxes(axs[0], boxes)
    strip(axs[0])
    for k in range(nb):
        axs[k + 1].imshow(bin_imgs[k])
        lo = (edges[k] - t_start) / 1000
        hi = (edges[k + 1] - t_start) / 1000
        axs[k + 1].set_title(
            f"bin {k}  ·  {lo:.0f}–{hi:.0f} ms\n{bin_counts[k]:,} events"
        )
        draw_boxes(axs[k + 1], boxes)
        strip(axs[k + 1])
    fig.suptitle(
        f"{seq.name}  —  same {dms:.0f} ms split into {nb} × {bms:.0f} ms bins  "
        f"(oldest → newest, left → right)"
    )
    fig.tight_layout()
    pB = args.out / f"{stem}_B_{nb}x{bms:.0f}ms_bins.png"
    fig.savefig(pB, dpi=150)
    plt.close(fig)

    # --- figure C: the comparison ---
    fig = plt.figure(figsize=(3.4 * nb, 8.2), constrained_layout=True)
    top, bot = fig.subfigures(2, 1, height_ratios=[1.0, 1.0])

    ax_rgb, ax_single = top.subplots(1, 2, width_ratios=[1.0, 2.6])
    ax_rgb.imshow(rgb)
    ax_rgb.set_title(f"RGB  ·  frame {frame}", fontsize=10)
    draw_boxes(ax_rgb, boxes)
    strip(ax_rgb)
    ax_single.imshow(single)
    ax_single.set_title(
        f"ONE {dms:.0f} ms window  ·  {n_single:,} events  ·  "
        f"moving edges smear into thick bands",
        fontsize=10,
    )
    draw_boxes(ax_single, boxes)
    strip(ax_single)

    bax = bot.subplots(1, nb)
    for k in range(nb):
        bax[k].imshow(bin_imgs[k])
        lo = (edges[k] - t_start) / 1000
        hi = (edges[k + 1] - t_start) / 1000
        bax[k].set_title(
            f"bin {k}  ·  {lo:.0f}–{hi:.0f} ms\n{bin_counts[k]:,} events", fontsize=9
        )
        draw_boxes(bax[k], boxes)
        strip(bax[k])
    bot.suptitle(
        f"same {dms:.0f} ms  →  {nb} × {bms:.0f} ms bins  (oldest → newest)",
        fontsize=10,
    )

    fig.suptitle(
        f"{seq.name} frame {frame}  —  one blurred {dms:.0f} ms window  vs  "
        f"{nb} sharp {bms:.0f} ms time-slices",
        fontsize=13,
    )
    pC = args.out / f"{stem}_C_comparison.png"
    fig.savefig(pC, dpi=150)
    plt.close(fig)

    f.close()
    print("\nwrote:")
    for p in (pA, pB, pC):
        print("  ", p)
    print(
        f"\nevents: {dms:.0f} ms window = {n_single:,}   "
        f"| per {bms:.0f} ms bin = {bin_counts}"
    )


if __name__ == "__main__":
    main()
