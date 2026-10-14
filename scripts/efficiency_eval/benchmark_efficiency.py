"""Benchmark parameter count, latency, and FPS for one detector variant.

Run this script once per method. Rows are collected in one summary CSV, while
per-batch timings are saved beside it for later checking.
"""

import argparse
import csv
import platform
import sys
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from ultralytics import __version__ as ultralytics_version
from ultralytics.utils.nms import non_max_suppression

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from dataset import NUM_CLASSES, DSECDetection, build_event_histogram
from fusion import FixedFusionDetector
from gating import GateConfig, gate_sample
from models import build_detector

SUMMARY_FIELDS = (
    "label",
    "modality",
    "model",
    "parameters_m",
    "parameters",
    "trainable_parameters",
    "model_latency_mean_ms",
    "model_latency_median_ms",
    "model_latency_p95_ms",
    "model_fps",
    "end_to_end_latency_mean_ms",
    "end_to_end_latency_median_ms",
    "end_to_end_latency_p95_ms",
    "end_to_end_fps",
    "frames",
    "batch_size",
    "precision",
    "resolution",
    "device",
    "checkpoint",
    "split",
    "warmup_iterations",
    "nms_confidence",
    "nms_iou",
    "torch_version",
    "cuda_version",
    "ultralytics_version",
    "python_version",
    "timestamp_utc",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modality", choices=["rgb", "event", "fusion", "gated"], required=True
    )
    parser.add_argument("--model", default="yolo11s")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="best.pt produced by src/train.py; omit only for a preliminary run",
    )
    parser.add_argument(
        "--init-weights",
        default=None,
        help="base weights used to construct the model (default: <model>.pt)",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help=(
            "DSEC root containing train/val/test; omit for synthetic "
            "model-only timing"
        ),
    )
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument(
        "--gate-config",
        default=None,
        help="optional gate JSON override; built-in defaults are used if omitted",
    )
    parser.add_argument("--label", default=None, help="row name in the output table")
    parser.add_argument("--output", default="out/efficiency/efficiency.csv")
    parser.add_argument("--max-frames", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--conf-thres", type=float, default=0.001)
    parser.add_argument("--iou-thres", type=float, default=0.6)
    args = parser.parse_args()

    if args.max_frames <= 0 or args.batch_size <= 0 or args.warmup < 0:
        parser.error(
            "--max-frames and --batch-size must be positive; "
            "--warmup cannot be negative"
        )
    if args.checkpoint and not Path(args.checkpoint).is_file():
        parser.error(
            f"--checkpoint does not exist: {args.checkpoint}. "
            "For a preliminary local run, omit --checkpoint to use "
            "--init-weights instead."
        )
    if args.precision != "fp32" and not str(args.device).startswith("cuda"):
        parser.error("fp16/bf16 benchmarking requires a CUDA device")
    if not 0 <= args.conf_thres <= 1 or not 0 <= args.iou_thres <= 1:
        parser.error("--conf-thres and --iou-thres must be between 0 and 1")
    return args


def load_model(args, device):
    """Build the same architecture as training, then optionally load best.pt."""
    init_weights = args.init_weights or f"{args.model}.pt"
    if args.modality in ("fusion", "gated"):
        model = FixedFusionDetector(
            init_weights, NUM_CLASSES, device, model_name=args.model
        ).to(device)
    else:
        model = build_detector(
            args.modality,
            init_weights,
            NUM_CLASSES,
            device,
            model_name=args.model,
        )

    if args.checkpoint:
        checkpoint = torch.load(
            args.checkpoint, map_location=device, weights_only=False
        )
        state_dict = (
            checkpoint["model"]
            if isinstance(checkpoint, dict) and "model" in checkpoint
            else checkpoint
        )
        model.load_state_dict(state_dict)

    return model.eval()


class BenchmarkDSECDetection(DSECDetection):
    """Load only the sensor inputs needed by the selected inference method."""

    def __init__(self, data_dir, split, modality):
        super().__init__(data_dir, split=split)
        self.modality = modality

    def __getitem__(self, idx):
        sequence, frame_idx = self._locate_sample(idx)
        frame0, frame1 = frame_idx, frame_idx + 1
        sample = {}

        if self.modality in ("rgb", "fusion", "gated"):
            sample["image"] = cv2.imread(str(sequence.images[frame1]))
            if sample["image"] is None:
                raise OSError(f"Could not read image: {sequence.images[frame1]}")
        if self.modality in ("event", "fusion", "gated"):
            t0, t1 = sequence.timestamps[[frame0, frame1]]
            sample["events"] = sequence.get_events_in_timewindow(t0, t1)
        return sample


def inference_collate(samples, modality, gate=None):
    """Prepare model inputs without spending benchmark time on ground-truth boxes."""
    rgbs, events, alphas = [], [], []
    for sample in samples:
        if modality in ("rgb", "fusion", "gated"):
            image = cv2.cvtColor(sample["image"], cv2.COLOR_BGR2RGB)
            rgbs.append(torch.from_numpy(image).permute(2, 0, 1).float() / 255.0)
        if modality in ("event", "fusion", "gated"):
            events.append(build_event_histogram(sample["events"]))
        if gate is not None:
            alpha, _ = gate_sample(sample["image"], sample["events"], gate)
            alphas.append(alpha)

    batch = {}
    if rgbs:
        batch["rgb"] = torch.stack(rgbs)
    if events:
        batch["event"] = torch.stack(events)
    if gate is not None:
        batch["alpha"] = torch.tensor(alphas, dtype=torch.float32)
    return batch


def balanced_indices(dataset, max_frames):
    """Take evenly spaced frames from every downloaded sequence."""
    wanted = min(max_frames, len(dataset))
    sequence_count = len(dataset.seq_lens)
    if wanted == 0 or sequence_count == 0:
        return []
    base, remainder = divmod(wanted, sequence_count)
    indices, offset = [], 0

    for sequence_index, sequence_length in enumerate(dataset.seq_lens):
        count = min(sequence_length, base + (sequence_index < remainder))
        if count:
            local = np.linspace(0, sequence_length - 1, count, dtype=int)
            indices.extend((offset + local).tolist())
        offset += sequence_length

    # Reallocate any unused quota when a very short sequence could not fill it.
    if len(indices) < wanted:
        selected = set(indices)
        for index in np.linspace(0, len(dataset) - 1, wanted, dtype=int):
            if int(index) not in selected:
                indices.append(int(index))
                selected.add(int(index))
            if len(indices) == wanted:
                break
    return sorted(indices)


def make_real_loader(args, gate):
    dataset = BenchmarkDSECDetection(args.data_dir, args.split, args.modality)
    indices = balanced_indices(dataset, args.max_frames)
    if not indices:
        raise ValueError(f"No frames found in {args.data_dir}/{args.split}")
    subset = Subset(dataset, indices)
    return DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=str(args.device).startswith("cuda"),
        collate_fn=partial(inference_collate, modality=args.modality, gate=gate),
    )


def make_synthetic_batch(batch_size):
    return {
        "rgb": torch.rand(batch_size, 3, 480, 640),
        "event": torch.rand(batch_size, 2, 480, 640),
        "alpha": torch.full((batch_size,), 0.5),
    }


def synthetic_batches(args, device):
    """Yield exactly max_frames synthetic inputs, including a partial last batch."""
    remaining = args.max_frames
    while remaining:
        size = min(args.batch_size, remaining)
        yield move_to_device(make_synthetic_batch(size), device)
        remaining -= size


def move_to_device(batch, device):
    return {
        key: value.to(device, non_blocking=True)
        for key, value in batch.items()
        if key in ("rgb", "event", "alpha")
    }


def batch_size(batch):
    return next(iter(batch.values())).shape[0]


def precision_context(args):
    if args.precision == "fp32":
        return nullcontext()
    dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def synchronise(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def predict(model, batch, args):
    if args.modality == "fusion":
        predictions = model((batch["rgb"], batch["event"]))
    elif args.modality == "gated":
        predictions = model((batch["rgb"], batch["event"], batch["alpha"]))
    else:
        predictions = model(batch[args.modality])

    # NMS is included because inference is not complete until final boxes exist.
    return non_max_suppression(
        predictions,
        conf_thres=args.conf_thres,
        iou_thres=args.iou_thres,
        nc=NUM_CLASSES,
    )


def warm_up(model, batch, args, device):
    with torch.inference_mode():
        for _ in range(args.warmup):
            with precision_context(args):
                predict(model, batch, args)
    synchronise(device)


def time_model_only(model, batches, args, device):
    """Time GPU transfer-excluded forward pass and NMS."""
    timings, frame_counts = [], []
    with torch.inference_mode():
        for cpu_batch in batches:
            batch = move_to_device(cpu_batch, device)
            synchronise(device)
            start = time.perf_counter()
            with precision_context(args):
                predict(model, batch, args)
            synchronise(device)
            timings.append(time.perf_counter() - start)
            frame_counts.append(batch_size(batch))
    return timings, frame_counts


def time_end_to_end(model, loader, args, device):
    """Time loading, preprocessing, transfer, forward pass, and NMS."""
    timings, frame_counts = [], []
    iterator = iter(loader)
    with torch.inference_mode():
        for _ in range(len(loader)):
            synchronise(device)
            start = time.perf_counter()
            cpu_batch = next(iterator)
            batch = move_to_device(cpu_batch, device)
            with precision_context(args):
                predict(model, batch, args)
            synchronise(device)
            timings.append(time.perf_counter() - start)
            frame_counts.append(batch_size(batch))
    return timings, frame_counts


def summarise(timings, frame_counts):
    per_frame_ms = np.array(
        [seconds * 1000.0 / frames for seconds, frames in zip(timings, frame_counts)]
    )
    total_frames = sum(frame_counts)
    total_seconds = sum(timings)
    return {
        "mean": total_seconds * 1000.0 / total_frames,
        "median": float(np.median(per_frame_ms)),
        "p95": float(np.percentile(per_frame_ms, 95)),
        "fps": total_frames / total_seconds,
        "frames": total_frames,
        "per_frame_ms": per_frame_ms,
    }


def device_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return platform.processor() or "CPU"


def optional_number(value):
    return "" if value is None else f"{value:.4f}"


def write_summary(path, row):
    """Replace a row with the same label, allowing a failed run to be repeated."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if tuple(reader.fieldnames or ()) != SUMMARY_FIELDS:
                raise ValueError(
                    f"{path} has an incompatible header; choose a new --output file"
                )
            existing = [item for item in reader if item["label"] != row["label"]]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(existing + [row])


def write_markdown_table(summary_path):
    """Create a compact report-ready table from the detailed summary CSV."""
    summary_path = Path(summary_path)
    with summary_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    markdown_path = summary_path.with_suffix(".md")
    lines = [
        (
            "| Method | Parameters (M) ↓ | Model latency (ms/frame) ↓ "
            "| Model FPS ↑ | End-to-end latency (ms/frame) ↓ | End-to-end FPS ↑ |"
        ),
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        label = row["label"].replace("|", "\\|")
        lines.append(
            f"| {label} | {row['parameters_m']} | "
            f"{row['model_latency_mean_ms']} | {row['model_fps']} | "
            f"{row['end_to_end_latency_mean_ms'] or '-'} | "
            f"{row['end_to_end_fps'] or '-'} |"
        )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return markdown_path


def write_raw_timings(summary_path, modality, model_stats, end_to_end_stats):
    """Write one stable raw-timing file per modality."""
    summary_path = Path(summary_path)
    prefix = summary_path.stem.removesuffix("_efficiency").rstrip("_")
    if prefix == "efficiency":
        prefix = ""
    filename = (
        f"{prefix}_{modality}_efficiency.csv"
        if prefix
        else f"{modality}_efficiency.csv"
    )
    path = summary_path.with_name(filename)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["scope", "batch", "latency_ms_per_frame"])
        for scope, stats in (("model", model_stats), ("end_to_end", end_to_end_stats)):
            if stats is not None:
                for index, latency in enumerate(stats["per_frame_ms"], start=1):
                    writer.writerow([scope, index, f"{latency:.6f}"])
    return path


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if not args.checkpoint:
        print(
            "Warning: no --checkpoint supplied; results use base weights and are "
            "preliminary only."
        )

    label = args.label or args.modality
    gate = None
    if args.modality == "gated":
        if args.gate_config:
            gate = GateConfig.from_json(args.gate_config)
            print(f"Using gate overrides from {args.gate_config}.")
        else:
            gate = GateConfig()
            print("Using the built-in deterministic gate defaults.")
    print(f"Loading {args.model} {args.modality} model on {device}...")
    model = load_model(args, device)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )

    if args.data_dir:
        loader = make_real_loader(args, gate)
        frame_count = len(loader.dataset)
        print(f"Using {frame_count} frames from {args.data_dir}/{args.split}.")
        first_batch = move_to_device(next(iter(loader)), device)
        print(f"Running {args.warmup} warm-up iterations...")
        warm_up(model, first_batch, args, device)
        print("Measuring model-only latency...")
        model_stats = summarise(*time_model_only(model, loader, args, device))
        print("Measuring end-to-end latency...")
        end_to_end_stats = summarise(*time_end_to_end(model, loader, args, device))
    else:
        synthetic = move_to_device(make_synthetic_batch(args.batch_size), device)
        print(f"Running {args.warmup} warm-up iterations...")
        warm_up(model, synthetic, args, device)
        print("Measuring synthetic model-only latency...")
        batches = synthetic_batches(args, device)
        model_stats = summarise(*time_model_only(model, batches, args, device))
        end_to_end_stats = None

    end_to_end = end_to_end_stats or {}
    row = {
        "label": label,
        "modality": args.modality,
        "model": args.model,
        "parameters_m": f"{total_parameters / 1_000_000:.4f}",
        "parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "model_latency_mean_ms": f"{model_stats['mean']:.4f}",
        "model_latency_median_ms": f"{model_stats['median']:.4f}",
        "model_latency_p95_ms": f"{model_stats['p95']:.4f}",
        "model_fps": f"{model_stats['fps']:.4f}",
        "end_to_end_latency_mean_ms": optional_number(end_to_end.get("mean")),
        "end_to_end_latency_median_ms": optional_number(end_to_end.get("median")),
        "end_to_end_latency_p95_ms": optional_number(end_to_end.get("p95")),
        "end_to_end_fps": optional_number(end_to_end.get("fps")),
        "frames": model_stats["frames"],
        "batch_size": args.batch_size,
        "precision": args.precision,
        "resolution": "640x480",
        "device": device_name(device),
        "checkpoint": (
            str(Path(args.checkpoint).resolve())
            if args.checkpoint
            else "base weights"
        ),
        "split": args.split if args.data_dir else "synthetic",
        "warmup_iterations": args.warmup,
        "nms_confidence": args.conf_thres,
        "nms_iou": args.iou_thres,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "",
        "ultralytics_version": ultralytics_version,
        "python_version": platform.python_version(),
        # datetime.UTC is unavailable on the project's minimum Python 3.10.
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
    }

    write_summary(args.output, row)
    markdown_path = write_markdown_table(args.output)
    raw_path = write_raw_timings(
        args.output, args.modality, model_stats, end_to_end_stats
    )

    print(f"\n{label}")
    print(f"Parameters: {row['parameters_m']} M")
    print(
        f"Model: {row['model_latency_mean_ms']} ms/frame, "
        f"{row['model_fps']} FPS (p95 {row['model_latency_p95_ms']} ms)"
    )
    if end_to_end_stats:
        print(
            f"End-to-end: {row['end_to_end_latency_mean_ms']} ms/frame, "
            f"{row['end_to_end_fps']} FPS "
            f"(p95 {row['end_to_end_latency_p95_ms']} ms)"
        )
    print(f"Summary: {Path(args.output).resolve()}")
    print(f"Markdown table: {markdown_path.resolve()}")
    print(f"Raw timings: {raw_path.resolve()}")


if __name__ == "__main__":
    main()
