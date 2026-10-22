"""Run clean/degraded DSEC evaluation for the modality corruption suite.

Corruptions are injected in the Dataset before collation, so no degraded
images or event files are written to disk.  The same sample-specific seed rule
is used for every model evaluation, allowing RGB-only, event-only and fusion
models to consume identical degraded modalities.

Every run writes its metrics, predictions, ground truth, gate weights and
provenance under out/eval/, so any table can be rebuilt later without a GPU.
"""

import argparse
import csv
import gzip
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch
import ultralytics
from torch.utils.data import DataLoader

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from corruptions import ModalityCorruptor
from dataset import DSECDetection, NUM_CLASSES, collate_fn
from fusion import FixedFusionDetector
from gating import INDICATOR_NAMES, GateConfig
from metrics import compute_robustness_drop, evaluate, xywhn_to_xyxy
from models import build_detector


CORRUPTION_MODALITY = {
    "gamma_darkening": "rgb",
    "overexposure": "rgb",
    "event_dropout": "event",
    "background_noise": "event",
    "rgb_gamma": "rgb",
    "rgb_exposure": "rgb",
    "event_noise": "event",
}

OUT_ROOT = Path(__file__).resolve().parents[1] / "out" / "eval"

FRAME_HEADER = ("frame", "sequence", "timestamp")
PREDICTION_HEADER = (*FRAME_HEADER, "x1", "y1", "x2", "y2", "conf", "cls")
TARGET_HEADER = (*FRAME_HEADER, "x1", "y1", "x2", "y2", "cls")
GATE_HEADER = (*FRAME_HEADER, "severity", *INDICATOR_NAMES, "alpha")


def load_trained_model(args, device):
    if not args.init_weights:
        raise ValueError(
            "--init-weights is required to construct the model before loading --checkpoint"
        )
    init_weights = args.init_weights
    if args.modality in ("fusion", "gated"):
        model = FixedFusionDetector(
            init_weights, NUM_CLASSES, device, model_name=args.model
        ).to(device)
    else:
        model = build_detector(
            args.modality, init_weights, NUM_CLASSES, device, model_name=args.model
        )

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state_dict = (
        checkpoint["model"]
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


def make_gate(args):
    """A pinned clamp turns the gate into a constant blend weight."""
    if args.fixed_alpha is not None:
        return GateConfig(
            alpha_clamp=(args.fixed_alpha, args.fixed_alpha),
            calibrated=True,
            calibration_note=f"fixed alpha {args.fixed_alpha}",
        )
    if args.gate_config:
        cfg = GateConfig.from_json(args.gate_config)
        if args.gate_indicators is not None:
            cfg.indicators = args.gate_indicators
        return cfg
    return None


def build_loader(args, corruption=None, gate=None):
    dataset = DSECDetection(
        data_dir=args.data_dir,
        split=args.split,
        corruptor=corruption,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=partial(collate_fn, gate=gate) if gate else collate_fn,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.workers > 0,
    )


def make_corruptor(args):
    if args.corruption == "clean":
        return None
    return ModalityCorruptor(
        modality=CORRUPTION_MODALITY[args.corruption],
        corruption=args.corruption,
        severity=args.severity,
        seed=args.seed,
    )


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_dir(args, sha, corruption):
    name = f"{args.model}_{args.modality}_{args.split}_{corruption}"
    if corruption != "clean":
        name += f"_s{args.severity}"
    if args.modality == "gated":
        if args.gate_config:
            name += f"_gate_{file_sha256(args.gate_config)[:7]}"
        elif args.fixed_alpha is not None:
            alphaTag = f"{args.fixed_alpha:.2f}".replace(".", "p")
            name += f"_alpha_{alphaTag}"
        if args.gate_indicators is not None:
            name += f"_ind_{args.gate_indicators}"
    # Separate checkpoints and fusion configurations to prevent cache collisions.
    return OUT_ROOT / f"{name}_{sha[:7]}"


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def save_run(out_dir, args, gate, sha, clean, degraded, drop):
    """Write the run's provenance and its metrics."""
    write_json(
        out_dir / "config.json",
        {
            **vars(args),
            "checkpoint_sha256": sha,
            "checkpoint_bytes": Path(args.checkpoint).stat().st_size,
            "clean_run": str(run_dir(args, sha, "clean")),
            "torch_version": torch.__version__,
            "ultralytics_version": ultralytics.__version__,
            "python_version": sys.version.split()[0],
            "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "gate": asdict(gate) if gate is not None else None,
        },
    )
    write_json(
        out_dir / "metrics.json",
        {
            "clean": {k: float(v) for k, v in clean.items()},
            "degraded": {k: float(v) for k, v in degraded.items()},
            "drop": float(drop),
            "metric": args.metric,
        },
    )


def evaluate_and_write(model, loader, device, modality, out_dir, severity):
    """Evaluate one pass, saving every prediction, target and gate weight as it goes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    source = "rgb" if modality in ("fusion", "gated") else modality
    gate_rows = []

    with (
        gzip.open(out_dir / "predictions.csv.gz", "wt", newline="") as pred_file,
        gzip.open(out_dir / "targets.csv.gz", "wt", newline="") as target_file,
    ):
        predictions = csv.writer(pred_file)
        predictions.writerow(PREDICTION_HEADER)
        targets = csv.writer(target_file)
        targets.writerow(TARGET_HEADER)

        def on_batch(batch, dets, first_frame):
            img_h, img_w = batch[source].shape[-2:]
            batched = batch["target"]
            for i, det in enumerate(dets):
                frame = (first_frame + i, batch["sequence"][i], batch["timestamp"][i])

                # Average precision integrates over the low-confidence tail, so
                # detections are saved unfiltered.
                for x1, y1, x2, y2, conf, cls in det.tolist():
                    predictions.writerow(
                        (*frame, *box(x1, y1, x2, y2), f"{conf:.5f}", int(cls))
                    )

                target = batched[batched[:, 0] == i]
                boxes = xywhn_to_xyxy(target[:, 2:6], img_w, img_h).tolist()
                for (x1, y1, x2, y2), cls in zip(boxes, target[:, 1].tolist()):
                    targets.writerow((*frame, *box(x1, y1, x2, y2), int(cls)))

                if "alpha" in batch:
                    gate_rows.append(
                        (
                            *frame,
                            severity,
                            *(f"{s:.4f}" for s in batch["indicators"][i].tolist()),
                            f"{batch['alpha'][i].item():.4f}",
                        )
                    )

        metrics = evaluate(model, loader, device, modality, on_batch=on_batch)

    if gate_rows:
        with open(out_dir / "gate_log.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(GATE_HEADER)
            writer.writerows(gate_rows)
    return metrics


def box(x1, y1, x2, y2):
    # Nine significant digits round-trip a float32 exactly. Coarser coordinates shift
    # IoU enough to move mAP50-95 when boxes sit near the strict thresholds.
    return f"{x1:.9g}", f"{y1:.9g}", f"{x2:.9g}", f"{y2:.9g}"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--modality", choices=["rgb", "event", "fusion", "gated"], required=True
    )
    parser.add_argument(
        "--model",
        default="yolo26s",
        help="model family+size the checkpoint was trained with, e.g. yolo26s",
    )
    parser.add_argument(
        "--checkpoint", required=True, help="trained checkpoint from src/train.py"
    )
    parser.add_argument(
        "--init-weights",
        required=True,
        help="base YOLO weights used to construct the model before loading --checkpoint",
    )
    parser.add_argument(
        "--corruption",
        choices=["clean", *CORRUPTION_MODALITY.keys()],
        default="event_dropout",
    )
    parser.add_argument("--severity", type=int, choices=[1, 2], default=1)
    parser.add_argument("--seed", type=int, default=3888)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--metric",
        choices=["map50", "map50-95"],
        default="map50",
        help="metric used for Δ_robust",
    )
    parser.add_argument(
        "--gate-config", default=None, help="calibrated gate thresholds"
    )
    parser.add_argument(
        "--fixed-alpha",
        type=float,
        default=None,
        help="ignore the indicators and blend with this constant weight",
    )
    parser.add_argument(
        "--gate-indicators",
        choices=["both", "rgb", "event"],
        default=None,
        help="ablation: which indicator side feeds alpha (overrides config)",
    )
    args = parser.parse_args()
    if args.modality == "gated" and not (
        args.gate_config or args.fixed_alpha is not None
    ):
        parser.error("--modality gated needs --gate-config or --fixed-alpha")
    return args


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained_model(args, device)
    gate = make_gate(args)
    sha = file_sha256(args.checkpoint)

    # The clean pass is identical for every corruption of one checkpoint, so it is
    # evaluated once and read back afterwards.
    clean_dir = run_dir(args, sha, "clean")
    cached = clean_dir / "metrics.json"
    if cached.exists():
        clean_metrics = json.loads(cached.read_text(encoding="utf-8"))["clean"]
    else:
        clean_metrics = evaluate_and_write(
            model,
            build_loader(args, corruption=None, gate=gate),
            device,
            args.modality,
            clean_dir,
            "",
        )
        save_run(clean_dir, args, gate, sha, clean_metrics, clean_metrics, 0.0)

    if args.corruption == "clean":
        out_dir, degraded_metrics, drop = clean_dir, clean_metrics, 0.0
    else:
        out_dir = run_dir(args, sha, args.corruption)
        degraded_metrics = evaluate_and_write(
            model,
            build_loader(args, corruption=make_corruptor(args), gate=gate),
            device,
            args.modality,
            out_dir,
            args.severity,
        )
        drop = compute_robustness_drop(clean_metrics, degraded_metrics, args.metric)
        save_run(out_dir, args, gate, sha, clean_metrics, degraded_metrics, drop)

    key = args.metric
    print("\n--- Robustness results ---")
    print(f"modality: {args.modality}")
    print(f"condition: {args.corruption}")
    print(f"severity: {args.severity if args.corruption != 'clean' else '-'}")
    print(f"seed: {args.seed}")
    print(f"clean {key}: {clean_metrics[key]:.4f}")
    print(f"degraded {key}: {degraded_metrics[key]:.4f}")
    print(f"Δ_robust: {drop:.4f}")
    print(f"saved to: {out_dir}")


if __name__ == "__main__":
    main()
