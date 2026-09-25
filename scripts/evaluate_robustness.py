"""Run clean/degraded DSEC evaluation for the modality corruption suite.

Corruptions are injected in the Dataset before collation, so no degraded
images or event files are written to disk.  The same sample-specific seed rule
is used for every model evaluation, allowing RGB-only, event-only and fusion
models to consume identical degraded modalities.
"""

import argparse
import csv
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from corruptions import ModalityCorruptor
from dataset import DSECDetection, NUM_CLASSES, collate_fn
from fusion import FixedFusionDetector
from gating import INDICATOR_NAMES, GateConfig
from metrics import compute_robustness_drop, evaluate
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
        return GateConfig.from_json(args.gate_config)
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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--modality", choices=["rgb", "event", "fusion", "gated"], required=True
    )
    parser.add_argument(
        "--model",
        default="yolo11s",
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
    parser.add_argument("--alpha-log", default=None, help="per-frame CSV of alpha")
    args = parser.parse_args()
    if args.modality == "gated" and not (
        args.gate_config or args.fixed_alpha is not None
    ):
        parser.error("--modality gated needs --gate-config or --fixed-alpha")
    return args


def write_alpha_log(path, loader, condition, severity):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "condition", "severity", *INDICATOR_NAMES, "alpha"])
        frame = 0
        for batch in loader:
            for alpha, scores in zip(
                batch["alpha"].tolist(), batch["indicators"].tolist()
            ):
                writer.writerow([frame, condition, severity, *scores, alpha])
                frame += 1
    return frame


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained_model(args, device)
    gate = make_gate(args)

    clean_loader = build_loader(args, corruption=None, gate=gate)
    clean_metrics = evaluate(model, clean_loader, device, args.modality)

    if args.corruption == "clean":
        degraded_metrics = clean_metrics
        drop = 0.0
        logged_loader = clean_loader
    else:
        corruptor = make_corruptor(args)
        degraded_loader = build_loader(args, corruption=corruptor, gate=gate)
        degraded_metrics = evaluate(model, degraded_loader, device, args.modality)
        drop = compute_robustness_drop(clean_metrics, degraded_metrics, args.metric)
        logged_loader = degraded_loader

    if gate is not None and args.alpha_log:
        rows = write_alpha_log(
            args.alpha_log, logged_loader, args.corruption, args.severity
        )
        gate.to_json(Path(args.alpha_log).with_suffix(".config.json"))
        print(f"wrote {rows} alpha rows to {args.alpha_log}")

    key = args.metric
    print("\n--- Robustness results ---")
    print(f"modality: {args.modality}")
    print(f"condition: {args.corruption}")
    print(f"severity: {args.severity if args.corruption != 'clean' else '-'}")
    print(f"seed: {args.seed}")
    print(f"clean {key}: {clean_metrics[key]:.4f}")
    print(f"degraded {key}: {degraded_metrics[key]:.4f}")
    print(f"Δ_robust: {drop:.4f}")


if __name__ == "__main__":
    main()
