"""
Training script parameterized by --model, so different YOLO families/sizes
(e.g. yolo11s vs yolo26s) can be used.

Usage:
    python train.py --model yolo11s --modality rgb --data-dir /path/to/dsec
"""

import argparse
import csv
import random
from functools import partial
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import NUM_CLASSES, DSECDetection, collate_fn
from gating import GateConfig
from fusion import FixedFusionDetector, LearnedFusionDetector
from metrics import evaluate
from models import build_detector


def configure_optimizer(
    model, modality, lr, weight_decay, event_first_layer_lr_mult=5.0
):
    """
    - rgb: plain AdamW over all parameters.
    - event: the first layer gets a higher LR since it has the most to
      learn from scratch.
    - fusion: rgb branch trains normally; event branch's first layer boosted
      the same way as standalone event.
    """
    if modality == "rgb":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if modality == "event":
        first_layer_ids = {id(p) for p in model.model[0].parameters()}
        first_layer_params = [p for p in model.parameters() if id(p) in first_layer_ids]
        rest_params = [p for p in model.parameters() if id(p) not in first_layer_ids]
        return torch.optim.AdamW(
            [
                {"params": rest_params, "lr": lr},
                {"params": first_layer_params, "lr": lr * event_first_layer_lr_mult},
            ],
            weight_decay=weight_decay,
        )

    # fusion
    event_first_layer_ids = {id(p) for p in model.eventBackboneNeck[0].parameters()}
    event_first_layer_params = [
        p for p in model.parameters() if id(p) in event_first_layer_ids
    ]
    rest_params = [p for p in model.parameters() if id(p) not in event_first_layer_ids]
    return torch.optim.AdamW(
        [
            {"params": rest_params, "lr": lr},
            {"params": event_first_layer_params, "lr": lr * event_first_layer_lr_mult},
        ],
        weight_decay=weight_decay,
    )


def build_lr_scheduler(
    optimizer, base_lr, warmup_start_lr, warmup_epochs, total_epochs, steps_per_epoch
):
    """linear warmup (warmup_start_lr -> base_lr) immediately followed by
    cosine decay to 0."""
    warmup_steps = max(warmup_epochs, 0) * steps_per_epoch
    decay_steps = max(total_epochs * steps_per_epoch - warmup_steps, 1)

    warmup = LinearLR(
        optimizer,
        start_factor=warmup_start_lr / base_lr,
        end_factor=1.0,
        total_iters=max(warmup_steps, 1),
    )
    decay = CosineAnnealingLR(optimizer, T_max=decay_steps)

    return SequentialLR(
        optimizer,
        schedulers=[warmup, decay],
        milestones=[warmup_steps],
    )


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dataloaders(args, device: torch.device):
    train_set = DSECDetection(data_dir=args.data_dir, split="train")
    val_set = DSECDetection(data_dir=args.data_dir, split="val")
    pin_memory = device.type == "cuda"
    gate = GateConfig.from_json(args.gate_config) if args.gate_config else None
    collate = partial(collate_fn, gate=gate) if gate else collate_fn

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate,
        pin_memory=pin_memory,
        persistent_workers=args.workers > 0,
    )
    return train_loader, val_loader


def to_yolo_batch(batch: dict, modality: str, device: torch.device) -> dict:
    targets = batch["target"].to(device, non_blocking=True)
    if modality in ("fusion", "gated", "learned"):
        yolo_batch = {
            "imgRgb": batch["rgb"].to(device, non_blocking=True),
            "imgEvent": batch["event"].to(device, non_blocking=True),
            "batch_idx": targets[:, 0],
            "cls": targets[:, 1:2],
            "bboxes": targets[:, 2:6],
        }
        if "alpha" in batch:
            yolo_batch["alpha"] = batch["alpha"].to(device, non_blocking=True)
        if modality == "learned":
            if "indicators" not in batch:
                raise KeyError(
                    "Learned gate requires indicators. Supply --gate-config."
                )
            yolo_batch["indicators"] = batch["indicators"].to(
                device, non_blocking=True
            )
        return yolo_batch

    return {
        "img": batch[modality].to(device, non_blocking=True),
        "batch_idx": targets[:, 0],
        "cls": targets[:, 1:2],
        "bboxes": targets[:, 2:6],
    }


def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
    scheduler,
    ctx,
    device,
    modality,
    grad_clip,
    epoch,
    epochs,
):
    model.train()
    running_loss = 0.0
    pbar = tqdm(loader, desc=f"[train] epoch {epoch}/{epochs}", unit="batch")
    for batch in pbar:
        yolo_batch = to_yolo_batch(batch, modality, device)

        with ctx:
            loss, _ = model(yolo_batch)
        loss = loss.sum()

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        scheduler.step()

        running_loss += loss.item()
        pbar.set_postfix(
            loss=f"{loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}"
        )

    return running_loss / len(loader)


def save_checkpoint(
    path, model, optimizer, scheduler, scaler, epoch, best_metric, epochs_since_improve
):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_metric": best_metric,
            "epochs_since_improve": epochs_since_improve,
        },
        path,
    )


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--model",
        required=True,
        help="model family+size, e.g. yolo11s, yolo26s - used as both the .yaml config name and, "
        "unless --weights is given, the default .pt weights name",
    )
    p.add_argument(
        "--modality", choices=["rgb", "event", "fusion", "gated", "learned"], required=True
    )
    p.add_argument("--gate-config", default=None, help="calibrated gate thresholds")
    p.add_argument("--data-dir", required=True)
    p.add_argument(
        "--weights",
        default=None,
        help="pretrained checkpoint to adapt; defaults to '<model>.pt'",
    )
    p.add_argument("--out-dir", default="out")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=3.4e-5)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument(
        "--warmup-epochs",
        type=int,
        default=1,
        help="epochs of linear warmup up to --lr",
    )
    p.add_argument(
        "--warmup-start-lr",
        type=float,
        default=1e-6,
        help="absolute LR to start warmup from",
    )
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--val-every", type=int, default=1)
    p.add_argument(
        "--patience",
        type=int,
        default=15,
        help="early-stop after this many val checks with no mAP50-95 improvement; <=0 disables",
    )
    p.add_argument("--seed", type=int, default=3888)
    p.add_argument("--resume", default=None, help="checkpoint path to resume from")
    args = p.parse_args()
    if args.weights is None:
        args.weights = f"{args.model}.pt"
    return args


def main():
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    ctx = (
        torch.amp.autocast(device_type=device.type, dtype=dtype)
        if device.type == "cuda"
        else nullcontext()
    )
    scaler = torch.amp.GradScaler(
        device=device.type, enabled=(device.type == "cuda" and dtype == torch.float16)
    )

    train_loader, val_loader = build_dataloaders(args, device)
    if args.modality == "learned":
        if not args.gate_config:
            raise ValueError(
                "--gate-config is required for learned modality."
            )
        model = LearnedFusionDetector(
            args.weights, NUM_CLASSES, device, model_name=args.model
        ).to(device)
    elif args.modality in ("fusion", "gated"):
        model = FixedFusionDetector(
            args.weights, NUM_CLASSES, device, model_name=args.model
        ).to(device)
    else:
        model = build_detector(
            args.modality, args.weights, NUM_CLASSES, device, model_name=args.model
        )
    optimizer = configure_optimizer(model, args.modality, args.lr, args.weight_decay)

    warmup_start_lr = (
        args.warmup_start_lr if args.warmup_start_lr is not None else args.lr * 1e-2
    )
    scheduler = build_lr_scheduler(
        optimizer,
        base_lr=args.lr,
        warmup_start_lr=warmup_start_lr,
        warmup_epochs=args.warmup_epochs,
        total_epochs=args.epochs,
        steps_per_epoch=len(train_loader),
    )

    out_dir = Path(args.out_dir) / f"{args.model}_{args.modality}"
    ckpt_dir = out_dir / "checkpoints"
    metrics_path = out_dir / "metrics.csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    best_map = -1.0
    epochs_since_improve = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            scaler.load_state_dict(ckpt["scaler"])
            start_epoch = ckpt["epoch"] + 1
            best_map = ckpt["best_metric"]
            epochs_since_improve = ckpt.get("epochs_since_improve", 0)
            print(f"resumed from {args.resume} at epoch {start_epoch}")
        except (ValueError, KeyError) as e:
            print(
                f"warning: could not restore optimizer/scheduler state from {args.resume} "
                f"({e}) - trainable-parameter set or LR schedule shape doesn't match, or "
                f"--model/--modality/--lr/--epochs changed. "
                f"Loaded model weights only; starting a fresh optimizer/schedule at epoch 1."
            )

    if not metrics_path.exists():
        with open(metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(
                [
                    "epoch",
                    "train_loss",
                    "precision",
                    "recall",
                    "map50",
                    "map50-95",
                    "precision_car_ped",
                    "recall_car_ped",
                    "map50_car_ped",
                    "map50-95_car_ped",
                    "lr",
                    "epoch_time_in_s",
                ]
            )

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            scheduler,
            ctx,
            device,
            args.modality,
            args.grad_clip,
            epoch,
            args.epochs,
        )

        val_metrics = {
            "precision": float("nan"),
            "recall": float("nan"),
            "map50": float("nan"),
            "map50-95": float("nan"),
            "precision_car_ped": float("nan"),
            "recall_car_ped": float("nan"),
            "map50_car_ped": float("nan"),
            "map50-95_car_ped": float("nan"),
        }
        run_val = epoch % args.val_every == 0 or epoch == args.epochs
        if run_val:
            val_metrics = evaluate(model, val_loader, device, args.modality)

        epoch_time = time.time() - t0

        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [
                    epoch,
                    train_loss,
                    val_metrics["precision"],
                    val_metrics["recall"],
                    val_metrics["map50"],
                    val_metrics["map50-95"],
                    val_metrics["precision_car_ped"],
                    val_metrics["recall_car_ped"],
                    val_metrics["map50_car_ped"],
                    val_metrics["map50-95_car_ped"],
                    lr,
                    epoch_time,
                ]
            )

        print(
            f"epoch {epoch}/{args.epochs} | loss {train_loss:.4f} | "
            f"P {val_metrics['precision']:.3f} R {val_metrics['recall']:.3f} "
            f"mAP50 {val_metrics['map50']:.3f} mAP50-95 {val_metrics['map50-95']:.3f} | {epoch_time:.1f}s"
        )

        improved = run_val and val_metrics["map50-95"] > best_map
        if improved:
            best_map = val_metrics["map50-95"]
            epochs_since_improve = 0
        elif run_val:
            epochs_since_improve += 1

        save_checkpoint(
            ckpt_dir / "last.pt",
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_map,
            epochs_since_improve,
        )
        if improved:
            save_checkpoint(
                ckpt_dir / "best.pt",
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                best_map,
                epochs_since_improve,
            )

        if args.patience > 0 and epochs_since_improve >= args.patience:
            print(
                f"early stopping: no mAP50-95 improvement in {args.patience} val checks"
            )
            break


if __name__ == "__main__":
    main()
