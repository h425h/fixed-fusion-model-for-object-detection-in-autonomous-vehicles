"""
Training pipeline for the RGB-only and event-only YOLO11s baselines.

Both baselines share this exact loop; '--modality' picks which half of the
collated batch ('rgb' or 'event') is fed to the model, and 'models.py' builds
the correspondingly-shaped network. See scripts/train_overfit_pytorch.py for
the throwaway single-batch sanity check this pipeline builds on.

Usage:
    python3 train.py --modality rgb --data-dir /path/to/dsec --workers 4
"""

import argparse
import csv
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR
from torch.utils.data import DataLoader
from tqdm import tqdm


from dataset import NUM_CLASSES, DSECDetection, collate_fn
from models import build_detector
from fusion import FixedFusionDetector
from metrics import evaluate


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dataloaders(args, device: torch.device):
    train_set = DSECDetection(data_dir=args.data_dir, split="train")
    val_set = DSECDetection(data_dir=args.data_dir, split="val")
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        persistent_workers=args.workers > 0,
    )
    return train_loader, val_loader


def to_yolo_batch(batch: dict, modality: str, device: torch.device) -> dict:
    targets = batch["target"].to(device, non_blocking=True)
    if modality == "fusion":
        return {
            "imgRgb": batch["rgb"].to(device, non_blocking=True),
            "imgEvent": batch["event"].to(device, non_blocking=True),
            "batch_idx": targets[:, 0],
            "cls": targets[:, 1:2],
            "bboxes": targets[:, 2:6],
        }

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
    warmup_scheduler,
    warmup_active,
    ctx,
    device,
    modality,
    grad_clip,
    epoch,
    epochs,
):
    model.train()
    running_loss = 0.0
    running_items = {"box_loss": 0.0, "cls_loss": 0.0, "dfl_loss": 0.0}
    pbar = tqdm(loader, desc=f"[train] epoch {epoch}/{epochs}", unit="batch")
    for batch in pbar:
        yolo_batch = to_yolo_batch(batch, modality, device)

        with ctx:
            loss, loss_items = model(yolo_batch)
        loss = loss.sum()

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if warmup_active:
            warmup_scheduler.step()

        running_loss += loss.item()
        for k, v in loss_items.items():
            running_items[k] += v.item()
        pbar.set_postfix(
            loss=f"{loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}"
        )

    n = len(loader)
    avg_items = {k: v / n for k, v in running_items.items()}
    return running_loss / n, avg_items


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    warmup_scheduler,
    cosine_scheduler,
    scaler,
    epoch,
    best_metric,
    epochs_since_improve,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "warmup_scheduler": warmup_scheduler.state_dict(),
            "cosine_scheduler": cosine_scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_metric": best_metric,
            "epochs_since_improve": epochs_since_improve,
        },
        path,
    )


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modality", choices=["rgb", "event", "fusion"], required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument(
        "--weights", default="yolo11s.pt", help="pretrained checkpoint to adapt"
    )
    p.add_argument("--out-dir", default="out")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--warmup-epochs", type=int, default=3)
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
    return p.parse_args()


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

    modality = args.modality
    train_loader, val_loader = build_dataloaders(args, device)

    if args.modality == "fusion":
        model = FixedFusionDetector(
            weights=args.weights,
            num_classes=NUM_CLASSES,
            device=device,
        ).to(device)
    else:
        model = build_detector(
            args.modality,
            args.weights,
            NUM_CLASSES,
            device,
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    warmup_steps = max(args.warmup_epochs, 1) * len(train_loader)
    warmup = LinearLR(optimizer, start_factor=1e-2, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(
        optimizer, T_max=max(args.epochs - args.warmup_epochs, 1)
    )

    out_dir = Path(args.out_dir) / args.modality
    ckpt_dir = out_dir / "checkpoints"
    metrics_path = out_dir / "metrics.csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    best_map = -1.0
    epochs_since_improve = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        warmup.load_state_dict(ckpt["warmup_scheduler"])
        cosine.load_state_dict(ckpt["cosine_scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_map = ckpt["best_metric"]
        epochs_since_improve = ckpt.get("epochs_since_improve", 0)
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    if not metrics_path.exists():
        with open(metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(
                [
                    "epoch",
                    "train_loss",
                    "box_loss",
                    "cls_loss",
                    "dfl_loss",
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
        warmup_active = epoch <= args.warmup_epochs
        train_loss, loss_items = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            warmup,
            warmup_active,
            ctx,
            device,
            modality,
            args.grad_clip,
            epoch,
            args.epochs,
        )
        if not warmup_active:
            cosine.step()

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
            val_metrics = evaluate(model, val_loader, device, modality)

        epoch_time = time.time() - t0
        box_l, cls_l, dfl_l = (
            loss_items["box_loss"],
            loss_items["cls_loss"],
            loss_items["dfl_loss"],
        )

        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [
                    epoch,
                    train_loss,
                    box_l,
                    cls_l,
                    dfl_l,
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
            f"mAP50 {val_metrics['map50']:.3f} mAP50-95 {val_metrics['map50-95']:.3f} | "
            f"car+ped mAP50 {val_metrics['map50_car_ped']:.3f} mAP50-95 {val_metrics['map50-95_car_ped']:.3f} | {epoch_time:.1f}s"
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
            warmup,
            cosine,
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
                warmup,
                cosine,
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
