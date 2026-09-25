"""
Extracts P3/P4/P5 backbone+neck feature maps and renders EVERY channel individually 
as a tiled grid.

Usage:
    python visualize_feature_maps.py \
        --data_dir /path/to/dsec --modality fusion \
        --checkpoint runs/fusion/checkpoints/best.pt --init-weights yolo11s.pt \
        --corruption gamma_darkening --severity 2 --seed 0
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dataset import DSECDetection, collate_fn
from fusion import FixedFusionDetector
from corruptions.modality import ModalityCorruptor

from evaluate_robustness import load_trained_model, CORRUPTION_MODALITY

P_LEVELS = ("P3", "P4", "P5")


def extract_branch_maps(layers, x):
    p3, p4, p5 = FixedFusionDetector._forwardBackboneNeck(layers, x)
    return {"P3": p3, "P4": p4, "P5": p5}


def extract_feature_maps(model, modality, batch, device):
    """returns {branch_name: {P3, P4, P5}} - one branch for rgb/event, three
    (rgb, event, fused) for fusion."""
    if modality == "fusion":
        rgb = batch["rgb"].to(device)
        event = batch["event"].to(device)
        rgb_maps = extract_branch_maps(model.rgbBackboneNeck, rgb)
        event_maps = extract_branch_maps(model.eventBackboneNeck, event)
        fused_maps = {
            level: 0.5 * rgb_maps[level] + 0.5 * event_maps[level] for level in P_LEVELS
        }
        return {"rgb": rgb_maps, "event": event_maps, "fused": fused_maps}

    x = batch[modality].to(device)
    layers = nn.ModuleList(model.model[:23])
    return {modality: extract_branch_maps(layers, x)}


def _mean_activation(feature_map):
    return feature_map.detach().float().mean(dim=1).squeeze(0).cpu().numpy()


def channel_grid(feature_map, tile_size=48, colormap=cv2.COLORMAP_VIRIDIS):
    """every channel of feature_map ([1, C, H, W]) as its own tile, each
    independently min-max normalized (raw magnitude varies a lot channel to
    channel), tiled into a square-ish grid."""
    activations = feature_map.detach().float().squeeze(0).cpu().numpy()  # [C, H, W]
    num_channels = activations.shape[0]
    cols = int(np.ceil(np.sqrt(num_channels)))
    rows = int(np.ceil(num_channels / cols))

    blank = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
    tiles = [blank] * (rows * cols)
    for c in range(num_channels):
        chan = activations[c]
        lo, hi = chan.min(), chan.max()
        normalized = (chan - lo) / (hi - lo + 1e-6)
        gray = np.clip(normalized * 255.0, 0, 255).astype(np.uint8)
        gray = cv2.resize(gray, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)
        tiles[c] = cv2.applyColorMap(gray, colormap)

    grid_rows = [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)]
    return np.vstack(grid_rows)


def diff_heatmap(
    clean_map, corrupted_map, height=480, width=640, colormap=cv2.COLORMAP_VIRIDIS
):
    """|corrupted - clean| mean-channel activation, contrast-stretched"""
    diff = np.abs(_mean_activation(corrupted_map) - _mean_activation(clean_map))
    peak = diff.max()
    if peak > 1e-8:
        diff = diff / peak
    gray = np.clip(diff * 255.0, 0, 255).astype(np.uint8)
    gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_NEAREST)
    return cv2.applyColorMap(gray, colormap)


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data_dir", required=True)
    p.add_argument("--split", default="test")
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="selects the sample AND seeds the corruption",
    )
    p.add_argument("--modality", choices=["rgb", "event", "fusion"], required=True)
    p.add_argument(
        "--checkpoint", required=True, help="trained checkpoint from src/train.py"
    )
    p.add_argument(
        "--init-weights",
        required=True,
        help="base YOLO weights used to construct the model",
    )
    p.add_argument(
        "--corruption", choices=list(CORRUPTION_MODALITY.keys()), required=True
    )
    p.add_argument("--severity", type=int, choices=[1, 2], default=1)
    p.add_argument(
        "--tile-size",
        type=int,
        default=48,
        help="pixel size of each channel's tile in the grid",
    )
    p.add_argument("--out_dir", default="out/feature_maps")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    corruption_modality = CORRUPTION_MODALITY[args.corruption]
    if args.modality != "fusion" and corruption_modality != args.modality:
        print(
            f"NOTE: --corruption {args.corruption} affects the {corruption_modality} stream, "
            f"but --modality {args.modality} never looks at it - clean/corrupted maps will be identical."
        )

    dataset = DSECDetection(data_dir=args.data_dir, split=args.split)
    sample_index = int(np.random.default_rng(args.seed).integers(len(dataset)))
    sample = dataset[sample_index]
    print(
        f"Sample {sample_index}/{len(dataset)}: {sample['name']} @ t={sample['timestamp']}"
    )

    corruptor = ModalityCorruptor(
        modality=corruption_modality,
        corruption=args.corruption,
        severity=args.severity,
        seed=args.seed,
    )
    corrupted_sample = corruptor(sample, sample_index=sample_index)

    clean_batch = collate_fn([sample])
    corrupted_batch = collate_fn([corrupted_sample])

    model = load_trained_model(args, device)
    model.eval()

    with torch.no_grad():
        clean_maps = extract_feature_maps(model, args.modality, clean_batch, device)
        corrupted_maps = extract_feature_maps(
            model, args.modality, corrupted_batch, device
        )

    out_dir = (
        Path(args.out_dir)
        / f"{args.modality}_{args.corruption}_sev{args.severity}"
        / f"{args.seed}_{sample_index}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    for branch in clean_maps:
        for level in P_LEVELS:
            clean_fm = clean_maps[branch][level]
            corrupted_fm = corrupted_maps[branch][level]
            num_channels = clean_fm.shape[1]

            clean_grid = channel_grid(clean_fm, tile_size=args.tile_size)
            corrupted_grid = channel_grid(corrupted_fm, tile_size=args.tile_size)
            diff_map = diff_heatmap(clean_fm, corrupted_fm)

            prefix = out_dir / f"{branch}_{level}"
            cv2.imwrite(f"{prefix}_channels_clean.png", clean_grid)
            cv2.imwrite(f"{prefix}_channels_corrupted.png", corrupted_grid)
            cv2.imwrite(f"{prefix}_diff_meanchannel.png", diff_map)
            print(
                f"wrote {branch} {level}: {num_channels} channels -> {prefix.name}_channels_{{clean,corrupted}}.png + _diff_meanchannel.png"
            )

    print(f"\nAll feature-map grids written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
