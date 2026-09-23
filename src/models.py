from pathlib import Path
from typing import Literal

import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.downloads import attempt_download_asset

IN_CHANNELS = {"rgb": 3, "event": 2}


def build_detector(
    modality: Literal["rgb", "event"],
    weights: str | Path,
    num_classes: int,
    device: torch.device,
    model_name: str = "yolo11s",
) -> DetectionModel:
    if modality not in IN_CHANNELS:
        raise ValueError(
            f"modality must be one of {list(IN_CHANNELS)}, got {modality!r}"
        )

    weights = attempt_download_asset(weights)
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model = DetectionModel(
        cfg=f"{model_name}.yaml",
        ch=IN_CHANNELS[modality],
        nc=num_classes,
        verbose=False,
    )
    model.load(ckpt, verbose=False)
    model.args = DEFAULT_CFG
    return model.to(device)
