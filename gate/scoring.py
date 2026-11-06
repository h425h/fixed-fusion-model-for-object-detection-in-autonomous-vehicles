"""
Per-frame detector scoring for gate calibration.

Loads the YOLO26s RGB and event checkpoints, runs them over frames, and scores
each frame independently with F1 at a single IoU and confidence threshold.

Matching follows the same rules as src/metrics.py (class-aware, greedy in
descending confidence, each ground-truth box matched at most once) but is
reimplemented here so the per-frame semantics are explicit and testable, rather
than relying on Ultralytics' private BaseValidator.match_predictions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.nms import non_max_suppression

HEIGHT, WIDTH = 480, 640
NUM_CLASSES = 8
MIN_BOX_DIAGONAL_PX = 15  # matches src/dataset.py
NMS_IOU = 0.6
IN_CHANNELS = {"rgb": 3, "event": 2}


def build_model(modality: str, ckpt: Path, device: torch.device) -> DetectionModel:
    """Rebuild the YOLO26s architecture and load a trained checkpoint."""
    model = DetectionModel(
        cfg="yolo26s.yaml", ch=IN_CHANNELS[modality], nc=NUM_CLASSES, verbose=False
    )
    model.args = DEFAULT_CFG
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"{modality}: {len(missing)} missing / {len(unexpected)} unexpected keys"
        )
    return model.to(device).eval()


def rgb_tensor(rgb: np.ndarray) -> torch.Tensor:
    """(H,W,3) uint8 RGB -> (1,3,H,W) float in [0,1]. Matches collate_fn."""
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0)


def event_tensor(events, height=HEIGHT, width=WIDTH) -> torch.Tensor:
    """
    Two-channel polarity histogram, log1p-compressed and per-channel max-normalised.
    Byte-for-byte the same transform as src/dataset.py::build_event_histogram.
    """
    x = np.asarray(events["x"])
    y = np.asarray(events["y"])
    p = np.asarray(events["p"])
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y, p = x[valid].astype(np.int64), y[valid].astype(np.int64), p[valid]
    channel = (~(p > 0)).astype(np.int64)  # channel 0 = positive
    flat = (channel * height + y) * width + x
    counts = np.bincount(flat, minlength=2 * height * width).astype(np.float32)
    hist = torch.from_numpy(counts.reshape(2, height, width)).log1p()
    hist = hist / (hist.amax(dim=(1, 2), keepdim=True) + 1e-6)
    return hist.unsqueeze(0)


def gt_boxes(tracks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Ground truth as xyxy pixels + class ids, applying the same clipping and
    minimum-diagonal filter the models were trained with.
    """
    if len(tracks) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
    x1 = np.clip(tracks["x"].astype(np.float32), 0, WIDTH)
    y1 = np.clip(tracks["y"].astype(np.float32), 0, HEIGHT)
    x2 = np.clip((tracks["x"] + tracks["w"]).astype(np.float32), 0, WIDTH)
    y2 = np.clip((tracks["y"] + tracks["h"]).astype(np.float32), 0, HEIGHT)
    w, h = x2 - x1, y2 - y1
    keep = (w > 0) & (h > 0) & (np.hypot(w, h) >= MIN_BOX_DIAGONAL_PX)
    return (
        np.stack([x1, y1, x2, y2], 1)[keep],
        tracks["class_id"].astype(np.int64)[keep],
    )


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two sets of xyxy boxes -> (len(a), len(b))."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def match_frame(
    pred_boxes, pred_cls, pred_conf, gt_bx, gt_cls, iou_thr=0.5
) -> tuple[int, int, int]:
    """
    Class-aware greedy matching, descending confidence, one GT per prediction.

    Returns (tp, fp, fn).
    """
    n_gt = len(gt_bx)
    if len(pred_boxes) == 0:
        return 0, 0, n_gt
    if n_gt == 0:
        return 0, len(pred_boxes), 0

    order = np.argsort(-pred_conf)
    ious = iou_matrix(pred_boxes[order], gt_bx)
    same = pred_cls[order][:, None] == gt_cls[None, :]
    ious = np.where(same, ious, 0.0)

    used = np.zeros(n_gt, bool)
    tp = 0
    for i in range(len(order)):
        row = np.where(used, -1.0, ious[i])
        j = int(row.argmax())
        if row[j] >= iou_thr:
            used[j] = True
            tp += 1
    return tp, len(pred_boxes) - tp, n_gt - tp


def f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom > 0 else 0.0


@torch.no_grad()
def predict(model, tensor, device, conf_thres: float):
    """Run one frame; returns (boxes_xyxy, cls, conf) as numpy."""
    out = model(tensor.to(device))
    raw = out[0] if isinstance(out, (list, tuple)) else out
    det = non_max_suppression(
        raw, conf_thres=conf_thres, iou_thres=NMS_IOU, nc=NUM_CLASSES
    )[0].cpu().numpy()
    if len(det) == 0:
        return (
            np.zeros((0, 4), np.float32),
            np.zeros((0,), np.int64),
            np.zeros((0,), np.float32),
        )
    return det[:, :4], det[:, 5].astype(np.int64), det[:, 4]
