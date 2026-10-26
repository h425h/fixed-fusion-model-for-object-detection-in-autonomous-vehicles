from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import DetMetrics, box_iou
from ultralytics.utils.nms import non_max_suppression

from dataset import CLASS_NAMES, NUM_CLASSES

IOU_THRESHOLDS = torch.linspace(0.5, 0.95, 10)
CAR_PED_CLASS_IDS = {CLASS_NAMES.index("pedestrian"), CLASS_NAMES.index("car")}


def xywhn_to_xyxy(boxes: torch.Tensor, img_w: int, img_h: int) -> torch.Tensor:
    # (x-center, y-center, w, h) in [0,1] -> (x-left, y-top, x-right, y-bottom) in pixels
    # used by evaluate() to reformat boxes from target so it lines up with NMS output
    xc, yc, w, h = boxes.unbind(-1)
    x1 = (xc - w / 2) * img_w
    y1 = (yc - h / 2) * img_h
    x2 = (xc + w / 2) * img_w
    y2 = (yc + h / 2) * img_h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def match_predictions(
    pred_cls: torch.Tensor, target_cls: torch.Tensor, iou: torch.Tensor
) -> torch.Tensor:
    # shady stuff, not public API. If a future ultralytics upgrade breaks this call,
    # reimplement the matching logic directly here.
    return BaseValidator.match_predictions(
        SimpleNamespace(iouv=IOU_THRESHOLDS.to(iou.device)), pred_cls, target_cls, iou
    )


def compute_robustness_drop(
    clean_metrics: dict, degraded_metrics: dict, metric: str = "map50"
) -> float:
    """Compute Δ_robust = clean metric - degraded metric."""
    if metric not in clean_metrics or metric not in degraded_metrics:
        raise KeyError(f"Metric {metric!r} must exist in both metric dictionaries")
    return float(clean_metrics[metric] - degraded_metrics[metric])


@torch.no_grad()
def evaluate(model, loader, device, modality, on_batch=None):
    model.eval()
    metrics = DetMetrics(names=dict(enumerate(CLASS_NAMES)))
    metrics.clear_stats()
    metrics_car_ped = DetMetrics(names=dict(enumerate(CLASS_NAMES)))
    metrics_car_ped.clear_stats()

    img_idx = 0
    for batch in tqdm(loader, desc="[val]", unit="batch", leave=False):
        targets = batch["target"].to(device, non_blocking=True)

        if modality in ("fusion", "gated", "learned"):
            rgb = batch["rgb"].to(device, non_blocking=True)
            event = batch["event"].to(device, non_blocking=True)
            img_h, img_w = rgb.shape[-2:]

            if modality == "learned":
                indicators = batch.get("indicators")
                if indicators is None:
                    raise KeyError(
                        "Learned gate validation requires indicators."
                    )
                preds = model((
                    rgb,
                    event,
                    indicators.to(device, non_blocking=True),
                ))
            else:
                alpha = batch.get("alpha")
                if alpha is None:
                    preds = model((rgb, event))
                else:
                    preds = model((
                        rgb,
                        event,
                        alpha.to(device, non_blocking=True),
                    ))
        else:
            imgs = batch[modality].to(device, non_blocking=True)
            img_h, img_w = imgs.shape[-2:]
            preds = model(imgs)

        dets = non_max_suppression(
            preds, conf_thres=0.001, iou_thres=0.6, nc=NUM_CLASSES
        )

        # Raw detections, before they are reduced to statistics.
        if on_batch is not None:
            on_batch(batch, dets, img_idx)

        for batch_idx, det in enumerate(dets):
            target = targets[targets[:, 0] == batch_idx]
            target_cls = target[:, 1]
            target_boxes = xywhn_to_xyxy(target[:, 2:6], img_w, img_h)

            pred_cls, pred_boxes, pred_conf = det[:, 5], det[:, :4], det[:, 4]

            if target_cls.numel() == 0 or pred_cls.numel() == 0:
                tp = np.zeros((pred_cls.shape[0], IOU_THRESHOLDS.numel()), dtype=bool)
            else:
                iou = box_iou(target_boxes, pred_boxes)
                tp = match_predictions(pred_cls, target_cls, iou).cpu().numpy()

            metrics.update_stats(
                {
                    "tp": tp,
                    "conf": pred_conf.cpu().numpy(),
                    "pred_cls": pred_cls.cpu().numpy(),
                    "target_cls": target_cls.cpu().numpy(),
                    "target_img": np.unique(target_cls.cpu().numpy()),
                    "im_name": str(img_idx),
                }
            )

            # optional. log car+pedestrian-only metrics
            target_mask = torch.isin(
                target_cls,
                torch.tensor(list(CAR_PED_CLASS_IDS), device=target_cls.device),
            )
            pred_mask = torch.isin(
                pred_cls, torch.tensor(list(CAR_PED_CLASS_IDS), device=pred_cls.device)
            )
            sub_target_cls, sub_pred_cls = target_cls[target_mask], pred_cls[pred_mask]

            if sub_target_cls.numel() == 0 or sub_pred_cls.numel() == 0:
                sub_tp = np.zeros(
                    (sub_pred_cls.shape[0], IOU_THRESHOLDS.numel()), dtype=bool
                )
            else:
                sub_iou = box_iou(target_boxes[target_mask], pred_boxes[pred_mask])
                sub_tp = (
                    match_predictions(sub_pred_cls, sub_target_cls, sub_iou)
                    .cpu()
                    .numpy()
                )

            metrics_car_ped.update_stats(
                {
                    "tp": sub_tp,
                    "conf": pred_conf[pred_mask].cpu().numpy(),
                    "pred_cls": sub_pred_cls.cpu().numpy(),
                    "target_cls": sub_target_cls.cpu().numpy(),
                    "target_img": np.unique(sub_target_cls.cpu().numpy()),
                    "im_name": str(img_idx),
                }
            )
            img_idx += 1

    metrics.process()
    precision, recall, map50, map50_95 = metrics.mean_results()

    metrics_car_ped.process()
    precision_cp, recall_cp, map50_cp, map50_95_cp = metrics_car_ped.mean_results()

    # AP@0.5 per class, for the classes that actually appeared.
    per_class = {
        f"ap50_{CLASS_NAMES[int(c)]}": float(metrics.class_result(i)[2])
        for i, c in enumerate(metrics.ap_class_index)
    }

    return {
        **per_class,
        "precision": precision,
        "recall": recall,
        "map50": map50,
        "map50-95": map50_95,
        "precision_car_ped": precision_cp,
        "recall_car_ped": recall_cp,
        "map50_car_ped": map50_cp,
        "map50-95_car_ped": map50_95_cp,
    }
