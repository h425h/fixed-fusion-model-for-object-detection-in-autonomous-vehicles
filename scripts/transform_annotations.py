"""
scripts/transform_annotations.py
Annotation transformations, coordinate mapping, small-box filtering,
and official 8-class mapping for DSEC-Detection object detection pipeline.
Author: Harsh Mishra (hmis0374)
"""

from typing import Dict, List, Tuple, Union, Optional
import numpy as np


# Official DSEC-Detection 8-Class Mapping (matches tracks.npy / uzh-rpg/dsec-det)
DSEC_CLASSES = {
    0: "pedestrian",
    1: "rider",
    2: "car",
    3: "bus",
    4: "truck",
    5: "bicycle",
    6: "motorcycle",
    7: "train",
}

# Optional 3-class standard reduction (Car, Pedestrian, Large Vehicle) per Tomy et al. (ICRA 2022)
DSEC_3_CLASS_MAP = {
    0: 1,  # pedestrian -> pedestrian (1)
    1: 1,  # rider -> pedestrian (1)
    2: 0,  # car -> car (0)
    3: 2,  # bus -> large_vehicle (2)
    4: 2,  # truck -> large_vehicle (2)
    5: 1,  # bicycle -> pedestrian / two-wheeler (1)
    6: 1,  # motorcycle -> pedestrian / two-wheeler (1)
    7: 2,  # train -> large_vehicle (2)
}


class DSECAnnotationTransform:
    """
    Transforms raw tracks.npy records into normalized YOLO or PyTorch format.
    Handles coordinate conversion, boundary clamping, and small-box filtering.
    """

    def __init__(
        self,
        img_width: int = 640,
        img_height: int = 480,
        min_diagonal: float = 30.0,
        class_mapping: Optional[Dict[int, int]] = None,
        to_yolo_format: bool = True,
    ):
        self.img_w = img_width
        self.img_h = img_height
        self.min_diagonal = min_diagonal
        self.class_mapping = class_mapping
        self.to_yolo = to_yolo_format

    def __call__(
        self, tracks: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, int]]:
        """
        Args:
            tracks: Structured array from tracks.npy (keys: 't', 'x', 'y', 'w', 'h', 'class_id', etc.)
        Returns:
            transformed_boxes: (N, 5) array:
                - If to_yolo: [class_id, cx_norm, cy_norm, w_norm, h_norm]
                - If xyxy:    [class_id, x1, y1, x2, y2]
            stats: Dictionary with drop counts and processed box counts
        """
        if len(tracks) == 0:
            return np.empty((0, 5), dtype=np.float32), {
                "total": 0,
                "dropped_bounds": 0,
                "dropped_small": 0,
                "valid": 0,
            }

        valid_boxes = []
        dropped_bounds = 0
        dropped_small = 0

        for t in tracks:
            raw_x = float(t["x"])
            raw_y = float(t["y"])
            raw_w = float(t["w"])
            raw_h = float(t["h"])
            raw_cls = int(t["class_id"])

            # 1. Clamp bounding box to image boundaries (640 x 480)
            x1 = max(0.0, min(float(self.img_w), raw_x))
            y1 = max(0.0, min(float(self.img_h), raw_y))
            x2 = max(0.0, min(float(self.img_w), raw_x + raw_w))
            y2 = max(0.0, min(float(self.img_h), raw_y + raw_h))

            w = x2 - x1
            h = y2 - y1

            # Drop degenerate boxes
            if w <= 0.0 or h <= 0.0:
                dropped_bounds += 1
                continue

            # 2. Filter out small boxes with diagonal < min_diagonal (30 px threshold)
            diagonal = np.sqrt(w**2 + h**2)
            if diagonal < self.min_diagonal:
                dropped_small += 1
                continue

            # 3. Class mapping
            if self.class_mapping is not None:
                if raw_cls not in self.class_mapping:
                    dropped_bounds += 1
                    continue
                cls_id = self.class_mapping[raw_cls]
            else:
                cls_id = raw_cls

            # 4. Format Conversion
            if self.to_yolo:
                # Normalized YOLO format: class_id, cx, cy, w, h in [0, 1]
                cx = ((x1 + x2) / 2.0) / self.img_w
                cy = ((y1 + y2) / 2.0) / self.img_h
                w_norm = w / self.img_w
                h_norm = h / self.img_h
                valid_boxes.append([cls_id, cx, cy, w_norm, h_norm])
            else:
                # Absolute pixel coordinates: class_id, x1, y1, x2, y2
                valid_boxes.append([cls_id, x1, y1, x2, y2])

        stats = {
            "total": len(tracks),
            "dropped_bounds": dropped_bounds,
            "dropped_small": dropped_small,
            "valid": len(valid_boxes),
        }

        if len(valid_boxes) == 0:
            return np.empty((0, 5), dtype=np.float32), stats

        return np.array(valid_boxes, dtype=np.float32), stats


def yolo_to_xyxy(
    yolo_box: Union[np.ndarray, List[float]],
    img_w: int = 640,
    img_h: int = 480,
) -> Tuple[int, int, int, int]:
    """Helper to convert normalized YOLO [cx, cy, w, h] to pixel [x1, y1, x2, y2]."""
    cx, cy, bw, bh = yolo_box[1:5]
    x1 = int((cx - bw / 2.0) * img_w)
    y1 = int((cy - bh / 2.0) * img_h)
    x2 = int((cx + bw / 2.0) * img_w)
    y2 = int((cy + bh / 2.0) * img_h)
    return max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)