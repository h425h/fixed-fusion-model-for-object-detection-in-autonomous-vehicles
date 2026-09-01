# Format/path/file handling imports
import json
import tempfile
from pathlib import Path
import os
import random
from bisect import bisect_right

import cv2
import numpy as np
from ultralytics import YOLO
# Make sure pycocotools is installed: pip install pycocotools
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import Dataset
# !!!! Import DSEC dataset handling from the local module
from DSEC_visualised_pythonver import DSECSequence, CLASSES

# ====================================================================
# TODO / KNOWN LIMITATIONS
# ====================================================================

# - Change arguements for YOLO prediction "yolo_predict" to avoid relying on global `model`.
# - Add controlled synthetic tests with known expected mAP.
# - Add support for event-based YOLO prediction once implemented.
# - Current version is for overfit evaluation, single sequence performs worse, however that's
#   to be expected
# - Current performance varies with the evaluated subset size relative to the full manifest. 
#   More rigorous testing through randomised subset selection, rather than relying on manifest order, 
#   would be preferable.

# Current status:
# - Evaluator has been tested with dummy predictions (mAP@0.5 = 0).
# - Evaluator has been tested with a YOLO overfit model (mAP@0.5 = 0.7705).
# - Manual visual overlays have been used as a basic sanity check.
# - Preliminary mAP results are consistent with expectations.


# These do (should) not currently prevent the evaluator from being used for
# preliminary model comparison and overfit testing.

# ====================================================================
# Overfit Dataset, used for testing evaluation performance against overfit manifest.
# ====================================================================
class OverfitSubsetDataset(Dataset):
    """
    Loads the exact frames listed in an overfit training manifest.
    Used to compare evaluation-time mAP against the mAP obtained during
    the overfit training experiment.
    """
    def __init__(self, sequence_path: str, manifest_path: str):
        self.seq = DSECSequence(Path(sequence_path))
        manifest = json.loads(Path(manifest_path).read_text())
        self.frame_indices = [f["frame_idx"] for f in manifest["frames"]]
        # Random subset used only for visual inspection.
        """random.seed(1)
        self.sample_frames = random.sample(manifest["frames"], 10)

        for f in self.sample_frames:
            print(f["stem"], f["frame_idx"], f["n_boxes_written"])"""

    def __len__(self):
        return len(self.frame_indices)

    def __getitem__(self, idx):
        target_frame = self.frame_indices[idx]
        image_path = self.seq.images[target_frame]
        image = cv2.imread(str(image_path))
        idx0, idx1 = self.seq.frame_to_track_slices[target_frame]
        tracks = self.seq.tracks[idx0:idx1]
        return {"image": image, "tracks": tracks, "timestamp": self.seq.timestamps[target_frame], "name": self.seq.name}

# ====================================================================
# DUMMY DATASET (for testing the evaluator without real images)
# ====================================================================
class DummyDataset(Dataset):
    """Generates fake images and random bounding boxes for testing."""
    def __init__(self, num_samples=50, img_size=(480, 640)):
        self.num_samples = num_samples
        self.img_h, self.img_w = img_size
        # Mimic the track dtype from DSEC
        self.track_dtype = np.dtype([
            ('x', 'f4'), ('y', 'f4'), ('w', 'f4'), ('h', 'f4'),
            ('class_id', 'i4'), ('track_id', 'i4'), ('t', 'i8')
        ])

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Random image (BGR format)
        image = np.random.randint(0, 256, (self.img_h, self.img_w, 3), dtype=np.uint8)

        # Random number of boxes (0 to 5)
        num_boxes = np.random.randint(0, 6)
        tracks = []
        for _ in range(num_boxes):
            x = np.random.uniform(0, self.img_w - 20)
            y = np.random.uniform(0, self.img_h - 20)
            w = np.random.uniform(20, min(self.img_w - x, 100))
            h = np.random.uniform(20, min(self.img_h - y, 100))
            cls_id = np.random.randint(0, len(CLASSES))
            track = np.array([(x, y, w, h, cls_id, 0, 0)], dtype=self.track_dtype)
            tracks.append(track)
        tracks = np.concatenate(tracks) if tracks else np.array([], dtype=self.track_dtype)

        return {
            "image": image,
            "events": {},          # dummy events – not used by evaluator
            "tracks": tracks,
            "timestamp": 0,
            "name": "dummy",
        }

# ====================================================================
# SINGLE SEQUENCE DATASET
# ====================================================================
class SingleSequenceDataset(Dataset):
    """Loads a single DSEC sequence, using our own glob for images."""
    def __init__(self, sequence_path: str):
        self.seq = DSECSequence(Path(sequence_path))
        # Locate the image directory
        base_img = Path(sequence_path) / "images" / "left"
        if not base_img.exists():
            raise FileNotFoundError(f"Image directory not found: {base_img}")
        # Search for PNGs in any subdirectory (distorted, rectified, etc.)
        self.image_paths = sorted(base_img.rglob("*.png"))
        if not self.image_paths:
            raise FileNotFoundError(f"No PNG images found in {base_img}")
        # Number of frames is one less than the number of images (we need pairs)
        self.num_frames = len(self.image_paths) - 1

    def __len__(self):
        return self.num_frames

    def __getitem__(self, idx):
        sequence = self.seq
        target_frame = idx + 1  # because we use frame pairs (idx, idx+1)
        # Load the image using our own path list
        image_path = self.image_paths[target_frame]
        image = cv2.imread(str(image_path))

        # Get timestamps for the pair
        t0, t1 = sequence.timestamps[[target_frame - 1, target_frame]]
        events = sequence.get_events_in_timewindow(t0, t1)

        # Get tracks for this frame
        idx0, idx1 = sequence.frame_to_track_slices[target_frame]
        tracks = sequence.tracks[idx0:idx1]

        return {
            "image": image,
            "events": events,
            "tracks": tracks,
            "timestamp": sequence.timestamps[target_frame],
            "name": sequence.name,
        }
        
# ====================================================================
# Multi SEQUENCE DATASET
# ====================================================================
class MultiSequenceDataset(Dataset):
    """
    Loads all sequences inside a given split folder (e.g., 'test' or 'train').
    Skips sequences that have no PNG images.
    """
    def __init__(self, data_dir: str, split: str = "test"):
        self.base_path = Path(data_dir) / split
        if not self.base_path.exists():
            raise FileNotFoundError(f"Split directory not found: {self.base_path}")

        self.sequences = []       # list of dicts: {seq, png_files, num_frames}
        self.cumulative_lens = [] # cumulative sum of frame counts

        for seq_dir in sorted(self.base_path.iterdir()):
            if not seq_dir.is_dir():
                continue

            try:
                seq = DSECSequence(seq_dir)

                # Robustly find PNG images anywhere in images/left/
                img_base = seq_dir / "images" / "left"
                if not img_base.exists():
                    print(f"Skipping {seq_dir.name}: no images/left/ folder")
                    continue

                png_files = sorted(img_base.rglob("*.png"))
                if len(png_files) < 2:
                    print(f"Skipping {seq_dir.name}: only {len(png_files)} images found (need at least 2)")
                    continue

                # Number of usable frames = min(timestamps-1, images-1)
                num_frames = len(seq)  # this is len(timestamps) - 1
                if num_frames > len(png_files) - 1:
                    print(f"Warning: {seq_dir.name} has {len(png_files)} images but {num_frames+1} timestamps. Clamping.")
                    num_frames = len(png_files) - 1

                if num_frames <= 0:
                    print(f"Skipping {seq_dir.name}: no valid frame pairs")
                    continue

                self.sequences.append({
                    "seq": seq,
                    "png_files": png_files,
                    "num_frames": num_frames
                })
                self.cumulative_lens.append(num_frames)

                print(f"Added {seq_dir.name}: {num_frames} samples, {len(png_files)} images")

            except Exception as e:
                print(f"Skipping {seq_dir.name}: {e}")

        if not self.sequences:
            print("No sequences with images found in", self.base_path)
            self.cumulative_lens = []
        else:
            self.cumulative_lens = np.cumsum(self.cumulative_lens).tolist()

    def __len__(self):
        return sum(seq["num_frames"] for seq in self.sequences)

    def _locate_sample(self, global_idx):
        if not self.sequences:
            raise IndexError("Dataset is empty")
        seq_idx = bisect_right(self.cumulative_lens, global_idx)
        prev_count = self.cumulative_lens[seq_idx - 1] if seq_idx > 0 else 0
        local_idx = global_idx - prev_count
        return self.sequences[seq_idx], local_idx

    def __getitem__(self, idx):
        seq_info, local_idx = self._locate_sample(idx)
        seq = seq_info["seq"]
        png_files = seq_info["png_files"]

        target_frame = local_idx + 1
        image_path = png_files[target_frame]
        image = cv2.imread(str(image_path))

        t0, t1 = seq.timestamps[[target_frame - 1, target_frame]]
        events = seq.get_events_in_timewindow(t0, t1)

        idx0, idx1 = seq.frame_to_track_slices[target_frame]
        tracks = seq.tracks[idx0:idx1]

        return {
            "image": image,
            "events": events,
            "tracks": tracks,
            "timestamp": seq.timestamps[target_frame],
            "name": seq.name,
        }

# ==============================================================================
# YOLO Object Detector, uses the formatting of YOLO.
# ==============================================================================
def yolo_predict(sample):
    image = sample["image"]
    results = model.predict(image, conf=0.001, verbose=False)[0]

    preds = []
    for box, score, cls in zip(results.boxes.xyxy.tolist(),
                                 results.boxes.conf.tolist(),
                                 results.boxes.cls.int().tolist()):
        x1, y1, x2, y2 = box
        preds.append({
            "bbox": [x1, y1, x2 - x1, y2 - y1],   # COCO format: x, y, w, h — NOT xyxy
            "score": float(score),
            "category_id": int(cls) + 1,           # COCO is 1-indexed
        })
    return preds
    
# ==============================================================================
# DUMMY Object Detector (No YOLOv11 implementation yet, for sanity).
# ==============================================================================
def dummy_predict(sample):
    """
    Generates random bounding boxes – mimics a real detector.
    """
    image = sample["image"]
    h, w = image.shape[:2]
    
    # Random number of detections (0 to 8)
    num_detections = np.random.randint(0, 9)
    preds = []
    
    for _ in range(num_detections):
        x = np.random.uniform(0, w - 20)
        y = np.random.uniform(0, h - 20)
        box_w = np.random.uniform(20, min(w - x, 150))
        box_h = np.random.uniform(20, min(h - y, 150))
        score = np.random.uniform(0.2, 0.9)
        cls = np.random.randint(0, len(CLASSES))
        
        preds.append({
            "bbox": [float(x), float(y), float(box_w), float(box_h)],
            "score": float(score),
            "category_id": int(cls + 1)  # COCO uses 1-based IDs
        })
    return preds

# ====================================================================
# HELPER: BUILD GROUND TRUTH IN COCO FORMAT
# ====================================================================
def build_coco_ground_truth(dataset, class_names):
    images = []
    annotations = []
    ann_id = 1
    
    for idx in range(len(dataset)):
        sample = dataset[idx]
        img = sample["image"]
        h, w = img.shape[:2]
        images.append({
            "id": idx,
            "width": int(w),
            "height": int(h)
        })
        
        tracks = sample["tracks"]
        if len(tracks) > 0:
            for track in tracks:
                x = float(track["x"])
                y = float(track["y"])
                w_box = float(track["w"])
                h_box = float(track["h"])
                cls_id = int(track["class_id"])
                cat_id = cls_id + 1
                
                annotations.append({
                    "id": ann_id,
                    "image_id": idx,
                    "bbox": [x, y, w_box, h_box],
                    "category_id": cat_id,
                    "area": float(w_box * h_box),
                    "iscrowd": 0
                })
                ann_id += 1
    
    categories = [{"id": i+1, "name": name} for i, name in enumerate(class_names)]
    coco_gt_dict = {
        "images": images,
        "annotations": annotations,
        "categories": categories
    }
    
    coco_gt = COCO()
    coco_gt.dataset = coco_gt_dict
    coco_gt.createIndex()
    return coco_gt

def draw_dual_overlay(image, gt_boxes, gt_labels, pred_boxes, pred_scores, pred_labels, class_names):
    vis = image.copy()

    # Ground truth in GREEN
    for box, cls in zip(gt_boxes, gt_labels):
        x1, y1, x2, y2 = [int(v) for v in box]
        label = class_names[cls] if cls < len(class_names) else f"C{cls}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis, f"GT:{label}", (x1, max(10, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    # Predictions in RED — only show reasonably confident ones for readability
    for box, score, cls in zip(pred_boxes, pred_scores, pred_labels):
        if score < 0.25:
            continue  # visual filter only — your evaluator still sees all of them
        x1, y1, x2, y2 = [int(v) for v in box]
        label = class_names[cls] if cls < len(class_names) else f"C{cls}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 1)
        cv2.putText(vis, f"P:{label} {score:.2f}", (x1, min(image.shape[0]-5, y2 + 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    return vis

def generate_visual_checks(sample_frames, seq, model, out_di):
    # You also gotta change this path, should probably make it a passed in value.
    out_dir = Path(out_di)
    out_dir.mkdir(exist_ok=True)

    for f in sample_frames:
        frame_idx = f["frame_idx"]
        image_path = seq.images[frame_idx]
        image = cv2.imread(str(image_path))

        idx0, idx1 = seq.frame_to_track_slices[frame_idx]
        tracks = seq.tracks[idx0:idx1]
        gt_boxes, gt_labels = [], []
        for t in tracks:
            x1, y1 = max(0.0, float(t["x"])), max(0.0, float(t["y"]))
            x2 = min(640.0, float(t["x"] + t["w"]))
            y2 = min(480.0, float(t["y"] + t["h"]))
            if x2 - x1 <= 0 or y2 - y1 <= 0:
                continue
            gt_boxes.append([x1, y1, x2, y2])
            gt_labels.append(int(t["class_id"]))

        results = model.predict(str(image_path), conf=0.001, verbose=False)[0]
        pred_boxes = results.boxes.xyxy.tolist()
        pred_scores = results.boxes.conf.tolist()
        pred_labels = results.boxes.cls.int().tolist()

        vis = draw_dual_overlay(image, gt_boxes, gt_labels, pred_boxes, pred_scores, pred_labels, CLASSES)
        out_path = out_dir / f"{f['stem']}_check.png"
        cv2.imwrite(str(out_path), vis)
        print(f"Saved {out_path.name} — {len(gt_boxes)} GT boxes, {sum(1 for s in pred_scores if s >= 0.25)} confident predictions")

# ====================================================================
# EVALUATOR CLASS
# ====================================================================
class Evaluator:
    def __init__(self, dataset, class_names, predict_fn):
        self.dataset = dataset
        self.class_names = class_names
        self.predict_fn = predict_fn
        self.coco_gt = build_coco_ground_truth(dataset, class_names)
        
    def evaluate(self, max_samples=None):
        print(f"Running evaluation on {max_samples if max_samples else 'all'} samples...")
        all_predictions = []
        
        num_samples = len(self.dataset)
        if max_samples is not None:
            num_samples = min(max_samples, num_samples)
        
        for idx in range(num_samples):
            sample = self.dataset[idx]
            preds = self.predict_fn(sample)
            
            for p in preds:
                p["image_id"] = idx
                p["bbox"] = [float(v) for v in p["bbox"]]
                p["category_id"] = int(p["category_id"])
                p["score"] = float(p["score"])
            
            all_predictions.extend(preds)
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(all_predictions, f)
            temp_path = f.name

        # file is now closed and unlocked — safe for pycocotools to open on Windows
        coco_dt = self.coco_gt.loadRes(temp_path)

        coco_eval = COCOeval(self.coco_gt, coco_dt, iouType='bbox')
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        os.remove(temp_path)  # clean up manually since delete=False skips auto-cleanup

        stats = coco_eval.stats
        results = {
            "mAP@0.5:0.95": stats[0],
            "mAP@0.5": stats[1],
            "mAP@0.75": stats[2],
            "AR@100": stats[8]
        }
        return results

# ====================================================================
# RUN IT!
# ====================================================================
if __name__ == "__main__":
    # Paths, would function better if passed in via arguments, but for now is TODO:
    sequence_path = r"C:/Users/samir/Documents/UNI/Year 3/SOFT3888/data_dir/train/zurich_city_11_a" ### !!!! CHANGE THIS PATH TO YOUR LOCAL DSEC DATASET LOCATION
    # DATA_PATH = r"C:/Users/samir/Documents/UNI/Year 3/SOFT3888/data_dir" ### !!!! CHANGE THIS PATH TO YOUR LOCAL DSEC DATASET LOCATION
    model = YOLO(r"C:\Users\samir\Documents\UNI\Year 3\SOFT3888\SOFT3888_T10_02\runs\detect\overfit_check\weights\best.pt")
    out_di = r"C:/Users/samir/Documents/UNI/Year 3/SOFT3888/data_dir/manual_check" # Path for manual visual check output.

    # Testing sets, could also be better same way as above.    
    # Use the entire test_small folder (or switch to "test" later)
    # test_set = MultiSequenceDataset(data_dir=DATA_PATH, split="test_small")
    # test_set = SingleSequenceDataset(sequence_path)
    # test_set = DummyDataset(num_samples=50)

    # Overfit currently takes direct path, DATA_PATH is better for taking all the relevant images
    test_set = OverfitSubsetDataset(
        sequence_path,
        manifest_path=r"C:/Users/samir/Documents/UNI/Year 3/SOFT3888/data_dir/overfit_subset/manifest.json",
    )
    
    # Or if you want to test the full "test" split (once downloaded):
    # test_set = MultiSequenceDataset(data_dir=DATA_PATH, split="test")
    print(f"Total samples in dataset: {len(test_set)}")
    
    # evaluator = Evaluator(test_set, CLASSES, dummy_predict) # Create the evaluator with the dummy predictor.
    # generate_visual_checks(test_set.sample_frames, test_set.seq, model, out_di) # Was used to generate manual visual checks.

    # Attempt the evaluator with the yolo predictor
    evaluator = Evaluator(test_set, CLASSES, yolo_predict)
    
    # Run on the first 200 samples (or remove max_samples to use all)
    results = evaluator.evaluate(max_samples=200)
    
    print("\n--- Extracted Results ---")
    for key, val in results.items():
        print(f"{key}: {val:.4f}")
