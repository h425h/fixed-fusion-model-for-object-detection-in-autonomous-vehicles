from pathlib import Path
from functools import cached_property
from bisect import bisect_right
import numpy as np
import h5py
import hdf5plugin
import cv2
import torch
from torch.utils.data import Dataset

from gating import INDICATOR_NAMES, gate_sample

CLASS_NAMES = [
    "pedestrian",
    "rider",
    "car",
    "bus",
    "truck",
    "bicycle",
    "motorcycle",
    "train",
]
NUM_CLASSES = len(CLASS_NAMES)
MIN_BOX_DIAGONAL_PX = 15  # boxes smaller than this (post-clipping) are dropped


class DSECSequence:
    def __init__(self, sequence_path: Path):
        self.path = sequence_path
        self.name = sequence_path.name

        self.images_dir = self.path / "images/left/distorted"
        self.images_timestamps_file = self.path / "images/timestamps.txt"
        self.events_file = self.path / "events/left/events.h5"
        self.tracks_file = self.path / "object_detections/left/tracks.npy"
        self._events_h5 = None

    @cached_property
    def images(self):
        return sorted(
            p for p in self.images_dir.glob("*.png") if not p.name.startswith(".")
        )

    @cached_property
    def timestamps(self):
        return np.genfromtxt(self.images_timestamps_file, dtype="int64")

    @cached_property
    def tracks(self):
        return np.load(self.tracks_file)

    @property
    def events_h5(self):
        if self._events_h5 is None or not self._events_h5.id.valid:
            self._events_h5 = h5py.File(str(self.events_file), "r")
        return self._events_h5

    def get_events_in_timewindow(self, t_min_us, t_max_us):
        h5f = self.events_h5
        ms_to_idx = h5f["ms_to_idx"]
        t_offset = int(h5f["t_offset"][()]) if "t_offset" in h5f else 0
        max_ms = len(ms_to_idx) - 1

        # convert global timestamps (us) -> relative dataset timestamps (ms)
        t_start_ms = (t_min_us - t_offset) // 1000
        t_end_ms = (t_max_us - t_offset) // 1000

        # clamp bounds safely
        idx_start = min(max(0, int(t_start_ms)), max_ms)
        idx_end = min(max(0, int(t_end_ms) + 1), max_ms)

        ev_start_idx = int(ms_to_idx[idx_start])
        ev_end_idx = int(ms_to_idx[idx_end])

        events = h5f["events"]
        xs = events["x"][ev_start_idx:ev_end_idx]
        ys = events["y"][ev_start_idx:ev_end_idx]
        ps = events["p"][ev_start_idx:ev_end_idx]
        ts = events["t"][ev_start_idx:ev_end_idx].astype(np.int64) + t_offset

        # exact microsecond filtering
        exact_mask = (ts >= t_min_us) & (ts <= t_max_us)
        return {
            "x": xs[exact_mask],
            "y": ys[exact_mask],
            "p": ps[exact_mask],
            "t": ts[exact_mask],
        }

    @cached_property
    def frame_to_track_slices(self):
        """
        returns an (N x 2) matrix where each row i gives the [start, end] index
        range of bounding boxes corresponding to frame i.
        same as https://github.com/uzh-rpg/dsec-det/blob/master/src/dsec_det/preprocessing.py#L4
        """
        start_idxs = np.searchsorted(self.tracks["t"], self.timestamps, side="left")
        end_idxs = np.searchsorted(self.tracks["t"], self.timestamps, side="right")

        return np.column_stack([start_idxs, end_idxs]).astype(np.uint64)

    def __len__(self):
        return len(self.timestamps) - 1

    def __del__(self) -> None:
        if self._events_h5 is not None:
            try:
                self._events_h5.close()
            except Exception:
                pass


class DSECDetection(Dataset):
    def __init__(self, data_dir: str, split: str = "train", corruptor=None):
        super().__init__()
        self.corruptor = corruptor
        assert split in ["train", "val", "test"]
        self.data_dir = Path(data_dir) / split

        if not self.data_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {self.data_dir}")

        sequence_dirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
        self.sequences = sorted(
            [DSECSequence(d) for d in sequence_dirs],
            key=lambda seq: seq.timestamps[0],
        )
        self.seq_lens = [len(seq) for seq in self.sequences]
        self.cumulative_lens = np.cumsum(self.seq_lens).tolist()

    def __len__(self):
        return sum(self.seq_lens)

    def __getitem__(self, idx):
        sequence, frame_idx = self._locate_sample(idx)

        frame0, frame1 = frame_idx, frame_idx + 1
        target_frame = frame1  # front sync

        image_path = sequence.images[target_frame]
        image = cv2.imread(str(image_path))

        t0, t1 = sequence.timestamps[[frame0, frame1]]
        events = sequence.get_events_in_timewindow(t0, t1)

        idx0, idx1 = sequence.frame_to_track_slices[target_frame]
        tracks = sequence.tracks[idx0:idx1]

        output = {
            "image": image,
            "events": events,
            "tracks": tracks,
            "timestamp": sequence.timestamps[target_frame],
            "name": sequence.name,
        }

        if self.corruptor is not None:
            output = self.corruptor(output, sample_index=idx)

        return output

    def _locate_sample(self, global_idx):
        if not (0 <= global_idx < len(self)):
            raise IndexError(f"Index {global_idx} out of range (0..{len(self) - 1})")

        seq_idx = bisect_right(self.cumulative_lens, global_idx)
        prev_count = self.cumulative_lens[seq_idx - 1] if seq_idx > 0 else 0
        local_idx = global_idx - prev_count
        return self.sequences[seq_idx], local_idx


def build_event_histogram(events, height=480, width=640):
    xs = events["x"]
    ys = events["y"]
    ps = events["p"]

    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    xs, ys, ps = xs[valid].astype(np.int64), ys[valid].astype(np.int64), ps[valid]

    # channel 0 is positive
    channel = (~(ps > 0)).astype(np.int64)
    flat_idx = (channel * height + ys) * width + xs

    counts = np.bincount(flat_idx, minlength=2 * height * width).astype(np.float32)
    hist = torch.from_numpy(counts.reshape(2, height, width))

    hist = torch.log1p(hist)
    scale = hist.amax(dim=(1, 2), keepdim=True)
    hist = hist / (scale + 1e-6)

    return hist


def collate_fn(batch, gate=None):
    """Collate a batch. Pass a GateConfig as `gate` to also emit blend weights."""
    batch_rgbs = []
    batch_events = []
    batch_boxes = []
    batch_alphas = []
    batch_indicators = []
    img_h, img_w = batch[0]["image"].shape[:2]

    for i, sample in enumerate(batch):
        # Read the frame and the raw window before the histogram normalises them.
        if gate is not None:
            alpha, indicators = gate_sample(sample["image"], sample["events"], gate)
            batch_alphas.append(alpha)
            batch_indicators.append([indicators[name] for name in INDICATOR_NAMES])

        # process RGB images
        img = sample["image"]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        batch_rgbs.append(img_tensor)

        # process events
        hist = build_event_histogram(sample["events"])
        batch_events.append(hist)

        # process bounding boxes
        tracks = sample["tracks"]
        cls_ids = tracks["class_id"].astype(np.float32)
        x = tracks["x"].astype(np.float32)
        y = tracks["y"].astype(np.float32)
        w = tracks["w"].astype(np.float32)
        h = tracks["h"].astype(np.float32)

        # clip box extents to the image bounds
        x1 = np.clip(x, 0.0, img_w)
        y1 = np.clip(y, 0.0, img_h)
        x2 = np.clip(x + w, 0.0, img_w)
        y2 = np.clip(y + h, 0.0, img_h)
        w_clipped = x2 - x1
        h_clipped = y2 - y1

        # convert boxes to required format for model
        xnorm = (x1 + w_clipped / 2.0) / img_w
        ynorm = (y1 + h_clipped / 2.0) / img_h
        wnorm = w_clipped / img_w
        hnorm = h_clipped / img_h

        diagonal = np.sqrt(w_clipped**2 + h_clipped**2)
        valid_boxes = (
            (w_clipped > 0) & (h_clipped > 0) & (diagonal >= MIN_BOX_DIAGONAL_PX)
        )

        batch_idxs = np.full_like(cls_ids[valid_boxes], i)
        box_matrix = np.column_stack(
            [
                batch_idxs,
                cls_ids[valid_boxes],
                xnorm[valid_boxes],
                ynorm[valid_boxes],
                wnorm[valid_boxes],
                hnorm[valid_boxes],
            ]
        )
        batch_boxes.append(torch.from_numpy(box_matrix))

    batch_rgbs = torch.stack(batch_rgbs, dim=0)
    batch_events = torch.stack(batch_events, dim=0)
    batch_boxes = torch.cat(batch_boxes, dim=0)

    collated = {
        "rgb": batch_rgbs,
        "event": batch_events,
        "target": batch_boxes,
        # Frame identity, so saved predictions can be matched back to the dataset.
        "sequence": [sample["name"] for sample in batch],
        "timestamp": [int(sample["timestamp"]) for sample in batch],
    }

    if gate is not None:
        collated["alpha"] = torch.tensor(batch_alphas, dtype=torch.float32)
        collated["indicators"] = torch.tensor(batch_indicators, dtype=torch.float32)

    return collated
