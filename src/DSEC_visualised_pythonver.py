"""
Updated DSEC dataset handling, assembled from DSEC_but_better.ipynb (cells 1-3, 8).
This is the notebook's DSECSequence/DSECDetection + event-tensor generation,
exported as a plain importable module, with the CLASSES constant restored
(present in the old DSEC_visualised_pythonver.py but missing from the notebook).

Confirmed class order (official DSEC-Detection page):
pedestrian, rider, car, bus, truck, bicycle, motorcycle, train
"""

CLASSES = ('pedestrian', 'rider', 'car', 'bus', 'truck', 'bicycle', 'motorcycle', 'train')

from pathlib import Path
from functools import cached_property
from bisect import bisect_right
import cv2
import yaml
import h5py
import hdf5plugin
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset

class DSECSequence:
    def __init__(self, sequence_path: Path):
        self.path = sequence_path
        self.name = sequence_path.name

        self.images_dir = self.path / "images/left/distorted"
        self.images_timestamps_file = self.path / "images/timestamps.txt"
        self.events_file = self.path / "events/left/events.h5"
        self.tracks_file = self.path / "object_detections/left/tracks.npy"
        self.rectify_map_file = self.path / "events/left/rectify_map.h5"
        self.cam_to_cam_file = self.path / "calibration/cam_to_cam.yaml"

        self._events_h5 = None

    @cached_property
    def images(self):
        return sorted(list(self.images_dir.glob("*.png")))

    @cached_property
    def timestamps(self):
        return np.genfromtxt(self.images_timestamps_file, dtype="int64")

    @cached_property
    def tracks(self):
        return np.load(self.tracks_file)

    @cached_property
    def mapping(self):
        with self.cam_to_cam_file.open() as fh:
            calibration = yaml.load(fh, Loader=yaml.UnsafeLoader)

        with h5py.File(self.rectify_map_file) as fh:
            mapping = fh["rectify_map"][()]

        def conf_to_K(conf):
            K = np.eye(3)
            K[[0, 1, 0, 1], [0, 1, 2, 2]] = conf
            return K

        K_r0 = conf_to_K(calibration['intrinsics']['camRect0']['camera_matrix'])
        K_r1 = conf_to_K(calibration['intrinsics']['camRect1']['camera_matrix'])

        R_r0_0 = np.array(calibration['extrinsics']['R_rect0'])
        R_r1_1 = np.array(calibration['extrinsics']['R_rect1'])
        R_1_0 = np.array(calibration['extrinsics']['T_10'])[:3, :3]

        # read from right to left:
        # rect. cam. 1 -> norm. rect. cam. 1 -> norm. cam. 1 -> norm. cam. 0 -> norm. rect. cam. 0 -> rect. cam. 0
        P_r0_r1 = K_r0 @ R_r0_0 @ R_1_0.T @ R_r1_1.T @ np.linalg.inv(K_r1)

        H, W = mapping.shape[:2]
        coords_hom = np.concatenate((mapping, np.ones((H, W, 1))), axis=-1)
        mapping = (np.linalg.inv(P_r0_r1) @ coords_hom[..., None]).squeeze()
        mapping = mapping[...,:2] / mapping[..., -1:]
        mapping = mapping.astype('float32')

        return mapping

    def remap(self, rectified_img):
        distorted_img = cv2.remap(rectified_img, self.mapping, None, interpolation=cv2.INTER_CUBIC)
        return distorted_img

    @property
    def events_h5(self):
        if self._events_h5 is None:
            self._events_h5 = h5py.File(str(self.events_file), "r")
        return self._events_h5

    def get_events_in_timewindow(self, t_min_us, t_max_us):
        """Return only the raw events whose timestamps are in [t_min_us, t_max_us]."""
        if t_max_us < t_min_us:
            raise ValueError("maximum timestamp must be greater than or equal to the minimum")

        h5f = self.events_h5
        ms_to_idx = h5f["ms_to_idx"]
        t_offset = int(h5f["t_offset"][()]) if "t_offset" in h5f else 0
        max_ms = len(ms_to_idx) - 1

        # convert global timestamps (us) to relative dataset timestamps (ms)
        t_start_ms = (t_min_us - t_offset) // 1000
        # Read the full final millisecond, then apply an exact microsecond mask.
        t_end_ms = (t_max_us - t_offset) // 1000 + 1

        # clamp bounds safely
        idx_start = min(max(0, int(t_start_ms)), max_ms)
        idx_end = min(max(0, int(t_end_ms)), max_ms)

        ev_start_idx = int(ms_to_idx[idx_start])
        ev_end_idx = int(ms_to_idx[idx_end])

        events = h5f["events"]
        timestamps = events["t"][ev_start_idx:ev_end_idx].astype(np.int64) + t_offset
        in_window = (timestamps >= t_min_us) & (timestamps <= t_max_us)
        return {
            "x": events["x"][ev_start_idx:ev_end_idx][in_window],
            "y": events["y"][ev_start_idx:ev_end_idx][in_window],
            "p": events["p"][ev_start_idx:ev_end_idx][in_window],
            "t": timestamps[in_window],
        }

    def get_events_in_window(self, t_end_us, delta_us):
        """Return raw events from the causal window [T - delta, T]."""
        if delta_us <= 0:
            raise ValueError("delta must be positive")
        return self.get_events_in_timewindow(t_end_us - delta_us, t_end_us)

    @cached_property
    def frame_to_track_slices(self):
        """
        Returns an (N x 2) matrix where each row i gives the [start, end] index range of bounding boxes corresponding to frame i.
        same as https://github.com/uzh-rpg/dsec-det/blob/master/src/dsec_det/preprocessing.py#L4
        """
        start_idxs = np.searchsorted(self.tracks["t"], self.timestamps, side="left")
        end_idxs = np.searchsorted(self.tracks["t"], self.timestamps, side="right")

        return np.column_stack([start_idxs, end_idxs]).astype(np.uint64)

    @property
    def first_timestamp(self):
        return self.timestamps[0]

    def __len__(self):
        return len(self.timestamps) - 1

    def __del__(self) -> None:
        if self._events_h5 is not None:
            try:
                self._events_h5.close()
            except Exception:
                pass


class DSECDetection(Dataset):
    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        event_delta_us: int = 50_000,
        normalize_events: bool = True,
    ):
        super().__init__()
        assert split in ["train", "test"]
        if event_delta_us <= 0:
            raise ValueError("event_delta_us must be positive")
        self.event_delta_us = event_delta_us
        self.normalize_events = normalize_events
        self.data_dir = Path(data_dir) / split

        if not self.data_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {self.data_dir}")

        # This project stores one sequence directly in data/<split>.
        # A full DSEC download instead stores sequences one level below it.
        sequence_marker = Path("images/timestamps.txt")
        if (self.data_dir / sequence_marker).is_file():
            sequence_dirs = [self.data_dir]
        else:
            sequence_dirs = sorted(
                d for d in self.data_dir.iterdir()
                if d.is_dir() and (d / sequence_marker).is_file()
            )

        if not sequence_dirs:
            raise FileNotFoundError(
                f"No DSEC sequence found in {self.data_dir}. Expected "
                "images/timestamps.txt either there or in a child directory."
            )
        self.sequences = sorted(
            [DSECSequence(d) for d in sequence_dirs],
            key=lambda seq: seq.first_timestamp,
        )
        self.seq_lens = [len(seq) for seq in self.sequences]
        self.cumulative_lens = np.cumsum(self.seq_lens).tolist()

    def __len__(self):
        return sum(self.seq_lens)

    def _locate_sample(self, global_idx):
        if not (0 <= global_idx < len(self)):
            raise IndexError(f"Index {global_idx} out of range (0..{len(self) - 1})")

        seq_idx = bisect_right(self.cumulative_lens, global_idx)
        prev_count = self.cumulative_lens[seq_idx - 1] if seq_idx > 0 else 0
        local_idx = global_idx - prev_count
        return self.sequences[seq_idx], local_idx

    def __getitem__(self, idx):
        sequence, frame_idx = self._locate_sample(idx)

        frame0, frame1 = frame_idx, frame_idx + 1
        target_frame = frame1 # front sync

        image_path = sequence.images[target_frame]
        image = cv2.imread(str(image_path))

        t_end = int(sequence.timestamps[target_frame])
        events = sequence.get_events_in_window(t_end, self.event_delta_us)
        event_tensor = events_to_polarity_tensor(events, normalize=self.normalize_events)

        idx0, idx1 = sequence.frame_to_track_slices[target_frame]
        tracks = sequence.tracks[idx0:idx1]

        # This local dataset contains distorted images only; they already align
        # with the event-camera coordinate system.
        image1 = image.copy()


        output = {
            "image": image,
            "image1": image1,
            "events": events,
            "event_tensor": event_tensor,
            "tracks": tracks,
            "timestamp": sequence.timestamps[target_frame],
            "name": sequence.name,
        }

        # TODO: add debug visualization

        return output

def events_to_polarity_tensor(
    events,
    normalize=True,
):
    """Convert raw DSEC events into [positive, negative] event-count channels.

    Events outside the sensor bounds are ignored.  The returned float32 tensor
    has native DSEC shape [2, 480, 640] and channel order [positive,
    negative].  With ``normalize=True``, log-counts are scaled independently
    per channel to [0, 1]; an empty channel remains all zero.
    """
    height, width = 480, 640
    x = torch.as_tensor(events["x"], dtype=torch.long)
    y = torch.as_tensor(events["y"], dtype=torch.long)
    polarity = torch.as_tensor(events["p"])

    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y, polarity = x[valid], y[valid], polarity[valid]

    counts = torch.zeros((2, height, width), dtype=torch.float32)
    if x.numel():
        channel = (polarity <= 0).to(torch.long)  # positive=0, negative=1
        flat_index = channel * (height * width) + y * width + x
        counts = torch.bincount(flat_index, minlength=2 * height * width)
        counts = counts.reshape(2, height, width).to(torch.float32)

    if normalize:
        counts = torch.log1p(counts)
        scale = counts.amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        counts = counts / scale

    return counts


def save_event_tensor(event_tensor, output_path):
    """Save one model-ready event tensor with torch.save."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(event_tensor.cpu(), output_path)


def _to_cpu(value):
    """Detach tensors recursively so saved artifacts do not retain a GPU graph."""
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_to_cpu(item) for item in value)
    return value


def save_model_artifact(sample, output_path, model_output=None):
    """Save a model input sample and, optionally, its model output.

    ``model_output`` may be a tensor, dictionary, list, or tuple.  Tensors are
    detached and moved to CPU before saving, so the artifact is portable and
    does not retain the model's computation graph.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "event_tensor": _to_cpu(sample["event_tensor"]),
        "timestamp": int(sample["timestamp"]),
        "sequence": sample["name"],
    }
    if model_output is not None:
        artifact["model_output"] = _to_cpu(model_output)
    torch.save(artifact, output_path)


def dsec_event_collate(batch):
    """Stack fixed-size event tensors while leaving variable-length fields as lists."""
    return {
        "event_tensor": torch.stack([item["event_tensor"] for item in batch]),
        "timestamp": torch.as_tensor([item["timestamp"] for item in batch], dtype=torch.int64),
        "tracks": [item["tracks"] for item in batch],
        "events": [item["events"] for item in batch],
        "name": [item["name"] for item in batch],
    }
