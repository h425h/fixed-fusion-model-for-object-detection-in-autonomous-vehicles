"""
Loading helpers shared by calibration, the runtime gate and the visualiser.

Keeps the exact pairing convention used by src/dataset.py:
  for frame i, RGB and labels are at timestamps[i]; events span (timestamps[i-1], timestamps[i]].
So frame 0 has no event window and is never usable.
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

import cv2
import h5py
import hdf5plugin  # noqa: F401  (registers the blosc codec DSEC events use)
import numpy as np

HEIGHT, WIDTH = 480, 640


class Sequence:
    """Read-only accessor for one DSEC sequence."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.name = self.root.name
        self._h5 = None

    @cached_property
    def timestamps(self) -> np.ndarray:
        return np.genfromtxt(self.root / "images/timestamps.txt", dtype="int64")

    @cached_property
    def images(self) -> list[Path]:
        d = self.root / "images/left/distorted"
        return sorted(p for p in d.glob("*.png") if not p.name.startswith("."))

    @cached_property
    def tracks(self) -> np.ndarray:
        return np.load(self.root / "object_detections/left/tracks.npy")

    @property
    def h5(self):
        if self._h5 is None or not self._h5.id.valid:
            self._h5 = h5py.File(str(self.root / "events/left/events.h5"), "r")
        return self._h5

    @property
    def n_frames(self) -> int:
        """Usable frames: index 1 .. len(timestamps)-1 (frame 0 has no window)."""
        return min(len(self.timestamps), len(self.images))

    def load_rgb(self, idx: int) -> np.ndarray:
        """RGB uint8 (H, W, 3), converted from the loader's native BGR."""
        bgr = cv2.imread(str(self.images[idx]))
        if bgr is None:
            raise FileNotFoundError(self.images[idx])
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def events_for_frame(self, idx: int) -> dict:
        """
        Events in the causal window ending at frame `idx`:
        (timestamps[idx-1], timestamps[idx]].

        Mirrors src/dataset.py::get_events_in_timewindow, including the exact
        microsecond filter, but also returns `t` which the repo version drops.
        """
        if idx < 1:
            raise IndexError("frame 0 has no preceding window")
        t0 = int(self.timestamps[idx - 1])
        t1 = int(self.timestamps[idx])

        h5 = self.h5
        ms_to_idx = h5["ms_to_idx"]
        t_offset = int(h5["t_offset"][()]) if "t_offset" in h5 else 0
        max_ms = len(ms_to_idx) - 1

        a = min(max(0, (t0 - t_offset) // 1000), max_ms)
        b = min(max(0, (t1 - t_offset) // 1000 + 1), max_ms)
        i0, i1 = int(ms_to_idx[a]), int(ms_to_idx[b])

        ev = h5["events"]
        t = ev["t"][i0:i1].astype(np.int64) + t_offset
        keep = (t >= t0) & (t <= t1)
        return {
            "x": ev["x"][i0:i1][keep],
            "y": ev["y"][i0:i1][keep],
            "p": ev["p"][i0:i1][keep],
            "t": t[keep],
            "t0": t0,
            "t1": t1,
        }

    def boxes_for_frame(self, idx: int) -> np.ndarray:
        """Ground-truth tracks whose timestamp equals this frame's timestamp."""
        ts = self.timestamps[idx]
        lo = np.searchsorted(self.tracks["t"], ts, side="left")
        hi = np.searchsorted(self.tracks["t"], ts, side="right")
        return self.tracks[lo:hi]

    def close(self):
        if self._h5 is not None:
            try:
                self._h5.close()
            except Exception:
                pass

    def __repr__(self):
        return f"Sequence({self.name}, {self.n_frames} frames)"


def find_sequence(name: str, roots=("dsec/test", "dsec/train")) -> Sequence:
    """Locate a sequence by name across the split directories."""
    for r in roots:
        p = Path(r) / name
        if p.is_dir():
            return Sequence(p)
    raise FileNotFoundError(f"sequence {name!r} not found under {roots}")
