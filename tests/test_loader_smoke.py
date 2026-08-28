"""Loader smoke test.

Skips cleanly when the heavy deps or the local DSEC data are missing, so
teammates and CI without the ~450 GB dataset can still run `pytest`.

Point it at data with either:
  * a `dsec/` folder in the repo root, or
  * the DSEC_DIR environment variable.
"""
import os
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("h5py")
pytest.importorskip("hdf5plugin")
pytest.importorskip("cv2")


def _find_data_dir():
    candidates = [os.environ.get("DSEC_DIR"), "dsec", "data", "datasets"]
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        if (p / "train").is_dir() or (p / "images" / "timestamps.txt").is_file():
            return p
    return None


DATA_DIR = _find_data_dir()
needs_data = pytest.mark.skipif(DATA_DIR is None, reason="no local DSEC data found")


@needs_data
def test_first_sample_shapes_align():
    from src.dataset import DSECDetection

    ds = DSECDetection(data_dir=str(DATA_DIR), split="train")
    assert len(ds) > 0

    sample = ds[0]
    for key in ("image", "events", "tracks", "timestamp", "name"):
        assert key in sample, f"missing key: {key}"

    h, w = sample["image"].shape[:2]
    assert (w, h) == (640, 480), f"expected 640x480 distorted image, got {w}x{h}"

    ev = sample["events"]
    n = len(ev["x"])
    assert len(ev["y"]) == n == len(ev["p"]) == len(ev["t"])
