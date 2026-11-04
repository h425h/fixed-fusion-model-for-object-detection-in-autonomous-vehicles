"""Unit tests for the evaluation hook and the per-run output files."""

import csv
import gzip
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dataset import NUM_CLASSES, collate_fn  # noqa: E402
from corruptions import ModalityCorruptor  # noqa: E402
from gating import INDICATOR_NAMES, GateConfig  # noqa: E402
from metrics import evaluate  # noqa: E402

from evaluate_robustness import evaluate_and_write, run_dir, save_run  # noqa: E402

DEVICE = torch.device("cpu")
TEST_GATE = GateConfig(calibrated=True, calibration_note="test fixture")


def make_sample(name, timestamp):
    rng = np.random.default_rng(timestamp)
    return {
        "image": rng.integers(0, 255, (480, 640, 3), dtype=np.uint8),
        "events": {
            "x": rng.integers(0, 640, 200),
            "y": rng.integers(0, 480, 200),
            "p": rng.integers(0, 2, 200),
        },
        "tracks": {
            "class_id": np.array([0.0, 1.0]),
            "x": np.array([100.0, 300.0]),
            "y": np.array([100.0, 200.0]),
            "w": np.array([50.0, 60.0]),
            "h": np.array([50.0, 60.0]),
        },
        "timestamp": np.int64(timestamp),
        "name": name,
    }


class StubDetector(torch.nn.Module):
    """Emits two boxes per image, nearly on the two targets in make_sample.

    The fractional offsets keep the saved coordinates off any round decimal, so a
    loss of precision in the output files is visible.
    """

    def forward(self, imgs):
        batch = imgs[0] if isinstance(imgs, tuple) else imgs
        out = torch.zeros(batch.shape[0], 4 + NUM_CLASSES, 2)
        out[:, :4, 0] = torch.tensor([125.37, 125.73, 50.0, 50.0])
        out[:, :4, 1] = torch.tensor([330.41, 230.29, 60.0, 60.0])
        out[:, 4, 0] = 0.9
        out[:, 5, 1] = 0.8
        return out


def build_loader(frames, gate=None):
    samples = [make_sample(name, ts) for name, ts in frames]
    return [
        collate_fn(samples[:2], gate=gate),
        collate_fn(samples[2:], gate=gate),
    ]


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def fake_args(tmp_path, **overrides):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"stand-in for a trained checkpoint")
    args = {
        "model": "yolo26s",
        "modality": "fusion",
        "split": "val",
        "corruption": "gamma_darkening",
        "severity": 2,
        "metric": "map50",
        "checkpoint": str(checkpoint),
        "data_dir": "/data/dsec",
        "seed": 3888,
    }
    return Namespace(**{**args, **overrides})


FRAMES = [("zurich_a", 11), ("zurich_b", 22), ("zurich_c", 33), ("zurich_d", 44)]


def test_collate_includes_frame_identity():
    batch = collate_fn([make_sample("zurich_a", 11), make_sample("zurich_b", 22)])

    assert batch["sequence"] == ["zurich_a", "zurich_b"]
    assert batch["timestamp"] == [11, 22]
    assert all(isinstance(value, int) for value in batch["timestamp"])


def test_frame_identity_survives_corruption():
    corruptor = ModalityCorruptor(
        modality="rgb", corruption="gamma_darkening", severity=2, seed=3888
    )
    corrupted = corruptor(make_sample("zurich_a", 11), sample_index=0)

    batch = collate_fn([corrupted])

    assert batch["sequence"] == ["zurich_a"]
    assert batch["timestamp"] == [11]


def test_hook_fires_once_per_batch_with_the_first_frame_index():
    calls = []

    evaluate(
        StubDetector(),
        build_loader(FRAMES),
        DEVICE,
        "rgb",
        on_batch=lambda batch, dets, first: calls.append((first, len(dets))),
    )

    assert calls == [(0, 2), (2, 2)]


def test_metrics_are_unchanged_by_the_hook():
    loader = build_loader(FRAMES)

    plain = evaluate(StubDetector(), loader, DEVICE, "rgb")
    hooked = evaluate(StubDetector(), loader, DEVICE, "rgb", on_batch=lambda *_: None)

    assert plain == hooked
    assert plain["map50"] > 0  # a run that detects nothing would pass trivially


def test_saved_predictions_match_the_detections_exactly(tmp_path):
    seen = []
    evaluate(
        StubDetector(),
        build_loader(FRAMES),
        DEVICE,
        "fusion",
        on_batch=lambda batch, dets, first: seen.extend(
            row for det in dets for row in det.tolist()
        ),
    )

    out_dir = tmp_path / "run"
    evaluate_and_write(
        StubDetector(), build_loader(FRAMES), DEVICE, "fusion", out_dir, 2
    )
    saved = read_rows(out_dir / "predictions.csv.gz")

    assert len(saved) == len(seen)
    for row, (x1, y1, x2, y2, conf, cls) in zip(saved, seen):
        # Coordinates must round-trip at the float32 precision scoring uses; coarser
        # ones shift IoU enough to move mAP50-95 by about 0.001.
        for key, original in (("x1", x1), ("y1", y1), ("x2", x2), ("y2", y2)):
            assert np.float32(row[key]) == np.float32(original), (key, row[key])
        assert row["conf"] == f"{conf:.5f}"
        assert row["cls"] == str(int(cls))


def test_frame_identity_reaches_every_output_file(tmp_path):
    out_dir = tmp_path / "run"
    evaluate_and_write(
        StubDetector(),
        build_loader(FRAMES, gate=TEST_GATE),
        DEVICE,
        "fusion",
        out_dir,
        2,
    )

    expected = [(index, name, ts) for index, (name, ts) in enumerate(FRAMES)]
    for filename in ("predictions.csv.gz", "targets.csv.gz", "gate_log.csv"):
        rows = read_rows(out_dir / filename)
        identity = sorted(
            {(int(r["frame"]), r["sequence"], int(r["timestamp"])) for r in rows}
        )
        assert identity == expected, filename


def test_gate_log_holds_every_indicator_and_only_when_gated(tmp_path):
    gated = tmp_path / "gated"
    evaluate_and_write(
        StubDetector(),
        build_loader(FRAMES, gate=TEST_GATE),
        DEVICE,
        "fusion",
        gated,
        2,
    )
    rows = read_rows(gated / "gate_log.csv")

    assert len(rows) == len(FRAMES)
    assert set(INDICATOR_NAMES) <= set(rows[0])
    assert all(row["severity"] == "2" for row in rows)
    assert all(0.0 <= float(row["alpha"]) <= 1.0 for row in rows)

    plain = tmp_path / "plain"
    evaluate_and_write(StubDetector(), build_loader(FRAMES), DEVICE, "rgb", plain, "")

    assert not (plain / "gate_log.csv").exists()


def test_saved_metrics_round_trip_every_value(tmp_path):
    out_dir = tmp_path / "run"
    metrics = evaluate_and_write(
        StubDetector(), build_loader(FRAMES), DEVICE, "rgb", out_dir, ""
    )

    save_run(out_dir, fake_args(tmp_path), None, "deadbeef", metrics, metrics, 0.25)
    saved = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))

    assert saved["clean"] == saved["degraded"] == metrics
    assert saved["drop"] == 0.25
    assert saved["metric"] == "map50"
    assert (
        json.loads((out_dir / "config.json").read_text(encoding="utf-8"))["gate"]
        is None
    )


def test_run_dir_separates_conditions_and_checkpoints(tmp_path):
    args = fake_args(tmp_path)

    clean = run_dir(args, "aaaaaaaa11", "clean")
    darkened = run_dir(args, "aaaaaaaa11", "gamma_darkening")
    other_checkpoint = run_dir(args, "bbbbbbbb22", "gamma_darkening")

    assert clean.name == "yolo26s_fusion_val_clean_aaaaaaa"
    assert darkened.name == "yolo26s_fusion_val_gamma_darkening_s2_aaaaaaa"
    assert other_checkpoint != darkened
