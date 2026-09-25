"""Unified, deterministic modality corruption wrapper."""

from __future__ import annotations

import hashlib
from typing import Callable, Optional

import cv2
import numpy as np

from .events import apply_background_noise, apply_event_dropout
from .rgb import apply_gamma_darkening, apply_overexposure


RGB_CORRUPTIONS = {
    "gamma_darkening": apply_gamma_darkening,
    "overexposure": apply_overexposure,
}

EVENT_CORRUPTIONS = {
    "event_dropout": apply_event_dropout,
    "background_noise": apply_background_noise,
}

# Historical experiment configs used these shorter names.  Keep them as
# aliases while canonicalising them so the alias choice never changes the RNG.
CORRUPTION_ALIASES = {
    "rgb_gamma": "gamma_darkening",
    "rgb_exposure": "overexposure",
    "event_noise": "background_noise",
}


class ModalityCorruptor:
    """Apply exactly one corruption to exactly one modality.

    This object is intentionally a sample transform rather than a global RNG
    controller.  Every sample gets an independent, stable seed derived from:
    base seed + sample identity + selected corruption + severity.
    Consequently the degraded sample is identical across model evaluations,
    DataLoader worker counts, and process order.
    """

    def __init__(
        self,
        modality: str,
        corruption: str,
        severity: int = 1,
        seed: int = 3888,
    ) -> None:
        if modality not in ("rgb", "event"):
            raise ValueError("modality must be 'rgb' or 'event'")
        corruption = CORRUPTION_ALIASES.get(corruption, corruption)
        valid = RGB_CORRUPTIONS if modality == "rgb" else EVENT_CORRUPTIONS
        if corruption not in valid:
            aliases = [
                alias for alias, target in CORRUPTION_ALIASES.items() if target in valid
            ]
            available = sorted([*valid.keys(), *aliases])
            raise ValueError(
                f"Invalid corruption {corruption!r} for {modality}. "
                f"Available: {available}"
            )
        if severity not in (1, 2):
            raise ValueError(f"Severity must be 1 or 2, received {severity}")

        self.modality = modality
        self.corruption = corruption
        self.severity = severity
        self.seed = int(seed)
        self._function: Callable = valid[corruption]

    def __repr__(self) -> str:
        return (
            f"ModalityCorruptor(modality={self.modality!r}, "
            f"corruption={self.corruption!r}, severity={self.severity}, seed={self.seed})"
        )

    def _sample_seed(self, sample: dict, sample_index: Optional[int]) -> int:
        name = sample.get("name", "unknown")
        timestamp = sample.get("timestamp", "unknown")
        if name != "unknown" or timestamp != "unknown":
            sample_id = f"{name}|{timestamp}"
        else:
            sample_id = (
                "index-none" if sample_index is None else f"index-{int(sample_index)}"
            )
        payload = (
            f"{self.seed}|{self.modality}|{self.corruption}|{self.severity}|{sample_id}"
        ).encode("utf-8")
        digest = hashlib.sha256(payload).digest()
        return int.from_bytes(digest[:8], byteorder="little", signed=False)

    def __call__(self, sample: dict, sample_index: Optional[int] = None) -> dict:
        output = dict(sample)
        rng = np.random.default_rng(self._sample_seed(sample, sample_index))

        if self.modality == "rgb":
            output["image"] = self._corrupt_rgb(sample["image"])
        else:
            kwargs = {"severity": self.severity, "rng": rng}
            if self.corruption == "background_noise":
                image = sample.get("image")
                if image is not None:
                    height, width = image.shape[:2]
                    kwargs.update(height=height, width=width)
            output["events"] = self._function(sample["events"], **kwargs)

        return output

    def _corrupt_rgb(self, image: np.ndarray) -> np.ndarray:
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise TypeError("RGB corruption expects an HxWx3 NumPy image")

        if np.issubdtype(image.dtype, np.integer):
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            corrupted = self._function(rgb, severity=self.severity)
            rgb_u8 = np.rint(np.clip(corrupted, 0.0, 1.0) * 255.0).astype(np.uint8)
            return cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)

        # Support float images already normalised to [0, 1], while keeping the
        # original layout/range expected by the RGB corruption functions.
        rgb = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_BGR2RGB)
        corrupted = self._function(rgb, severity=self.severity)
        return cv2.cvtColor(
            corrupted.astype(image.dtype, copy=False), cv2.COLOR_RGB2BGR
        )
