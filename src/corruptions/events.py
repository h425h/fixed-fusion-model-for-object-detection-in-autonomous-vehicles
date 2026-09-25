"""Deterministic event-camera corruptions used during evaluation only."""

from typing import Mapping, Optional, Sequence

import numpy as np


REQUIRED_EVENT_FIELDS = ("x", "y", "p")

# Fixed experiment defaults.  They are deliberately explicit so the evaluation
# protocol can be reproduced without relying on hidden/random configuration.
DEFAULT_DROPOUT_RATES = (0.6, 0.85)
DEFAULT_NOISE_DENSITIES = (0.45, 0.7)  # synthetic events / sensor pixel
DEFAULT_MISSING_FRACTIONS = (0.50, 1.00)


def _validate_events(events: Mapping[str, np.ndarray]) -> None:
    missing = [key for key in REQUIRED_EVENT_FIELDS if key not in events]
    if missing:
        raise KeyError(f"Event dictionary is missing required fields: {missing}")

    lengths = {len(np.asarray(events[key])) for key in REQUIRED_EVENT_FIELDS}
    if len(lengths) != 1:
        raise ValueError("Event x, y, and p arrays must have the same length")


def _copy_events(events: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    _validate_events(events)
    return {key: np.asarray(value).copy() for key, value in events.items()}


def _require_severity(severity: int) -> None:
    if severity not in (1, 2):
        raise ValueError(f"Severity must be 1 or 2, received {severity}")


def _resolve_rng(rng: Optional[np.random.Generator]) -> np.random.Generator:
    # Corruptions that need randomness are given a sample-specific generator by
    # ModalityCorruptor.  Keep a local fallback for direct function use.
    return rng if rng is not None else np.random.default_rng(0)


def apply_event_dropout(
    events: Mapping[str, np.ndarray],
    severity: int = 1,
    dropout_rates: Sequence[float] = DEFAULT_DROPOUT_RATES,
    rng: Optional[np.random.Generator] = None,
) -> dict[str, np.ndarray]:
    """Randomly remove events from a window.

    Severity 1 removes 25% of events; severity 2 removes 50% by default.
    The random generator is supplied by the wrapper so repeated evaluation of
    the same sample is deterministic across DataLoader worker counts.
    """
    _require_severity(severity)
    if len(dropout_rates) != 2 or not all(0.0 <= rate <= 1.0 for rate in dropout_rates):
        raise ValueError("dropout_rates must contain two values in [0, 1]")

    copied = _copy_events(events)
    n_events = len(copied["x"])
    if n_events == 0:
        return copied

    keep_probability = 1.0 - float(dropout_rates[severity - 1])
    generator = _resolve_rng(rng)
    keep_mask = generator.random(n_events) < keep_probability

    return {key: values[keep_mask] for key, values in copied.items()}


def apply_background_noise(
    events: Mapping[str, np.ndarray],
    severity: int = 1,
    noise_densities: Sequence[float] = DEFAULT_NOISE_DENSITIES,
    height: int = 480,
    width: int = 640,
    rng: Optional[np.random.Generator] = None,
) -> dict[str, np.ndarray]:
    """Inject spatially-uniform background activity into an event window.

    Noise count is based on sensor area rather than the number of real events,
    which also makes the corruption visible when a clean window is empty.
    Severity 1/2 use 0.2%/0.8% synthetic events per sensor pixel by default.
    """
    _require_severity(severity)
    if len(noise_densities) != 2 or any(density < 0.0 for density in noise_densities):
        raise ValueError("noise_densities must contain two non-negative values")
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")

    copied = _copy_events(events)
    density = float(noise_densities[severity - 1])
    noise_count = int(round(height * width * density))
    if noise_count <= 0:
        return copied

    original_t = copied.get("t")
    if original_t is not None:
        original_t = original_t.copy()

    generator = _resolve_rng(rng)
    noise_x = generator.integers(0, width, size=noise_count, dtype=np.int64)
    noise_y = generator.integers(0, height, size=noise_count, dtype=np.int64)
    # DSEC polarity is represented as 0/1 in the current loader; histogram
    # creation treats p > 0 as positive and everything else as negative.
    noise_p = generator.integers(0, 2, size=noise_count, dtype=np.uint8)

    copied["x"] = np.concatenate(
        (copied["x"], noise_x.astype(copied["x"].dtype, copy=False))
    )
    copied["y"] = np.concatenate(
        (copied["y"], noise_y.astype(copied["y"].dtype, copy=False))
    )
    copied["p"] = np.concatenate(
        (copied["p"], noise_p.astype(copied["p"].dtype, copy=False))
    )

    # Preserve optional fields (e.g. timestamps) when they exist.  Downstream
    # histogram construction only consumes x/y/p, but retaining the key keeps
    # the event dictionary structurally consistent for future temporal corruptions.
    if original_t is not None:
        if len(original_t) > 0:
            low, high = int(original_t.min()), int(original_t.max())
        else:
            low = high = 0
        noise_t = generator.integers(low, high + 1, size=noise_count, dtype=np.int64)
        copied["t"] = np.concatenate(
            (original_t, noise_t.astype(original_t.dtype, copy=False))
        )

    return copied
