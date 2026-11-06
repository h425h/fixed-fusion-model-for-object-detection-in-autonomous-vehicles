"""
The four reliability measurements.

Each function is pure NumPy, deterministic, and depends only on its arguments.
Nothing here imports torch or sklearn — these run at inference time inside the
runtime gate as well as offline during calibration.

Two measure RGB quality (higher c = worse, higher g = better) and two measure
event-stream quality (higher d = better, higher f = better).

Image convention: all functions take RGB uint8 arrays shaped (H, W, 3) with
values 0-255. The repo's loader returns BGR from cv2.imread, so callers must
convert first (see gate.io.load_rgb).
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

# Default thresholds. Exposed as arguments, never hard-coded inside the formulas,
# and written into gate_params.json so a frozen gate records what it used.
LUMA_LOW = 10
LUMA_HIGH = 245
P_LOW = 10
P_HIGH = 90


def to_luma(rgb: np.ndarray) -> np.ndarray:
    """
    ITU-R BT.601 luma on the 0-255 scale, rounded to integer.

        Y = 0.299 R + 0.587 G + 0.114 B

    Args:
        rgb: (H, W, 3) uint8, RGB channel order, 0-255.

    Returns:
        (H, W) uint8 array of Y.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) RGB array, got shape {rgb.shape}")
    r = rgb[:, :, 0].astype(np.float64)
    g = rgb[:, :, 1].astype(np.float64)
    b = rgb[:, :, 2].astype(np.float64)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    # np.rint is banker's rounding but deterministic; clip guards float drift at the ends.
    return np.clip(np.rint(y), 0, 255).astype(np.uint8)


def clipped_fraction(
    rgb: np.ndarray, luma_low: int = LUMA_LOW, luma_high: int = LUMA_HIGH
) -> float:
    """
    Metric c — fraction of pixels crushed to black or blown out to white.
    Higher = worse RGB.

        c = ( count(Y <= luma_low) + count(Y >= luma_high) ) / N

    N is the pixel count, taken from the array shape.

    Args:
        rgb: (H, W, 3) uint8 RGB.
        luma_low: dark-clip threshold, inclusive.
        luma_high: bright-clip threshold, inclusive.

    Returns:
        c in [0, 1].
    """
    y = to_luma(rgb)
    n = y.size
    n_clipped = int(np.count_nonzero(y <= luma_low) + np.count_nonzero(y >= luma_high))
    return n_clipped / n


def contrast_range(
    rgb: np.ndarray, p_low: int = P_LOW, p_high: int = P_HIGH
) -> float:
    """
    Metric g — spread between the 10th and 90th percentile of brightness.
    Higher = better RGB.

        build 256-bin histogram of Y
        walk its cumulative sum to find the p_low-th and p_high-th percentile bins
        g = p90_bin - p10_bin

    Percentile bins are found by cumulative count, not by sorting pixels, so cost
    is O(N) with a 256-entry table rather than O(N log N).

    The percentile bin is the first bin whose cumulative count reaches
    ceil(p/100 * N) — i.e. the lower-bound / "inverted CDF" convention. This is a
    grey level, an integer in 0-255, so g is an integer-valued float in 0-255.

    Args:
        rgb: (H, W, 3) uint8 RGB.
        p_low: lower percentile (default 10).
        p_high: upper percentile (default 90).

    Returns:
        g in [0, 255], units of grey levels.
    """
    y = to_luma(rgb)
    n = y.size
    hist = np.bincount(y.ravel(), minlength=256)
    cdf = np.cumsum(hist)

    # first bin where cumulative count >= the target rank
    lo_rank = int(np.ceil(p_low / 100.0 * n))
    hi_rank = int(np.ceil(p_high / 100.0 * n))
    lo_rank = max(lo_rank, 1)
    hi_rank = max(hi_rank, 1)

    bin_lo = int(np.searchsorted(cdf, lo_rank, side="left"))
    bin_hi = int(np.searchsorted(cdf, hi_rank, side="left"))
    return float(bin_hi - bin_lo)


def event_density(
    events: Mapping[str, np.ndarray], height: int, width: int
) -> tuple[float, int]:
    """
    Metric d — events per pixel over the frame's causal window.
    Higher = better event signal.

        d = (number of events in the window) / N

    All events are counted regardless of polarity. Events outside the sensor
    bounds are discarded first (defensive; DSEC should not contain any).

    Args:
        events: mapping with "x" and "y" arrays (and optionally "p").
        height, width: sensor dimensions, used for N and bounds checking.

    Returns:
        (d, n_events) where d is events/pixel and n_events is the raw count.
    """
    n = height * width
    x = np.asarray(events["x"])
    y = np.asarray(events["y"])
    if x.size == 0:
        return 0.0, 0
    in_bounds = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    n_events = int(np.count_nonzero(in_bounds))
    return n_events / n, n_events


def fired_map(
    events: Mapping[str, np.ndarray], height: int, width: int
) -> np.ndarray:
    """
    Binary map: 1 where a pixel produced at least one event in the window.

    Args:
        events: mapping with "x" and "y" arrays.
        height, width: sensor dimensions.

    Returns:
        (H, W) uint8 array of 0/1.
    """
    m = np.zeros((height, width), dtype=np.uint8)
    x = np.asarray(events["x"])
    y = np.asarray(events["y"])
    if x.size == 0:
        return m
    in_bounds = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    m[y[in_bounds].astype(np.int64), x[in_bounds].astype(np.int64)] = 1
    return m


def signal_fraction(
    events: Mapping[str, np.ndarray], height: int, width: int
) -> tuple[float, int, np.ndarray]:
    """
    Metric f — fraction of firing pixels that have at least one firing neighbour.
    Higher = better event signal (structure rather than scattered shot noise).

        fired      = 1 if the pixel produced >= 1 event, else 0
        neighbours = 3x3 box sum of `fired`, minus the centre pixel
        f          = count(fired AND neighbours >= 1) / count(fired)

    The 3x3 box sum is computed with a summed-area table so cost is O(N) rather
    than O(9N), and zero-padded at the border — border pixels simply have fewer
    potential neighbours, which is the intended behaviour.

    Edge case: if no pixel fired, f = 0.0 and the caller should log it.

    Args:
        events: mapping with "x" and "y" arrays.
        height, width: sensor dimensions.

    Returns:
        (f, n_fired, fired_map) — f in [0, 1], the count of firing pixels, and
        the binary map itself (reused by the visualiser).
    """
    fired = fired_map(events, height, width)
    n_fired = int(fired.sum())
    if n_fired == 0:
        return 0.0, 0, fired

    # summed-area table over a zero-padded copy
    padded = np.zeros((height + 2, width + 2), dtype=np.int32)
    padded[1:-1, 1:-1] = fired
    sat = padded.cumsum(axis=0).cumsum(axis=1)
    sat = np.pad(sat, ((1, 0), (1, 0)), mode="constant")

    # 3x3 window over the original pixel (i, j) maps to padded rows i..i+2
    box = (
        sat[3:, 3:]
        - sat[:-3, 3:]
        - sat[3:, :-3]
        + sat[:-3, :-3]
    )
    neighbours = box - fired  # exclude the centre
    supported = int(np.count_nonzero((fired == 1) & (neighbours >= 1)))
    return supported / n_fired, n_fired, fired


def compute_all(
    rgb: np.ndarray,
    events: Mapping[str, np.ndarray],
    luma_low: int = LUMA_LOW,
    luma_high: int = LUMA_HIGH,
    p_low: int = P_LOW,
    p_high: int = P_HIGH,
) -> dict:
    """
    Compute all four measurements plus the diagnostics the calibration table needs.

    Returns a dict with keys:
        c, g, d, f, n_events, n_fired_pixels, mean_Y
    """
    height, width = rgb.shape[:2]
    y = to_luma(rgb)
    d, n_events = event_density(events, height, width)
    f, n_fired, _ = signal_fraction(events, height, width)
    return {
        "c": clipped_fraction(rgb, luma_low, luma_high),
        "g": contrast_range(rgb, p_low, p_high),
        "d": d,
        "f": f,
        "n_events": n_events,
        "n_fired_pixels": n_fired,
        "mean_Y": float(y.mean()),
    }
