"""Deterministic reliability gate.

Computes one scalar alpha per frame from five image and event quality
indicators, used to weight the RGB and event neck features:

    q_rgb   = (q_brightness + q_saturation + q_contrast) / 3
    q_event = (q_density + q_polarity) / 2
    alpha   = q_rgb / (q_rgb + q_event + eps)
    F_fused = alpha * F_rgb + (1 - alpha) * F_event

Each indicator is normalised to [0, 1] where 1 means higher quality, so alpha
rises when RGB is the more reliable modality.

The defaults above are the original gate. Three GateConfig options change what
feeds the two sides, and each is off by default so older configs and results
reproduce exactly:

    brightness_measure="percentile"  score a luminance percentile, not the mean
    saturation_mode="split"          score crushed blacks and blown highlights
                                     separately; the worse one fills the slot
    use_polarity=False               q_event = q_density

Thresholds are fitted on the clean train split - see scripts/calibrate_gate.py.
The gate has no trainable parameters and registers no buffers, so a fusion
checkpoint loads into a gated model unchanged.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Mapping, Optional

import cv2
import numpy as np

# Fixed order: defines the column order of the per-frame alpha log.
# Every indicator is always computed and logged; GateConfig decides which of
# them feed alpha (see active_indicators).
INDICATOR_NAMES = (
    "q_brightness",
    "q_saturation",
    "q_crushed",
    "q_blown",
    "q_contrast",
    "q_density",
    "q_polarity",
)

# The unmapped quantities behind the indicators.
MEASURE_NAMES = (
    "brightness",
    "luma_percentile",
    "clip_fraction",
    "crushed_fraction",
    "blown_fraction",
    "contrast",
    "density",
    "polarity_balance",
)


@dataclass
class GateConfig:
    """Gate thresholds, saved alongside every run's outputs.

    Bands are trapezoids (a, b, c, d): 0 below a, ramping up to 1 at b, flat 1
    until c, ramping back down to 0 at d.
    """

    # Mean luminance of the frame.
    brightness_band: tuple[float, float, float, float] = (0.05, 0.25, 0.70, 0.95)

    # Clipped-pixel ratio, counted at both ends of the range.
    clip_low: float = 0.02
    clip_high: float = 0.98
    clip_max: float = 0.25

    # Which luminance statistic brightness_band is applied to. "mean" is the
    # frame mean. "percentile" uses the brightness_percentile-th percentile of
    # the luminance instead: a gamma curve pulls the middle of the histogram
    # down while the highlights survive, so the mean can stay inside the band
    # under darkening. Refit brightness_band after changing either field.
    brightness_measure: Literal["mean", "percentile"] = "mean"
    brightness_percentile: float = 50.0

    # "combined" scores crushed and blown pixels as one clipped fraction
    # (q_saturation, scaled by clip_max). "split" scores them separately, each
    # with its own (free, max) ramp: 1 up to `free`, 0 from `max`. The worse of
    # q_crushed and q_blown fills the saturation slot of q_rgb, so q_rgb stays
    # a mean of three terms in both modes.
    saturation_mode: Literal["combined", "split"] = "combined"
    crushed_band: tuple[float, float] = (0.0, 0.25)
    blown_band: tuple[float, float] = (0.0, 0.25)

    # False drops q_polarity from q_event, leaving density as the only event
    # indicator.
    use_polarity: bool = True

    # RMS contrast is divided by this reference, then capped at 1.
    contrast_ref: float = 0.18

    # Events per sensor pixel in the window. Bounds are the clean-data 1st, 5th,
    # 95th and 99th percentiles; these are from a small sample and are replaced
    # by a full calibration run.
    density_band: tuple[float, float, float, float] = (0.45, 0.70, 5.00, 5.60)

    epsilon: float = 1e-6
    alpha_clamp: tuple[float, float] = (0.1, 0.9)

    # Fallback when neither modality scores above zero.
    alpha_both_bad: float = 0.5

    # Ablation switch. "rgb" holds q_event at frozen_q_event so alpha responds
    # only to the RGB indicators, and vice versa. Freezing at 0.5 also shifts
    # the operating point, so an ablation arm is not directly comparable to a
    # "both" run unless the frozen value is that side's clean mean.
    indicators: Literal["both", "rgb", "event"] = "both"
    frozen_q_rgb: float = 0.5
    frozen_q_event: float = 0.5

    height: int = 480
    width: int = 640

    # Event windows vary slightly in duration, so a longer window reads as
    # denser. Enable to divide the count by the true window length instead.
    normalise_density_by_window: bool = False

    # Set by scripts/calibrate_gate.py. False means the bands above are
    # placeholders and any alpha computed from them is not reportable.
    calibrated: bool = False
    calibration_note: str = "uncalibrated defaults"

    def __post_init__(self) -> None:
        for name in ("brightness_band", "density_band"):
            band = tuple(float(v) for v in getattr(self, name))
            if len(band) != 4 or not (band[0] <= band[1] <= band[2] <= band[3]):
                raise ValueError(f"{name} must be 4 non-decreasing values, got {band}")
            setattr(self, name, band)

        lo, hi = (float(v) for v in self.alpha_clamp)
        if not 0.0 <= lo <= hi <= 1.0:
            raise ValueError(
                f"alpha_clamp must satisfy 0 <= lo <= hi <= 1, got {lo, hi}"
            )
        self.alpha_clamp = (lo, hi)

        if not 0.0 <= self.clip_low < self.clip_high <= 1.0:
            raise ValueError("clip_low must be below clip_high, both within [0, 1]")
        if self.clip_max <= 0 or self.contrast_ref <= 0:
            raise ValueError("clip_max and contrast_ref must be positive")
        if self.brightness_measure not in ("mean", "percentile"):
            raise ValueError(
                "brightness_measure must be mean/percentile, "
                f"got {self.brightness_measure!r}"
            )
        if not 0.0 < self.brightness_percentile < 100.0:
            raise ValueError("brightness_percentile must be within (0, 100)")
        if self.saturation_mode not in ("combined", "split"):
            raise ValueError(
                f"saturation_mode must be combined/split, got {self.saturation_mode!r}"
            )
        for name in ("crushed_band", "blown_band"):
            band = tuple(float(v) for v in getattr(self, name))
            if len(band) != 2 or not 0.0 <= band[0] < band[1]:
                raise ValueError(
                    f"{name} must be (free, max) with 0 <= free < max, got {band}"
                )
            setattr(self, name, band)
        if self.indicators not in ("both", "rgb", "event"):
            raise ValueError(
                f"indicators must be both/rgb/event, got {self.indicators!r}"
            )
        if self.height <= 0 or self.width <= 0:
            raise ValueError("height and width must be positive")

        # Run state, deliberately not a field so it stays out of asdict().
        self._warned = False

    def warn_if_uncalibrated(self) -> None:
        if not self.calibrated and not self._warned:
            self._warned = True
            warnings.warn(
                f"GateConfig is uncalibrated ({self.calibration_note}). Run "
                "scripts/calibrate_gate.py on the clean train split before "
                "reporting any gated result.",
                RuntimeWarning,
                stacklevel=2,
            )

    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "GateConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in (
            "brightness_band",
            "density_band",
            "alpha_clamp",
            "crushed_band",
            "blown_band",
        ):
            if key in payload:
                payload[key] = tuple(payload[key])
        return cls(**payload)


def _trapezoid(x: float, a: float, b: float, c: float, d: float) -> float:
    """0 outside [a, d], 1 on [b, c], linear on the two shoulders."""
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a) if b > a else 1.0
    return (d - x) / (d - c) if d > c else 1.0


def luma(image: np.ndarray) -> np.ndarray:
    """Rec.601 luminance in [0, 1] from an HxWx3 BGR frame (uint8 or float)."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise TypeError("expected an HxWx3 BGR image")
    y = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_BGR2GRAY)
    if np.issubdtype(image.dtype, np.integer):
        y = y / 255.0
    return np.clip(y, 0.0, 1.0)


def raw_measures(
    image: np.ndarray,
    events: Mapping[str, np.ndarray],
    cfg: Optional[GateConfig] = None,
) -> dict[str, float]:
    """The unmapped quantities, before any threshold is applied.

    This is the only place each quantity is measured, so calibration and
    scoring can never disagree about what they mean.

    image  - the RGB frame as the dataset yields it, after any corruption.
    events - the raw event window, before build_event_histogram's per-sample
             max-normalisation removes absolute density.
    """
    cfg = cfg or GateConfig()
    y = luma(image)
    crushed = int(np.count_nonzero(y <= cfg.clip_low))
    blown = int(np.count_nonzero(y >= cfg.clip_high))

    p = np.asarray(events["p"])
    positive = int(np.count_nonzero(p > 0))

    density = int(np.asarray(events["x"]).size) / float(cfg.height * cfg.width)
    if cfg.normalise_density_by_window:
        t = np.asarray(events.get("t", ()))
        if t.size > 1:
            window_us = float(t.max()) - float(t.min())
            if window_us > 0:
                density *= 50_000.0 / window_us

    return {
        "brightness": float(y.mean()),
        "luma_percentile": float(np.percentile(y, cfg.brightness_percentile)),
        "clip_fraction": (crushed + blown) / y.size,
        "crushed_fraction": crushed / y.size,
        "blown_fraction": blown / y.size,
        "contrast": float(y.std()),
        "density": density,
        "polarity_balance": (
            1.0 - abs(positive - (p.size - positive)) / p.size if p.size else 0.0
        ),
    }


def q_brightness(brightness: float, cfg: GateConfig) -> float:
    """Drops when the frame is very dark or very bright."""
    return _trapezoid(brightness, *cfg.brightness_band)


def q_saturation(clip_fraction: float, cfg: GateConfig) -> float:
    """Drops as blown highlights and crushed blacks take over the frame."""
    return float(np.clip(1.0 - clip_fraction / cfg.clip_max, 0.0, 1.0))


def _ramp_down(x: float, free: float, upper: float) -> float:
    """1 up to `free`, 0 from `upper`, linear in between."""
    return float(np.clip((upper - x) / (upper - free), 0.0, 1.0))


def q_crushed(crushed_fraction: float, cfg: GateConfig) -> float:
    """Drops as pixels crushed to black take over the frame."""
    return _ramp_down(crushed_fraction, *cfg.crushed_band)


def q_blown(blown_fraction: float, cfg: GateConfig) -> float:
    """Drops as pixels blown to white take over the frame."""
    return _ramp_down(blown_fraction, *cfg.blown_band)


def q_contrast(contrast: float, cfg: GateConfig) -> float:
    """RMS contrast relative to a clean-data reference."""
    return float(np.clip(contrast / cfg.contrast_ref, 0.0, 1.0))


def q_density(density: float, cfg: GateConfig) -> float:
    """Events per sensor pixel, banded so too few and too many both score low."""
    return _trapezoid(density, *cfg.density_band)


def q_polarity(polarity_balance: float) -> float:
    """Positive/negative event balance, already in [0, 1].

    Note that uniformly random noise polarity pushes the balance towards
    50/50, so this score rises under background noise; density is the
    indicator that detects noise.
    """
    return float(polarity_balance)


def score_measures(
    raw: Mapping[str, float], cfg: Optional[GateConfig] = None
) -> dict[str, float]:
    """Map the raw measures onto the [0, 1] indicator scores."""
    cfg = cfg or GateConfig()
    if cfg.brightness_measure == "percentile":
        brightness = raw["luma_percentile"]
    else:
        brightness = raw["brightness"]
    return {
        "q_brightness": q_brightness(brightness, cfg),
        "q_saturation": q_saturation(raw["clip_fraction"], cfg),
        "q_crushed": q_crushed(raw["crushed_fraction"], cfg),
        "q_blown": q_blown(raw["blown_fraction"], cfg),
        "q_contrast": q_contrast(raw["contrast"], cfg),
        "q_density": q_density(raw["density"], cfg),
        "q_polarity": q_polarity(raw["polarity_balance"]),
    }


def compute_indicators(
    image: np.ndarray,
    events: Mapping[str, np.ndarray],
    cfg: Optional[GateConfig] = None,
) -> dict[str, float]:
    """Every indicator score for one frame."""
    cfg = cfg or GateConfig()
    return score_measures(raw_measures(image, events, cfg), cfg)


def active_indicators(cfg: GateConfig) -> tuple[str, ...]:
    """The indicators that feed alpha under this config, in logging order."""
    if cfg.saturation_mode == "split":
        inactive = {"q_saturation"}
    else:
        inactive = {"q_crushed", "q_blown"}
    if not cfg.use_polarity:
        inactive.add("q_polarity")
    return tuple(name for name in INDICATOR_NAMES if name not in inactive)


def side_qualities(
    indicators: Mapping[str, float], cfg: GateConfig
) -> tuple[float, float]:
    """(q_rgb, q_event): the mean score of each side's active indicators."""
    if cfg.saturation_mode == "split":
        saturation = min(indicators["q_crushed"], indicators["q_blown"])
    else:
        saturation = indicators["q_saturation"]
    rgb_terms = (indicators["q_brightness"], saturation, indicators["q_contrast"])

    event_terms = [indicators["q_density"]]
    if cfg.use_polarity:
        event_terms.append(indicators["q_polarity"])

    return sum(rgb_terms) / len(rgb_terms), sum(event_terms) / len(event_terms)


def compute_alpha(
    indicators: Mapping[str, float], cfg: Optional[GateConfig] = None
) -> float:
    """Blend weight for the RGB branch, in [0, 1]."""
    cfg = cfg or GateConfig()
    cfg.warn_if_uncalibrated()

    q_rgb, q_event = side_qualities(indicators, cfg)

    if cfg.indicators == "rgb":
        q_event = cfg.frozen_q_event
    elif cfg.indicators == "event":
        q_rgb = cfg.frozen_q_rgb

    if q_rgb + q_event <= 0.0:
        return float(cfg.alpha_both_bad)

    alpha = q_rgb / (q_rgb + q_event + cfg.epsilon)

    lo, hi = cfg.alpha_clamp
    return float(min(max(alpha, lo), hi))


def gate_sample(
    image: np.ndarray,
    events: Mapping[str, np.ndarray],
    cfg: Optional[GateConfig] = None,
) -> tuple[float, dict[str, float]]:
    """Indicators and alpha for one sample, in one call."""
    cfg = cfg or GateConfig()
    indicators = compute_indicators(image, events, cfg)
    return compute_alpha(indicators, cfg), indicators
