"""
Deterministic gate built from the three empirical findings in this session's
investigation (see runs/gate_calibration_*/figures/full_scale_shape_and_texture.png):

  d (event density)    r=+0.328 vs event recall, peaks near d=4.75    STRONGEST
  f (signal fraction)  r=+0.321 vs event recall, rises sharply f>0.98  MIDDLE
  c (clipped fraction) weak/sparse-tail signal, only trustworthy      WEAKEST
                       at the extreme high end (c>0.4, <1% of frames)

All three push AWAY from RGB (i.e. reduce alpha) only when they individually
indicate good event conditions / bad RGB conditions. Every term is a smooth
ramp (sigmoid-shaped), never a hard threshold - continuous in alpha, no jumps,
matching the "slopes up, doesn't jump instantly" requirement.

Default is heavily RGB-biased (matches RGB's ~85% average localization recall
and ~88% whole-frame win rate): alpha stays near its ceiling unless the event
side gives real positive evidence, which is the asymmetric design the data
supports - we found strong evidence for WHEN events get good, no reliable
evidence for WHEN RGB gets bad (c, g, texture vs RGB's own recall were all
flat, see full_scale_shape_and_texture.png bottom row).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def smoothstep(x: np.ndarray | float, edge0: float, edge1: float) -> np.ndarray | float:
    """
    Smooth 0->1 ramp between edge0 and edge1 (Hermite smoothstep). Zero slope
    at both ends, so it blends in and out with no kink - the 'slopes up, no
    instant jump' requirement. Flat 0 below edge0, flat 1 above edge1.
    """
    t = np.clip((np.asarray(x, dtype=np.float64) - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def bump(x: np.ndarray | float, lo: float, hi: float, ramp: float) -> np.ndarray | float:
    """
    Smooth plateau: ramps 0->1 over [lo-ramp, lo], flat 1 on [lo, hi],
    ramps 1->0 over [hi, hi+ramp]. Used for d, which has a genuine interior
    peak (not just a one-sided threshold) - good event density has a sweet
    spot, not just a "more is always better" direction.
    """
    rising = smoothstep(x, lo - ramp, lo)
    falling = 1.0 - smoothstep(x, hi, hi + ramp)
    return np.minimum(rising, falling)


@dataclass
class SweetSpotGateConfig:
    """Every number here is a smooth-ramp edge, in the units of its own raw
    measurement (not standardised) - directly auditable against the figures
    that justified it."""

    # d: event density sweet spot is [3, 5] events/pixel, ramped in/out
    d_lo: float = 3.0
    d_hi: float = 5.0
    d_ramp: float = 1.5        # width of the fade-in/fade-out shoulder

    # f: signal fraction - good above ~0.98, ramps from 0.94
    f_edge0: float = 0.94
    f_edge1: float = 0.98

    # c: clipped fraction - only the extreme high tail is trusted (sparse,
    # weakest evidence); ramps from 0.35 to 0.45
    c_edge0: float = 0.35
    c_edge1: float = 0.45

    # relative strength of each term's pull away from RGB, d > f > c
    w_d: float = 0.50
    w_f: float = 0.35
    w_c: float = 0.15

    # alpha stays within [floor, ceiling] - heavily RGB-biased even at the
    # combined maximum pull (w_d+w_f+w_c sum to 1.0, so floor is the alpha
    # when ALL THREE indicators simultaneously say "lean event")
    ceiling: float = 0.90      # default / normal-conditions alpha
    floor: float = 0.55        # alpha when all three sweet-spot signals fire at once

    def __post_init__(self):
        assert self.d_lo < self.d_hi
        assert self.f_edge0 < self.f_edge1
        assert self.c_edge0 < self.c_edge1
        assert abs(self.w_d + self.w_f + self.w_c - 1.0) < 1e-9, \
            "weights must sum to 1.0 so floor is reachable only when all three agree"
        assert 0.0 <= self.floor < self.ceiling <= 1.0


def compute_alpha(c: np.ndarray | float, d: np.ndarray | float, f: np.ndarray | float,
                  cfg: SweetSpotGateConfig = SweetSpotGateConfig()) -> dict:
    """
    alpha = ceiling - (ceiling - floor) * weighted_sum(event_evidence terms)

    Each term in [0,1], smooth, zero outside its band. weighted_sum is itself
    in [0,1] since the weights sum to 1, so alpha is always in [floor, ceiling].
    Returns a dict of every intermediate value for auditing/plotting.
    """
    term_d = bump(d, cfg.d_lo, cfg.d_hi, cfg.d_ramp)
    term_f = smoothstep(f, cfg.f_edge0, cfg.f_edge1)
    term_c = smoothstep(c, cfg.c_edge0, cfg.c_edge1)

    evidence = cfg.w_d * term_d + cfg.w_f * term_f + cfg.w_c * term_c
    alpha = cfg.ceiling - (cfg.ceiling - cfg.floor) * evidence

    return {"alpha": alpha, "evidence": evidence,
            "term_d": term_d, "term_f": term_f, "term_c": term_c}
