"""
Final deterministic gate: two independent, empirically-justified terms.

  Term A — event sweet-spot (d, f): events tend to do RELATIVELY better when
    event density is in [3,5] events/pixel (r=+0.328 vs event recall) and
    signal fraction is high, >0.94-0.98 (r=+0.321). See
    figures/full_scale_shape_and_texture.png, top row.

  Term B — RGB-failure signal (c): clipped fraction is the strongest single
    predictor of RGB's OWN recall dropping (AUC=0.682 failure-vs-ok
    separation, the best signal found in the whole investigation). See
    figures/rgb_failure_search.png.

  Dropped: box_diag_median (object scale). It separated RGB failures
  (AUC=0.328) but a direct check showed it also predicts EVENT failure on
  the same frames - it flags "this frame is objectively hard for both
  sensors", not "RGB specifically is the weaker choice here". Adding it
  made the gate's tail-selection metric look better while making the
  frames it selected WORSE for events (evt recall there dropped from 0.67
  to 0.53) - the opposite of what a gate should do. See retune_gate_v3.py.

  evidence = w_event * (0.6*term_d + 0.4*term_f) + w_c * term_c_fail
  alpha    = ceiling - (ceiling - floor) * evidence

Both terms are smooth ramps (gate/sweet_spot_gate.py's smoothstep/bump) - no
hard thresholds, no jumps. w_c=0.65 was chosen by sweeping weight values
against bottom-5%-tail RGB recall (gate/retune_gate_v3.py); c carries more
weight than d/f because it is individually the stronger signal, but d/f are
kept rather than dropped because removing them (w_c=1.0) measurably hurt both
the tail metric and the overall correlation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gate.sweet_spot_gate import bump, smoothstep


@dataclass
class FinalGateConfig:
    # Term A: event density sweet spot
    d_lo: float = 3.0
    d_hi: float = 5.0
    d_ramp: float = 1.5
    # Term A: signal fraction
    f_edge0: float = 0.94
    f_edge1: float = 0.98
    # internal mix of d vs f within term A (d is the stronger of the two, r=0.328 vs 0.321 - close, keep near-even with a slight d lean)
    d_share: float = 0.6

    # Term B: RGB-failure clipped-fraction ramp, anchored at the OK/failure
    # medians found in find_rgb_failure_signal.py (OK=0.125, failure=0.194)
    c_edge0: float = 0.15
    c_edge1: float = 0.25

    # relative weight of term B (RGB-failure) vs term A (event sweet-spot)
    w_c: float = 0.65
    w_event: float = 0.35

    ceiling: float = 0.90
    floor: float = 0.65

    def __post_init__(self):
        assert abs(self.w_c + self.w_event - 1.0) < 1e-9
        assert 0.0 <= self.floor < self.ceiling <= 1.0


def compute_alpha(c, d, f, cfg: FinalGateConfig = FinalGateConfig()) -> dict:
    c = np.asarray(c, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)

    term_d = bump(d, cfg.d_lo, cfg.d_hi, cfg.d_ramp)
    term_f = smoothstep(f, cfg.f_edge0, cfg.f_edge1)
    term_event = cfg.d_share * term_d + (1 - cfg.d_share) * term_f
    term_c_fail = smoothstep(c, cfg.c_edge0, cfg.c_edge1)

    evidence = np.clip(cfg.w_event * term_event + cfg.w_c * term_c_fail, 0.0, 1.0)
    alpha = cfg.ceiling - (cfg.ceiling - cfg.floor) * evidence

    return {"alpha": alpha, "evidence": evidence,
            "term_d": term_d, "term_f": term_f,
            "term_event": term_event, "term_c_fail": term_c_fail}
