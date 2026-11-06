"""
The runtime reliability gate.

Pure NumPy. No torch, no sklearn, no learned layers. Reads its constants from a
frozen gate_params.json produced by gate/fit.py and never modifies them.

    alpha = clamp( sigmoid( b0 + sum_i b_i * z_i ), 0.1, 0.9 )

where z_i is the standardised value of measurement i. alpha is the weight given
to RGB features; the event weight is (1 - alpha).

Usage:
    from gate.gate import load_params, compute_alpha
    params = load_params("runs/.../gate_params.json")
    alpha, details = compute_alpha(rgb_uint8, events, params)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np

from gate.metrics import compute_all


def load_params(path: str | Path) -> dict:
    """Read and validate a frozen gate parameter file."""
    params = json.loads(Path(path).read_text())
    required = {"features_used", "standardise", "intercept",
                "coefficients", "alpha_clamp", "metric_config"}
    missing = required - params.keys()
    if missing:
        raise ValueError(f"gate_params.json missing keys: {sorted(missing)}")
    for f in params["features_used"]:
        if f not in params["standardise"] or f not in params["coefficients"]:
            raise ValueError(f"feature {f!r} has no standardisation or coefficient")
    return params


def _sigmoid(z: float) -> float:
    # numerically stable for large |z|
    if z >= 0:
        return float(1.0 / (1.0 + np.exp(-z)))
    e = np.exp(z)
    return float(e / (1.0 + e))


def compute_alpha(
    rgb_frame: np.ndarray,
    events: Mapping[str, np.ndarray],
    params: dict,
) -> tuple[float, dict]:
    """
    Compute the RGB fusion weight for one frame.

    Args:
        rgb_frame: (H, W, 3) uint8 RGB, 0-255.
        events: mapping with "x", "y" (and optionally "p") for the frame's
            causal event window.
        params: dict from load_params().

    Returns:
        (alpha, details) — alpha in [clamp_lo, clamp_hi]; details carries every
        intermediate value so a human can check the arithmetic by hand.
    """
    cfg = params["metric_config"]
    raw = compute_all(
        rgb_frame, events,
        luma_low=cfg["luma_low"], luma_high=cfg["luma_high"],
        p_low=cfg["p_low"], p_high=cfg["p_high"],
    )

    transform = params.get("feature_transform", {})
    feats = params["features_used"]

    used_raw, z_values, terms = {}, {}, {}
    linear = float(params["intercept"])
    for f in feats:
        value = float(raw[f])
        if transform.get(f) == "log":
            value = float(np.log(value + 1e-6))
        st = params["standardise"][f]
        z = (value - st["mean"]) / st["std"]
        term = params["coefficients"][f] * z
        used_raw[f] = value
        z_values[f] = float(z)
        terms[f] = float(term)
        linear += term

    alpha_raw = _sigmoid(linear)
    lo, hi = params["alpha_clamp"]
    alpha = float(min(max(alpha_raw, lo), hi))

    details = {
        "metrics_raw": {k: float(raw[k]) for k in ("c", "g", "d", "f")},
        "n_events": int(raw["n_events"]),
        "n_fired_pixels": int(raw["n_fired_pixels"]),
        "mean_Y": float(raw["mean_Y"]),
        "features_used": list(feats),
        "values_after_transform": used_raw,
        "z": z_values,
        "terms": terms,
        "intercept": float(params["intercept"]),
        "linear_sum": float(linear),
        "alpha_before_clamp": float(alpha_raw),
        "alpha": alpha,
        "clamped": bool(alpha != alpha_raw),
        "clamp": [float(lo), float(hi)],
        "event_weight": float(1.0 - alpha),
    }
    return alpha, details


def compute_alpha_from_metrics(metrics: Mapping[str, float], params: dict) -> float:
    """
    Alpha from pre-computed measurements — used by tests and the visualiser to
    avoid recomputing metrics from raw data.
    """
    transform = params.get("feature_transform", {})
    linear = float(params["intercept"])
    for f in params["features_used"]:
        value = float(metrics[f])
        if transform.get(f) == "log":
            value = float(np.log(value + 1e-6))
        st = params["standardise"][f]
        linear += params["coefficients"][f] * (value - st["mean"]) / st["std"]
    lo, hi = params["alpha_clamp"]
    return float(min(max(_sigmoid(linear), lo), hi))


def explain(details: dict) -> str:
    """Human-readable working-out, for the visualiser's Panel 5."""
    lines = ["metric      raw          z          coef        term"]
    lines.append("-" * 58)
    for f in details["features_used"]:
        raw = details["values_after_transform"][f]
        z = details["z"][f]
        term = details["terms"][f]
        coef = term / z if abs(z) > 1e-12 else float("nan")
        lines.append(f"{f:<10} {raw:>11.6g} {z:>10.4f} {coef:>11.4f} {term:>11.4f}")
    lines.append("-" * 58)
    lines.append(f"{'intercept':<10} {details['intercept']:>35.4f}")
    lines.append(f"{'linear sum':<10} {details['linear_sum']:>35.4f}")
    lines.append(f"{'sigmoid':<10} {details['alpha_before_clamp']:>35.6f}")
    lines.append(f"{'clamped':<10} {str(details['clamped']):>35}")
    lines.append(f"{'alpha (RGB weight)':<10} {details['alpha']:>27.6f}")
    lines.append(f"{'event weight':<10} {details['event_weight']:>33.6f}")
    return "\n".join(lines)
