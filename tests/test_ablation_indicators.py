"""Tests for the indicator-ablation logic in the deterministic gate.

Verifies that the --gate-indicators {both,rgb,event} switch correctly
freezes one side while the other responds to degradation.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gating import GateConfig, compute_alpha, side_qualities

# ---------------------------------------------------------------------------
# Fixtures: indicator dictionaries for different conditions
# ---------------------------------------------------------------------------

CLEAN = {
    "q_brightness": 0.90,
    "q_saturation": 0.85,
    "q_crushed": 0.95,
    "q_blown": 0.90,
    "q_contrast": 0.80,
    "q_density": 0.75,
    "q_polarity": 0.65,
}

RGB_DEGRADED = {
    **CLEAN,
    "q_brightness": 0.10,
    "q_saturation": 0.30,
    "q_crushed": 0.20,
    "q_blown": 0.95,
    "q_contrast": 0.40,
}

EVENT_DEGRADED = {
    **CLEAN,
    "q_density": 0.10,
    "q_polarity": 0.30,
}


def _cfg(**overrides):
    """Calibrated config with clean-data means as frozen values."""
    defaults = dict(
        alpha_clamp=(0.2, 0.8),
        calibrated=True,
        calibration_note="test",
        frozen_q_rgb=0.85,
        frozen_q_event=0.70,
    )
    defaults.update(overrides)
    return GateConfig(**defaults)


CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


# ---------------------------------------------------------------------------
# Loading Harry's gate_config_v2.json
# ---------------------------------------------------------------------------


class TestLoadGateConfigV2:
    @pytest.fixture()
    def cfg(self):
        path = CONFIGS_DIR / "gate_config_v2.json"
        if not path.exists():
            pytest.skip(f"{path} not present")
        return GateConfig.from_json(path)

    def test_brightness_measure(self, cfg):
        assert cfg.brightness_measure == "percentile"

    def test_brightness_percentile(self, cfg):
        assert cfg.brightness_percentile == 50.0

    def test_saturation_mode(self, cfg):
        assert cfg.saturation_mode == "split"

    def test_use_polarity(self, cfg):
        assert cfg.use_polarity is False

    def test_alpha_clamp(self, cfg):
        assert cfg.alpha_clamp == (0.1, 0.9)

    def test_alpha_both_bad(self, cfg):
        assert cfg.alpha_both_bad == 0.5

    def test_indicators(self, cfg):
        assert cfg.indicators == "both"

    def test_calibrated(self, cfg):
        assert cfg.calibrated is True

    def test_no_fields_dropped(self, cfg):
        """Every key in the JSON is a recognised GateConfig field."""
        import json
        from dataclasses import asdict

        raw = json.loads((CONFIGS_DIR / "gate_config_v2.json").read_text())
        reconstituted = asdict(cfg)
        for key in raw:
            assert key in reconstituted, f"field {key!r} was silently dropped"

    def test_values_roundtrip(self, cfg):
        """Values survive load -> asdict, modulo list/tuple."""
        import json
        from dataclasses import asdict

        raw = json.loads((CONFIGS_DIR / "gate_config_v2.json").read_text())
        reconstituted = asdict(cfg)
        for key in raw:
            orig = raw[key]
            loaded = reconstituted[key]
            if isinstance(loaded, tuple):
                loaded = list(loaded)
            assert orig == loaded, f"{key}: {orig!r} != {loaded!r}"


# ---------------------------------------------------------------------------
# side_qualities respects saturation_mode and use_polarity
# ---------------------------------------------------------------------------


class TestSideQualities:
    def test_combined_mode(self):
        cfg = _cfg(saturation_mode="combined", use_polarity=True)
        q_rgb, q_event = side_qualities(CLEAN, cfg)
        expected_rgb = (0.90 + 0.85 + 0.80) / 3
        expected_event = (0.75 + 0.65) / 2
        assert abs(q_rgb - expected_rgb) < 1e-9
        assert abs(q_event - expected_event) < 1e-9

    def test_split_mode_uses_min(self):
        cfg = _cfg(saturation_mode="split", use_polarity=True)
        q_rgb, _ = side_qualities(CLEAN, cfg)
        sat = min(CLEAN["q_crushed"], CLEAN["q_blown"])
        expected_rgb = (CLEAN["q_brightness"] + sat + CLEAN["q_contrast"]) / 3
        assert abs(q_rgb - expected_rgb) < 1e-9

    def test_no_polarity(self):
        cfg = _cfg(use_polarity=False)
        _, q_event = side_qualities(CLEAN, cfg)
        assert abs(q_event - CLEAN["q_density"]) < 1e-9


# ---------------------------------------------------------------------------
# "both" mode: alpha responds to both sides
# ---------------------------------------------------------------------------


class TestBothMode:
    def test_clean_alpha_near_balanced(self):
        cfg = _cfg(indicators="both")
        alpha = compute_alpha(CLEAN, cfg)
        assert 0.35 < alpha < 0.65

    def test_rgb_degradation_lowers_alpha(self):
        cfg = _cfg(indicators="both")
        alpha_clean = compute_alpha(CLEAN, cfg)
        alpha_degraded = compute_alpha(RGB_DEGRADED, cfg)
        assert alpha_degraded < alpha_clean

    def test_event_degradation_raises_alpha(self):
        cfg = _cfg(indicators="both")
        alpha_clean = compute_alpha(CLEAN, cfg)
        alpha_degraded = compute_alpha(EVENT_DEGRADED, cfg)
        assert alpha_degraded > alpha_clean

    def test_frozen_values_ignored(self):
        """frozen_q_rgb and frozen_q_event do not affect 'both' mode."""
        cfg_a = _cfg(indicators="both", frozen_q_rgb=0.1, frozen_q_event=0.9)
        cfg_b = _cfg(indicators="both", frozen_q_rgb=0.9, frozen_q_event=0.1)
        assert compute_alpha(CLEAN, cfg_a) == compute_alpha(CLEAN, cfg_b)


# ---------------------------------------------------------------------------
# "rgb" mode: event side frozen, only RGB indicators drive alpha
# ---------------------------------------------------------------------------


class TestRgbOnlyMode:
    def test_event_degradation_has_no_effect(self):
        cfg = _cfg(indicators="rgb")
        alpha_clean = compute_alpha(CLEAN, cfg)
        alpha_event_deg = compute_alpha(EVENT_DEGRADED, cfg)
        assert alpha_clean == alpha_event_deg

    def test_rgb_degradation_still_lowers_alpha(self):
        cfg = _cfg(indicators="rgb")
        alpha_clean = compute_alpha(CLEAN, cfg)
        alpha_rgb_deg = compute_alpha(RGB_DEGRADED, cfg)
        assert alpha_rgb_deg < alpha_clean

    def test_uses_frozen_q_event(self):
        """Changing frozen_q_event changes the result in rgb mode."""
        cfg_lo = _cfg(indicators="rgb", frozen_q_event=0.3)
        cfg_hi = _cfg(indicators="rgb", frozen_q_event=0.9)
        assert compute_alpha(CLEAN, cfg_lo) != compute_alpha(CLEAN, cfg_hi)


# ---------------------------------------------------------------------------
# "event" mode: RGB side frozen, only event indicators drive alpha
# ---------------------------------------------------------------------------


class TestEventOnlyMode:
    def test_rgb_degradation_has_no_effect(self):
        cfg = _cfg(indicators="event")
        alpha_clean = compute_alpha(CLEAN, cfg)
        alpha_rgb_deg = compute_alpha(RGB_DEGRADED, cfg)
        assert alpha_clean == alpha_rgb_deg

    def test_event_degradation_still_raises_alpha(self):
        cfg = _cfg(indicators="event")
        alpha_clean = compute_alpha(CLEAN, cfg)
        alpha_event_deg = compute_alpha(EVENT_DEGRADED, cfg)
        assert alpha_event_deg > alpha_clean

    def test_uses_frozen_q_rgb(self):
        """Changing frozen_q_rgb changes the result in event mode."""
        cfg_lo = _cfg(indicators="event", frozen_q_rgb=0.3)
        cfg_hi = _cfg(indicators="event", frozen_q_rgb=0.9)
        assert compute_alpha(CLEAN, cfg_lo) != compute_alpha(CLEAN, cfg_hi)


# ---------------------------------------------------------------------------
# Clamp and edge-case behaviour
# ---------------------------------------------------------------------------


class TestClampAndEdgeCases:
    def test_alpha_within_clamp(self):
        for mode in ("both", "rgb", "event"):
            for indicators in (CLEAN, RGB_DEGRADED, EVENT_DEGRADED):
                cfg = _cfg(indicators=mode)
                alpha = compute_alpha(indicators, cfg)
                lo, hi = cfg.alpha_clamp
                assert lo <= alpha <= hi, f"{mode} {alpha} outside [{lo}, {hi}]"

    def test_both_sides_zero_fallback(self):
        zeros = {k: 0.0 for k in CLEAN}
        cfg = _cfg(indicators="both", alpha_both_bad=0.5)
        assert compute_alpha(zeros, cfg) == 0.5

    def test_fixed_alpha_via_pinned_clamp(self):
        cfg = GateConfig(
            alpha_clamp=(0.5, 0.5),
            calibrated=True,
            calibration_note="fixed",
        )
        assert compute_alpha(CLEAN, cfg) == 0.5
        assert compute_alpha(RGB_DEGRADED, cfg) == 0.5
        assert compute_alpha(EVENT_DEGRADED, cfg) == 0.5


# ---------------------------------------------------------------------------
# Consistency: "both" with clean-data frozen values vs. actual clean data
# ---------------------------------------------------------------------------


class TestConsistency:
    def test_clean_alpha_similar_across_variants(self):
        """Under clean indicators, all three variants should produce
        similar alpha when the frozen value matches the live side's
        clean score, because the frozen value replaces what the live
        side would have computed.
        """
        cfg_both = _cfg(indicators="both")
        q_rgb_clean, q_event_clean = side_qualities(CLEAN, cfg_both)

        cfg_rgb = _cfg(indicators="rgb", frozen_q_event=q_event_clean)
        cfg_event = _cfg(indicators="event", frozen_q_rgb=q_rgb_clean)

        alpha_both = compute_alpha(CLEAN, cfg_both)
        alpha_rgb = compute_alpha(CLEAN, cfg_rgb)
        alpha_event = compute_alpha(CLEAN, cfg_event)

        assert abs(alpha_both - alpha_rgb) < 1e-6
        assert abs(alpha_both - alpha_event) < 1e-6


# ---------------------------------------------------------------------------
# Frozen value semantics: 0.5 vs clean mean
# ---------------------------------------------------------------------------


class TestFrozenValueSemantics:
    def test_neutral_half_shifts_operating_point(self):
        """With frozen=0.5 and clean q_rgb~0.85, the rgb-only variant
        operates at a different point than 'both', because 0.5 != actual
        clean q_event (~0.70)."""
        cfg_both = _cfg(indicators="both")
        cfg_rgb_neutral = _cfg(indicators="rgb", frozen_q_event=0.5)

        alpha_both = compute_alpha(CLEAN, cfg_both)
        alpha_rgb_neutral = compute_alpha(CLEAN, cfg_rgb_neutral)
        assert alpha_both != alpha_rgb_neutral

    def test_clean_mean_preserves_operating_point(self):
        """With frozen values set to the actual clean-data side means,
        all three variants agree on clean data."""
        cfg_both = _cfg(indicators="both")
        q_rgb_clean, q_event_clean = side_qualities(CLEAN, cfg_both)

        cfg_rgb_mean = _cfg(indicators="rgb", frozen_q_event=q_event_clean)
        cfg_event_mean = _cfg(indicators="event", frozen_q_rgb=q_rgb_clean)

        a_both = compute_alpha(CLEAN, cfg_both)
        a_rgb = compute_alpha(CLEAN, cfg_rgb_mean)
        a_event = compute_alpha(CLEAN, cfg_event_mean)

        assert abs(a_both - a_rgb) < 1e-6
        assert abs(a_both - a_event) < 1e-6
