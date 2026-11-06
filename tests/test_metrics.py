"""
Unit tests for the four reliability measurements.

Every case uses a synthetic input whose answer can be worked out by hand.
Run: python3 -m pytest tests/test_metrics.py -v
"""

import numpy as np
import pytest

from gate.metrics import (
    clipped_fraction,
    contrast_range,
    event_density,
    fired_map,
    signal_fraction,
    to_luma,
)

H, W = 480, 640
N = H * W


def solid(value, h=H, w=W):
    """Uniform image at the given grey level."""
    return np.full((h, w, 3), value, dtype=np.uint8)


def ev(xs, ys, ps=None):
    xs = np.asarray(xs, dtype=np.int64)
    ys = np.asarray(ys, dtype=np.int64)
    if ps is None:
        ps = np.ones_like(xs, dtype=np.uint8)
    return {"x": xs, "y": ys, "p": np.asarray(ps, dtype=np.uint8)}


# ------------------------------------------------------------------ luma
def test_luma_of_pure_channels():
    # Y = 0.299R + 0.587G + 0.114B, so a pure red image is 0.299*255 = 76.245 -> 76
    red = np.zeros((4, 4, 3), np.uint8); red[:, :, 0] = 255
    green = np.zeros((4, 4, 3), np.uint8); green[:, :, 1] = 255
    blue = np.zeros((4, 4, 3), np.uint8); blue[:, :, 2] = 255
    assert to_luma(red)[0, 0] == 76
    assert to_luma(green)[0, 0] == 150   # 0.587*255 = 149.685 -> 150
    assert to_luma(blue)[0, 0] == 29     # 0.114*255 =  29.07  -> 29


def test_luma_white_and_black():
    assert to_luma(solid(255, 4, 4))[0, 0] == 255
    assert to_luma(solid(0, 4, 4))[0, 0] == 0


def test_luma_rejects_non_rgb():
    with pytest.raises(ValueError):
        to_luma(np.zeros((4, 4), np.uint8))


# ------------------------------------------------------- c: clipped fraction
def test_all_black_gives_c_one():
    assert clipped_fraction(solid(0)) == 1.0


def test_all_white_gives_c_one():
    assert clipped_fraction(solid(255)) == 1.0


def test_uniform_mid_grey_gives_c_zero():
    assert clipped_fraction(solid(128)) == 0.0


def test_half_black_half_white_gives_c_one():
    img = solid(0)
    img[:, W // 2 :] = 255
    assert clipped_fraction(img) == 1.0


def test_exactly_quarter_clipped():
    # top-left quadrant black, rest mid-grey -> exactly N/4 clipped
    img = solid(128)
    img[: H // 2, : W // 2] = 0
    assert clipped_fraction(img) == pytest.approx(0.25)


def test_clip_thresholds_are_inclusive():
    # Y == 10 counts as dark-clipped; Y == 11 does not
    assert clipped_fraction(solid(10)) == 1.0
    assert clipped_fraction(solid(11)) == 0.0
    assert clipped_fraction(solid(245)) == 1.0
    assert clipped_fraction(solid(244)) == 0.0


def test_clip_thresholds_are_configurable():
    img = solid(50)
    assert clipped_fraction(img, luma_low=10) == 0.0
    assert clipped_fraction(img, luma_low=50) == 1.0


# --------------------------------------------------------- g: contrast range
def test_uniform_image_gives_g_zero():
    assert contrast_range(solid(128)) == 0.0
    assert contrast_range(solid(0)) == 0.0


def test_linear_gradient_gives_g_about_204():
    # columns ramp 0..255; p10 and p90 of a uniform ramp are ~25.5 and ~229.5,
    # so g ~= 204 grey levels.
    ramp = np.linspace(0, 255, W, dtype=np.float64)
    img = np.repeat(np.rint(ramp)[None, :], H, axis=0).astype(np.uint8)
    rgb = np.stack([img] * 3, axis=-1)
    assert contrast_range(rgb) == pytest.approx(204, abs=2)


def test_half_black_half_white_gives_g_255():
    img = solid(0)
    img[:, W // 2 :] = 255
    assert contrast_range(img) == 255.0


def test_percentiles_are_configurable():
    ramp = np.linspace(0, 255, W, dtype=np.float64)
    img = np.repeat(np.rint(ramp)[None, :], H, axis=0).astype(np.uint8)
    rgb = np.stack([img] * 3, axis=-1)
    wide = contrast_range(rgb, p_low=0, p_high=100)
    narrow = contrast_range(rgb, p_low=25, p_high=75)
    assert wide > narrow


# ----------------------------------------------------------- d: event density
def test_density_of_3072_events_is_point_01():
    # 3072 / 307200 = 0.01
    n = 3072
    xs = np.arange(n) % W
    ys = (np.arange(n) // W) % H
    d, count = event_density(ev(xs, ys), H, W)
    assert count == n
    assert d == pytest.approx(0.01)


def test_density_zero_events():
    d, count = event_density(ev([], []), H, W)
    assert d == 0.0 and count == 0


def test_density_counts_both_polarities():
    xs = [1, 2, 3, 4]
    ys = [1, 1, 1, 1]
    ps = [0, 1, 0, 1]
    d, count = event_density(ev(xs, ys, ps), H, W)
    assert count == 4


def test_density_counts_repeats_at_same_pixel():
    # density counts events, not pixels
    d, count = event_density(ev([5, 5, 5], [5, 5, 5]), H, W)
    assert count == 3


def test_density_discards_out_of_bounds():
    d, count = event_density(ev([0, W, -1, 10], [0, 10, 10, H]), H, W)
    assert count == 1  # only (0, 0) is in bounds


# --------------------------------------------------------- f: signal fraction
def test_single_isolated_event_gives_f_zero():
    f, n_fired, _ = signal_fraction(ev([100], [100]), H, W)
    assert n_fired == 1
    assert f == 0.0


def test_two_by_two_block_gives_f_one():
    xs = [10, 11, 10, 11]
    ys = [20, 20, 21, 21]
    f, n_fired, _ = signal_fraction(ev(xs, ys), H, W)
    assert n_fired == 4
    assert f == 1.0


def test_two_adjacent_pixels_give_f_one():
    f, _, _ = signal_fraction(ev([10, 11], [20, 20]), H, W)
    assert f == 1.0


def test_diagonal_neighbour_counts():
    # 3x3 neighbourhood includes diagonals
    f, _, _ = signal_fraction(ev([10, 11], [20, 21]), H, W)
    assert f == 1.0


def test_two_distant_pixels_give_f_zero():
    f, _, _ = signal_fraction(ev([10, 300], [20, 400]), H, W)
    assert f == 0.0


def test_mixed_supported_and_isolated():
    # a 2x2 block (4 supported) plus 2 isolated pixels -> 4/6
    xs = [10, 11, 10, 11, 300, 500]
    ys = [20, 20, 21, 21, 400, 100]
    f, n_fired, _ = signal_fraction(ev(xs, ys), H, W)
    assert n_fired == 6
    assert f == pytest.approx(4 / 6)


def test_no_events_gives_f_zero():
    f, n_fired, _ = signal_fraction(ev([], []), H, W)
    assert f == 0.0 and n_fired == 0


def test_repeats_at_one_pixel_still_isolated():
    # 5 events on one pixel = 1 fired pixel, no neighbours
    f, n_fired, _ = signal_fraction(ev([7] * 5, [7] * 5), H, W)
    assert n_fired == 1
    assert f == 0.0


def test_corner_pixels_handled():
    # a 2x2 block in the very corner must still register as supported
    f, n_fired, _ = signal_fraction(ev([0, 1, 0, 1], [0, 0, 1, 1]), H, W)
    assert n_fired == 4
    assert f == 1.0


def test_fired_map_is_binary_and_positioned():
    m = fired_map(ev([3, 3, 9], [4, 4, 8]), H, W)
    assert m.max() == 1
    assert m[4, 3] == 1 and m[8, 9] == 1
    assert m.sum() == 2  # duplicate at (3,4) collapses


def test_signal_fraction_matches_naive_implementation():
    """Cross-check the summed-area-table optimisation against a plain loop."""
    rng = np.random.default_rng(0)
    xs = rng.integers(0, 50, 300)
    ys = rng.integers(0, 50, 300)
    f_fast, n_fired, fired = signal_fraction(ev(xs, ys), H, W)

    supported = 0
    idx = np.argwhere(fired == 1)
    for yy, xx in idx:
        y0, y1 = max(0, yy - 1), min(H, yy + 2)
        x0, x1 = max(0, xx - 1), min(W, xx + 2)
        if fired[y0:y1, x0:x1].sum() - 1 >= 1:
            supported += 1
    assert f_fast == pytest.approx(supported / n_fired)


# ----------------------------------------------------------- determinism
def test_metrics_are_deterministic():
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    e = ev(rng.integers(0, W, 5000), rng.integers(0, H, 5000))
    assert clipped_fraction(img) == clipped_fraction(img)
    assert contrast_range(img) == contrast_range(img)
    assert event_density(e, H, W) == event_density(e, H, W)
    assert signal_fraction(e, H, W)[0] == signal_fraction(e, H, W)[0]
