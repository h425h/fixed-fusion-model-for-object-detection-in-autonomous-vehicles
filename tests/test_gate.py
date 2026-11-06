"""
Tests for the runtime gate.

Key requirement: the pure-NumPy gate must reproduce sklearn's predict_proba to
within 1e-9 on real calibration rows, before clamping.

Run: python3 -m pytest tests/test_gate.py -v
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from gate.gate import (
    _sigmoid,
    compute_alpha,
    compute_alpha_from_metrics,
    explain,
    load_params,
)

RUNS = sorted(Path("runs").glob("gate_calibration_*")) if Path("runs").is_dir() else []
LATEST = RUNS[-1] if RUNS else None
HAS_PARAMS = LATEST is not None and (LATEST / "gate_params.json").is_file()
HAS_TABLE = LATEST is not None and (LATEST / "calibration/table.csv").is_file()

needs_params = pytest.mark.skipif(not HAS_PARAMS, reason="no frozen gate_params.json yet")
needs_table = pytest.mark.skipif(not HAS_TABLE, reason="no calibration table yet")


def toy_params():
    """A hand-checkable parameter set, independent of any run."""
    return {
        "features_used": ["c", "g", "d", "f"],
        "metric_config": {"luma_low": 10, "luma_high": 245, "p_low": 10, "p_high": 90,
                          "neighbourhood": "3x3_excl_centre"},
        "feature_transform": {"d": "none"},
        "standardise": {"c": {"mean": 0.0, "std": 1.0}, "g": {"mean": 0.0, "std": 1.0},
                        "d": {"mean": 0.0, "std": 1.0}, "f": {"mean": 0.0, "std": 1.0}},
        "intercept": 0.0,
        "coefficients": {"c": 1.0, "g": 0.0, "d": 0.0, "f": 0.0},
        "alpha_clamp": [0.1, 0.9],
    }


# ------------------------------------------------------------------ sigmoid
def test_sigmoid_known_values():
    assert _sigmoid(0.0) == pytest.approx(0.5)
    assert _sigmoid(1.0) == pytest.approx(0.7310585786300049)
    assert _sigmoid(-1.0) == pytest.approx(0.2689414213699951)


def test_sigmoid_stable_at_extremes():
    assert _sigmoid(1000.0) == pytest.approx(1.0)
    assert _sigmoid(-1000.0) == pytest.approx(0.0)
    assert np.isfinite(_sigmoid(-1e9))


# ------------------------------------------------------------ hand-worked
def test_hand_worked_example():
    """
    intercept 0, only b_c = 1, c standardised to itself.
    A mid-grey image has c = 0 -> linear sum 0 -> sigmoid 0.5.
    """
    p = toy_params()
    metrics = {"c": 0.0, "g": 0.0, "d": 0.0, "f": 0.0}
    assert compute_alpha_from_metrics(metrics, p) == pytest.approx(0.5)

    # c = 0.5 -> linear = 0.5 -> sigmoid(0.5) = 0.6224593312018546
    metrics["c"] = 0.5
    assert compute_alpha_from_metrics(metrics, p) == pytest.approx(0.6224593312018546)


def test_standardisation_is_applied():
    p = toy_params()
    p["standardise"]["c"] = {"mean": 0.5, "std": 0.25}
    # c = 0.75 -> z = 1.0 -> linear 1.0 -> sigmoid(1)
    assert compute_alpha_from_metrics({"c": 0.75, "g": 0, "d": 0, "f": 0}, p) == \
        pytest.approx(0.7310585786300049)


def test_clamping_applies_both_ends():
    p = toy_params()
    p["intercept"] = 50.0
    assert compute_alpha_from_metrics({"c": 0, "g": 0, "d": 0, "f": 0}, p) == 0.9
    p["intercept"] = -50.0
    assert compute_alpha_from_metrics({"c": 0, "g": 0, "d": 0, "f": 0}, p) == 0.1


def test_log_transform_honoured():
    p = toy_params()
    p["coefficients"] = {"c": 0.0, "g": 0.0, "d": 1.0, "f": 0.0}
    p["feature_transform"] = {"d": "log"}
    # log(0.01) ~= -4.6 -> sigmoid ~= 0.0099, which is below the 0.1 clamp.
    # Widen the clamp so the transform itself is what's under test.
    p["alpha_clamp"] = [0.0, 1.0]
    expected = _sigmoid(float(np.log(0.01 + 1e-6)))
    assert compute_alpha_from_metrics({"c": 0, "g": 0, "d": 0.01, "f": 0}, p) == \
        pytest.approx(expected)

    # and with the real clamp in place, it must clamp to the floor
    p["alpha_clamp"] = [0.1, 0.9]
    assert compute_alpha_from_metrics({"c": 0, "g": 0, "d": 0.01, "f": 0}, p) == 0.1


def test_load_params_rejects_incomplete():
    bad = {"features_used": ["c"], "standardise": {}, "intercept": 0.0,
           "coefficients": {}, "alpha_clamp": [0.1, 0.9], "metric_config": {}}
    p = Path("/tmp/_bad_gate_params.json")
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        load_params(p)
    p.unlink()


# ------------------------------------------------- end-to-end on real data
@needs_params
def test_compute_alpha_end_to_end_is_deterministic():
    params = load_params(LATEST / "gate_params.json")
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    events = {"x": rng.integers(0, 640, 20000), "y": rng.integers(0, 480, 20000),
              "p": rng.integers(0, 2, 20000)}
    a1, d1 = compute_alpha(rgb, events, params)
    a2, d2 = compute_alpha(rgb, events, params)
    assert a1 == a2
    assert d1["linear_sum"] == d2["linear_sum"]
    assert params["alpha_clamp"][0] <= a1 <= params["alpha_clamp"][1]


@needs_params
def test_details_arithmetic_is_self_consistent():
    params = load_params(LATEST / "gate_params.json")
    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    events = {"x": rng.integers(0, 640, 5000), "y": rng.integers(0, 480, 5000),
              "p": rng.integers(0, 2, 5000)}
    _, d = compute_alpha(rgb, events, params)
    assert d["linear_sum"] == pytest.approx(
        d["intercept"] + sum(d["terms"].values()), abs=1e-12)
    assert d["alpha_before_clamp"] == pytest.approx(_sigmoid(d["linear_sum"]), abs=1e-12)
    assert d["event_weight"] == pytest.approx(1.0 - d["alpha"])
    assert explain(d)


@needs_params
@needs_table
def test_matches_sklearn_predict_proba_to_1e9():
    """The frozen NumPy gate must agree with sklearn on 100 real calibration rows."""
    from sklearn.linear_model import LogisticRegression

    params = load_params(LATEST / "gate_params.json")
    feats = params["features_used"]
    rows = list(csv.DictReader((LATEST / "calibration/table.csv").open()))

    X = np.column_stack([[float(r[f]) for r in rows] for f in feats])
    y = np.array([int(float(r["label"])) for r in rows])
    if params.get("feature_transform", {}).get("d") == "log" and "d" in feats:
        X[:, feats.index("d")] = np.log(X[:, feats.index("d")] + 1e-6)

    mean = np.array([params["standardise"][f]["mean"] for f in feats])
    std = np.array([params["standardise"][f]["std"] for f in feats])
    Z = (X - mean) / std

    clf = LogisticRegression(solver="lbfgs", C=1.0, random_state=1337, max_iter=1000)
    clf.fit(Z, y)

    # the frozen params must be the same fit
    assert clf.intercept_[0] == pytest.approx(params["intercept"], abs=1e-9)
    for i, f in enumerate(feats):
        assert clf.coef_[0][i] == pytest.approx(params["coefficients"][f], abs=1e-9)

    rng = np.random.default_rng(1337)
    idx = rng.choice(len(rows), size=min(100, len(rows)), replace=False)
    sk = clf.predict_proba(Z[idx])[:, 1]

    for k, i in enumerate(idx):
        mine = _sigmoid(
            params["intercept"]
            + sum(params["coefficients"][f] * Z[i, j] for j, f in enumerate(feats))
        )
        assert mine == pytest.approx(sk[k], abs=1e-9)


@needs_params
def test_gate_does_not_import_torch_or_sklearn():
    """The runtime path must stay pure NumPy."""
    src = Path("gate/gate.py").read_text() + Path("gate/metrics.py").read_text()
    for banned in ("import torch", "import sklearn", "from torch", "from sklearn"):
        assert banned not in src, f"runtime gate must not contain {banned!r}"
