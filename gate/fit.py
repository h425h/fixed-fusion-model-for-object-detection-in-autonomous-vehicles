"""
Stage 3 — fit, cross-validate, compare against baselines, freeze.

Everything here is offline. The output is gate_params.json, which the runtime
gate reads; no sklearn object is ever pickled or shipped.

Usage:
    python3 -m gate.fit --run runs/gate_calibration_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SEED = 1337
FEATURES = ["c", "g", "d", "f"]
ALPHA_CLAMP = (0.1, 0.9)

# Hand-set reference gate (Baseline C), exactly as specified in the brief.
HANDSET = {
    "c": (0.30, 0.08, -1),   # flipped: higher is worse
    "g": (40.0, 15.0, +1),
    "d": (0.02, 0.01, +1),
    "f": (0.50, 0.10, +1),
}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def load_table(path: Path):
    rows = list(csv.DictReader(path.open()))
    num = lambda k, cast=float: np.array([cast(r[k]) for r in rows])
    X = np.column_stack([num(f) for f in FEATURES])
    return {
        "rows": rows,
        "X": X,
        "y": num("label", lambda v: int(float(v))).astype(int),
        "groups": np.array([r["sequence"] for r in rows]),
        "is_night": num("is_night", lambda v: int(float(v))).astype(int),
        "rgb_f1": num("rgb_f1"),
        "evt_f1": num("evt_f1"),
    }


def handset_alpha(X):
    """Baseline C: product-of-sigmoids gate with hand-chosen constants."""
    r = {}
    for i, name in enumerate(FEATURES):
        m0, s, sign = HANDSET[name]
        r[name] = sigmoid(sign * (X[:, i] - m0) / s)
    r_rgb = r["c"] * r["g"]
    r_evt = r["d"] * r["f"]
    alpha = 2 * r_rgb / (2 * r_rgb + r_evt + 1e-12)
    return np.clip(alpha, *ALPHA_CLAMP)


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def log_loss_safe(y, p, eps=1e-15):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def roc_auc(y, p):
    """Rank-based AUC; handles ties via average ranks."""
    if len(np.unique(y)) < 2:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), float)
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def reliability_curve(y, p, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum():
            out.append({"bin_lo": float(lo), "bin_hi": float(hi),
                        "n": int(m.sum()), "mean_pred": float(p[m].mean()),
                        "frac_pos": float(y[m].mean())})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--features", default=",".join(FEATURES),
                    help="comma-separated subset to fit on")
    ap.add_argument("--d-transform", choices=["none", "log"], default="none")
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    run = Path(args.run)
    calib = run / "calibration"
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(run / "run.log", mode="a"), logging.StreamHandler()],
    )
    log = logging.getLogger("fit")
    log.info("=== Stage 3: fit / cross-validate / freeze ===")

    feats = args.features.split(",")
    data = load_table(calib / "table.csv")
    X_all, y, groups = data["X"], data["y"], data["groups"]

    if args.d_transform == "log":
        di = FEATURES.index("d")
        X_all = X_all.copy()
        X_all[:, di] = np.log(X_all[:, di] + 1e-6)
        log.info("applied log transform to d")

    cols = [FEATURES.index(f) for f in feats]
    X = X_all[:, cols]
    log.info("features=%s  n=%d  rgb_wins=%.1f%%", feats, len(y), 100 * y.mean())

    mean, std = X.mean(0), X.std(0)
    std = np.where(std < 1e-12, 1.0, std)
    Z = (X - mean) / std

    # ------------------------------------------------------------- full fit
    clf = LogisticRegression(solver="lbfgs", C=1.0, random_state=SEED, max_iter=1000)
    clf.fit(Z, y)
    b0, coefs = float(clf.intercept_[0]), clf.coef_[0]
    log.info("intercept=%.4f  " + "  ".join(f"b_{f}=%.4f" for f in feats),
             b0, *coefs)

    # C sensitivity
    c_sens = {}
    for C in (0.1, 1.0, 10.0):
        m = LogisticRegression(solver="lbfgs", C=C, random_state=SEED, max_iter=1000).fit(Z, y)
        c_sens[str(C)] = {"intercept": float(m.intercept_[0]),
                          **{f: float(v) for f, v in zip(feats, m.coef_[0])}}

    # sign check: expected b_c<0, b_g>0, b_d<0, b_f<0
    expected = {"c": -1, "g": +1, "d": -1, "f": -1}
    signs = {f: {"coef": float(v), "expected": expected[f],
                 "ok": bool(np.sign(v) == expected[f])}
             for f, v in zip(feats, coefs)}
    for f, s in signs.items():
        log.info("sign %s: coef=%+.4f expected=%+d %s", f, s["coef"], s["expected"],
                 "OK" if s["ok"] else "*** UNEXPECTED ***")

    # ----------------------------------------------------- cross-validation
    uniq = np.unique(groups)
    n_splits = len(uniq) if len(uniq) < 15 else 5
    scheme = "leave-one-sequence-out" if n_splits == len(uniq) else "GroupKFold(5)"
    log.info("CV: %s over %d sequences", scheme, len(uniq))

    gkf = GroupKFold(n_splits=n_splits)
    fold_rows, oof = [], np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(gkf.split(Z, y, groups)):
        m = LogisticRegression(solver="lbfgs", C=1.0, random_state=SEED, max_iter=1000)
        m.fit(Z[tr], y[tr])
        oof[te] = m.predict_proba(Z[te])[:, 1]
        held = sorted(set(groups[te]))
        fold_rows.append({"fold": k, "held_out": "|".join(held), "n_test": len(te),
                          "intercept": float(m.intercept_[0]),
                          **{f"b_{f}": float(v) for f, v in zip(feats, m.coef_[0])},
                          "test_acc": float(((oof[te] >= 0.5).astype(int) == y[te]).mean())})

    with open(calib / "cv_folds.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fold_rows[0].keys()))
        w.writeheader(); w.writerows(fold_rows)

    stability = {}
    for f in feats:
        v = np.array([r[f"b_{f}"] for r in fold_rows])
        stability[f] = {"mean": float(v.mean()), "std": float(v.std()),
                        "min": float(v.min()), "max": float(v.max()),
                        "sign_flips": bool(np.any(np.sign(v) != np.sign(v[0])))}
        log.info("stability %s: mean=%+.4f std=%.4f range=[%+.4f, %+.4f] flips=%s",
                 f, v.mean(), v.std(), v.min(), v.max(), stability[f]["sign_flips"])

    # -------------------------------------------------------- baselines
    alpha_hand = handset_alpha(X_all)
    intercept_only = np.full(len(y), y.mean())
    preds = {
        "fitted_gate": oof,
        "baseline_A_always_rgb": np.ones(len(y)),
        "baseline_B_intercept": intercept_only,
        "baseline_C_handset": alpha_hand,
    }
    comparison = {}
    for name, p in preds.items():
        comparison[name] = {
            "accuracy": float(((p >= 0.5).astype(int) == y).mean()),
            "roc_auc": roc_auc(y, p),
            "log_loss": log_loss_safe(y, p),
            "brier": brier(y, p),
        }
        for tag, m in (("day", data["is_night"] == 0), ("night", data["is_night"] == 1)):
            if m.sum():
                comparison[name][f"accuracy_{tag}"] = float(
                    ((p[m] >= 0.5).astype(int) == y[m]).mean())
                comparison[name][f"roc_auc_{tag}"] = roc_auc(y[m], p[m])
        log.info("%-24s acc=%.4f auc=%.4f logloss=%.4f brier=%.4f",
                 name, comparison[name]["accuracy"], comparison[name]["roc_auc"],
                 comparison[name]["log_loss"], comparison[name]["brier"])

    with open(calib / "cv_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sequence", "frame_idx", "label", "is_night",
                    "alpha_fitted_oof", "alpha_handset"])
        for r, a, h in zip(data["rows"], oof, alpha_hand):
            w.writerow([r["sequence"], r["frame_idx"], r["label"], r["is_night"],
                        f"{a:.6f}", f"{h:.6f}"])

    # ------------------------------------------------------------- freeze
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    table_sha = hashlib.sha256((calib / "table.csv").read_bytes()).hexdigest()

    params = {
        "version": "1.0.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "calibration_split": "held-out comparison set (13 seq) + zurich_city_09_c (val, night)",
        "calibration_sequences": sorted(uniq.tolist()),
        "n_frames": int(len(y)),
        "confidence_threshold": 0.25,
        "iou_threshold": 0.5,
        "rgb_checkpoint": "models_new/rgb/best.pt",
        "event_checkpoint": "models_new/event/best.pt",
        "detector_arch": "yolo26s",
        "metric_config": {"luma_low": 10, "luma_high": 245, "p_low": 10,
                          "p_high": 90, "neighbourhood": "3x3_excl_centre"},
        "features_used": feats,
        "feature_transform": {"d": args.d_transform},
        "standardise": {f: {"mean": float(mean[i]), "std": float(std[i])}
                        for i, f in enumerate(feats)},
        "intercept": b0,
        "coefficients": {f: float(v) for f, v in zip(feats, coefs)},
        "alpha_clamp": list(ALPHA_CLAMP),
        "sha256_of_table_csv": table_sha,
    }
    out = run / "gate_params.json"
    out.write_text(json.dumps(params, indent=2))
    params_sha = hashlib.sha256(out.read_bytes()).hexdigest()
    log.info("wrote gate_params.json  sha256=%s", params_sha)

    (calib / "fit_summary.json").write_text(json.dumps({
        "signs": signs, "stability": stability, "cv_scheme": scheme,
        "C_sensitivity": c_sens, "comparison": comparison,
        "reliability_fitted": reliability_curve(y, oof),
        "reliability_handset": reliability_curve(y, alpha_hand),
        "gate_params_sha256": params_sha,
    }, indent=2))
    log.info("wrote fit_summary.json")


if __name__ == "__main__":
    main()
