"""
SHAP analysis: trains a RandomForestRegressor on ALL features we've tried
tonight (c, g, d, f, mean_Y, n_gt, box_diag_median) to predict RGB's OWN
localization recall directly (a continuous target, not the noisy binary
win/loss label from Sept) - the cleanest target we've used all session.

This answers a sharper version of what the whole night has been circling:
across every feature tried, including interactions a tree model can find
that a hand-built additive formula cannot, is there ANY exploitable
structure? SHAP values show not just "which feature matters" (that's just
feature_importances_) but HOW each feature's effect depends on its OWN value
AND on interactions - the thing none of tonight's hand-built formulas could
capture, since they only combined terms additively.

Sequence-held-out (GroupKFold) throughout, same discipline as every other
check tonight - an in-sample R^2 would be meaningless after everything we've
seen about sequence generalisation.

Usage:
    python3 -m gate.shap_analysis --run runs/gate_calibration_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import argparse
import csv
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gate.io import find_sequence

warnings.filterwarnings("ignore")


def box_diag_median(tracks, width=640, height=480):
    if len(tracks) == 0:
        return np.nan
    x1 = np.clip(tracks["x"].astype(np.float64), 0, width)
    y1 = np.clip(tracks["y"].astype(np.float64), 0, height)
    x2 = np.clip(tracks["x"] + tracks["w"], 0, width)
    y2 = np.clip(tracks["y"] + tracks["h"], 0, height)
    w, h = x2 - x1, y2 - y1
    keep = (w > 0) & (h > 0)
    if not keep.any():
        return np.nan
    return float(np.median(np.hypot(w[keep], h[keep])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--target", choices=["rgb_recall", "evt_recall"], default="rgb_recall")
    args = ap.parse_args()

    import shap
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GroupKFold

    run = Path(args.run)
    rows = list(csv.DictReader((run / "calibration/density_vs_loc_recall_full.csv").open()))
    print(f"loaded {len(rows)} frames, target={args.target}\n")

    c = np.array([float(r["c"]) for r in rows])
    g = np.array([float(r["g"]) for r in rows])
    d = np.array([float(r["d"]) for r in rows])
    f = np.array([float(r["f"]) for r in rows])
    mean_y = np.array([float(r["mean_Y"]) for r in rows])
    n_gt = np.array([int(r["n_gt"]) for r in rows])
    seq = np.array([r["sequence"] for r in rows])

    print("computing box_diag_median (reusing earlier result if available)...")
    cache_path = run / "calibration" / "box_diag_median_cache.csv"
    if cache_path.exists():
        cached = {(r["sequence"], r["frame_idx"]): float(r["box_diag_median"])
                  for r in csv.DictReader(cache_path.open())}
        box = np.array([cached.get((r["sequence"], r["frame_idx"]), np.nan) for r in rows])
        print(f"  loaded from cache: {np.isfinite(box).sum()}/{len(box)}")
    else:
        seq_cache = {}
        box = np.full(len(rows), np.nan)
        for i, r in enumerate(rows):
            sname = r["sequence"]
            if sname not in seq_cache:
                try:
                    seq_cache[sname] = find_sequence(sname)
                except FileNotFoundError:
                    seq_cache[sname] = None
            s = seq_cache[sname]
            if s is None:
                continue
            box[i] = box_diag_median(s.boxes_for_frame(int(r["frame_idx"])))
        for s in seq_cache.values():
            if s is not None:
                s.close()
        with open(cache_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["sequence", "frame_idx", "box_diag_median"])
            for r, b in zip(rows, box):
                w.writerow([r["sequence"], r["frame_idx"], b if np.isfinite(b) else ""])
        print(f"  computed and cached: {np.isfinite(box).sum()}/{len(box)}")

    y = np.array([float(r[args.target]) for r in rows])
    box_filled = np.where(np.isfinite(box), box, np.nanmedian(box))

    feature_names = ["c", "g", "d", "f", "mean_Y", "n_gt", "box_diag_median"]
    X = np.column_stack([c, g, d, f, mean_y, n_gt, box_filled])

    # ---------------------------------------------------- sequence-held-out R^2
    print("\n" + "=" * 78)
    print("SEQUENCE-HELD-OUT PERFORMANCE (GroupKFold=5)")
    print("=" * 78)
    gkf = GroupKFold(n_splits=5)
    oof_pred = np.full(len(y), np.nan)
    for tr, te in gkf.split(X, y, seq):
        m = RandomForestRegressor(n_estimators=300, max_depth=6, random_state=1337, n_jobs=-1)
        m.fit(X[tr], y[tr])
        oof_pred[te] = m.predict(X[te])

    ss_res = np.sum((y - oof_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    baseline_pred = np.full(len(y), y.mean())  # "always predict the mean" baseline
    print(f"held-out R^2 (RandomForest, all 7 features): {r2:.4f}")
    print(f"  (0 = no better than always predicting the mean; negative = worse than that)")
    mae = np.mean(np.abs(y - oof_pred))
    mae_baseline = np.mean(np.abs(y - y.mean()))
    print(f"held-out MAE: {mae:.4f}  vs always-predict-mean MAE: {mae_baseline:.4f}")

    # ---------------------------------------------------- SHAP on a full-data fit
    # (SHAP values here describe what the model learned about the relationship,
    # not a leakage-free prediction - the R^2 above is the honest generalisation
    # number; this is a diagnostic on STRUCTURE, same purpose as feature_importances_
    # but richer)
    print("\n" + "=" * 78)
    print("SHAP VALUES (fit on all data, for interpretation only - R^2 above is the real test)")
    print("=" * 78)
    model_full = RandomForestRegressor(n_estimators=300, max_depth=6, random_state=1337, n_jobs=-1)
    model_full.fit(X, y)

    explainer = shap.TreeExplainer(model_full)
    shap_values = explainer.shap_values(X)

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    ranked = sorted(zip(feature_names, mean_abs_shap), key=lambda t: -t[1])
    print(f"\n{'feature':<18}{'mean |SHAP|':>14}  (impact on predicted recall, averaged over all frames)")
    print("-" * 60)
    for name, val in ranked:
        print(f"{name:<18}{val:>14.5f}")

    # ---------------------------------------------------- figures
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=170)

    order = np.argsort(mean_abs_shap)[::-1]
    axes[0].barh([feature_names[i] for i in order][::-1], mean_abs_shap[order][::-1], color="#2f6fb5")
    axes[0].set_xlabel("mean |SHAP value|")
    axes[0].set_title(f"Feature importance (SHAP) for predicting {args.target}",
                      fontsize=11, weight="bold")
    for s in ("top", "right"):
        axes[0].spines[s].set_visible(False)

    top_feat_idx = feature_names.index(ranked[0][0])
    sc = axes[1].scatter(X[:, top_feat_idx], shap_values[:, top_feat_idx],
                         c=X[:, feature_names.index("d")], cmap="viridis", s=4, alpha=0.4)
    cb = fig.colorbar(sc, ax=axes[1]); cb.set_label("d (event density)", fontsize=9)
    axes[1].axhline(0, color="#999", lw=1, ls="--")
    axes[1].set_xlabel(ranked[0][0])
    axes[1].set_ylabel(f"SHAP value (impact on predicted {args.target})")
    axes[1].set_title(f"Top feature's effect, coloured by d (interaction check)",
                      fontsize=11, weight="bold")
    for s in ("top", "right"):
        axes[1].spines[s].set_visible(False)

    fig.suptitle(f"SHAP analysis: target={args.target}  |  held-out R²={r2:.4f}  |  n={len(rows):,}",
                fontsize=13, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = run / "figures" / f"shap_{args.target}.png"
    fig.savefig(out_png, facecolor="white", bbox_inches="tight")
    print(f"\nwrote {out_png}")


if __name__ == "__main__":
    main()
