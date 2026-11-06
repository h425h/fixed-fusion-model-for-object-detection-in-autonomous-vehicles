"""
Stage 3 figures: metric distributions, CV stability, baseline comparison,
reliability curves, and alpha distributions.

Usage:
    python3 -m gate.figures --run runs/gate_calibration_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FEATURES = ["c", "g", "d", "f"]
LABELS = {
    "c": "clipped fraction  c",
    "g": "contrast range  g  (grey levels)",
    "d": "event density  d  (events/pixel)",
    "f": "signal fraction  f",
}
RGB_COL, EVT_COL = "#2f6fb5", "#c0392b"


def load(run: Path):
    rows = list(csv.DictReader((run / "calibration/table.csv").open()))
    fit = json.loads((run / "calibration/fit_summary.json").read_text())
    folds = list(csv.DictReader((run / "calibration/cv_folds.csv").open()))
    preds = list(csv.DictReader((run / "calibration/cv_predictions.csv").open()))
    return rows, fit, folds, preds


def fig_distributions(rows, out: Path):
    """Histograms of each metric, split by which model won."""
    y = np.array([int(float(r["label"])) for r in rows])
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=200)
    for ax, f in zip(axes.flat, FEATURES):
        v = np.array([float(r[f]) for r in rows])
        lo, hi = np.percentile(v, [0.5, 99.5])
        bins = np.linspace(lo, hi, 60)
        ax.hist(v[y == 1], bins=bins, alpha=0.65, color=RGB_COL,
                label=f"RGB won (n={int((y==1).sum()):,})", density=True)
        ax.hist(v[y == 0], bins=bins, alpha=0.65, color=EVT_COL,
                label=f"event won (n={int((y==0).sum()):,})", density=True)
        ax.set_xlabel(LABELS[f], fontsize=9.5)
        ax.set_ylabel("density", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=8, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Calibration-set metric distributions, split by winner",
                 fontsize=13, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out / "metric_distributions.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def fig_night_day(rows, out: Path):
    night = np.array([int(float(r["is_night"])) for r in rows])
    if night.sum() == 0:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=200)
    for ax, f in zip(axes.flat, FEATURES):
        v = np.array([float(r[f]) for r in rows])
        lo, hi = np.percentile(v, [0.5, 99.5])
        bins = np.linspace(lo, hi, 60)
        ax.hist(v[night == 0], bins=bins, alpha=0.6, color="#e0a030",
                label=f"day (n={int((night==0).sum()):,})", density=True)
        ax.hist(v[night == 1], bins=bins, alpha=0.7, color="#34495e",
                label=f"night (n={int((night==1).sum()):,})", density=True)
        ax.set_xlabel(LABELS[f], fontsize=9.5); ax.tick_params(labelsize=8)
        ax.legend(fontsize=8, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Metric distributions: day vs night", fontsize=13, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out / "metric_distributions_day_night.png",
                facecolor="white", bbox_inches="tight")
    plt.close(fig)


def fig_cv_stability(folds, feats, out: Path):
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
    xs = np.arange(len(feats))
    for k, fold in enumerate(folds):
        vals = [float(fold[f"b_{f}"]) for f in feats]
        ax.scatter(xs + (k - len(folds) / 2) * 0.012, vals, s=26, alpha=0.55,
                   color="#7f8c8d", zorder=3,
                   label="per-fold" if k == 0 else None)
    for i, f in enumerate(feats):
        v = np.array([float(fold[f"b_{f}"]) for fold in folds])
        ax.plot([i - 0.22, i + 0.22], [v.mean()] * 2, color="#c0392b", lw=2.6,
                zorder=4, label="mean" if i == 0 else None)
    ax.axhline(0, color="#333", lw=1.1, ls="--", zorder=2)
    ax.set_xticks(xs); ax.set_xticklabels([f"b_{f}" for f in feats], fontsize=11)
    ax.set_ylabel("coefficient", fontsize=10)
    ax.set_title("Coefficient stability across held-out sequences",
                 fontsize=12.5, weight="bold")
    ax.legend(fontsize=9, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#eee", lw=0.8, zorder=0)
    fig.tight_layout()
    fig.savefig(out / "cv_stability.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def fig_reliability(fit, out: Path):
    fig, ax = plt.subplots(figsize=(6, 5.6), dpi=200)
    ax.plot([0, 1], [0, 1], ls="--", color="#888", lw=1.2, label="perfect")
    for key, name, col in (("reliability_fitted", "fitted gate", RGB_COL),
                           ("reliability_handset", "hand-set (Baseline C)", EVT_COL)):
        pts = fit.get(key, [])
        if not pts:
            continue
        ax.plot([p["mean_pred"] for p in pts], [p["frac_pos"] for p in pts],
                "o-", color=col, lw=2.2, ms=6, label=name)
    ax.set_xlabel("predicted P(RGB wins)", fontsize=10)
    ax.set_ylabel("observed fraction RGB won", fontsize=10)
    ax.set_title("Reliability (calibration) curve", fontsize=12.5, weight="bold")
    ax.legend(fontsize=9, frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#eee", lw=0.8)
    fig.tight_layout()
    fig.savefig(out / "reliability_curve.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def fig_alpha_distributions(preds, out: Path):
    a_fit = np.array([float(r["alpha_fitted_oof"]) for r in preds])
    a_hand = np.array([float(r["alpha_handset"]) for r in preds])
    night = np.array([int(float(r["is_night"])) for r in preds])

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=200)
    bins = np.linspace(0, 1, 60)
    axes[0].hist(a_fit, bins=bins, color=RGB_COL, alpha=0.8)
    axes[0].set_title("fitted gate (held-out)", fontsize=11, weight="bold")
    axes[1].hist(a_hand, bins=bins, color=EVT_COL, alpha=0.8)
    axes[1].set_title("hand-set Baseline C", fontsize=11, weight="bold")
    for ax in axes[:2]:
        ax.set_xlabel(r"$\alpha$  (RGB weight)", fontsize=10)
        ax.set_ylabel("frames", fontsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    axes[2].scatter(a_hand[night == 0], a_fit[night == 0], s=3, alpha=0.18,
                    color="#e0a030", label="day")
    axes[2].scatter(a_hand[night == 1], a_fit[night == 1], s=3, alpha=0.28,
                    color="#34495e", label="night")
    axes[2].plot([0, 1], [0, 1], ls="--", color="#666", lw=1.1)
    axes[2].set_xlabel(r"hand-set $\alpha$", fontsize=10)
    axes[2].set_ylabel(r"fitted $\alpha$", fontsize=10)
    axes[2].set_title("agreement", fontsize=11, weight="bold")
    axes[2].legend(fontsize=8, frameon=False, markerscale=3)
    for s in ("top", "right"):
        axes[2].spines[s].set_visible(False)
    r = float(np.corrcoef(a_hand, a_fit)[0, 1])
    axes[2].text(0.04, 0.95, f"r = {r:.3f}", transform=axes[2].transAxes,
                 fontsize=10, va="top")
    fig.suptitle(r"$\alpha$ distributions: fitted vs hand-set",
                 fontsize=13, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out / "alpha_distributions.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def fig_baselines(fit, out: Path):
    comp = fit["comparison"]
    names = list(comp.keys())
    metrics = ["accuracy", "roc_auc", "log_loss", "brier"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), dpi=200)
    cols = ["#c0392b", "#7f8c8d", "#95a5a6", "#2f6fb5"]
    for ax, m in zip(axes, metrics):
        vals = [comp[n].get(m, np.nan) for n in names]
        ax.barh(range(len(names)), vals, color=cols, height=0.62)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([n.replace("baseline_", "").replace("_", " ") for n in names],
                           fontsize=8.5)
        ax.invert_yaxis()
        ax.set_title(m, fontsize=11, weight="bold")
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(v, i, f" {v:.4f}", va="center", fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Fitted gate vs baselines (held-out predictions)",
                 fontsize=13, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(out / "baseline_comparison.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    out = run / "figures"
    out.mkdir(parents=True, exist_ok=True)

    rows, fit, folds, preds = load(run)
    feats = json.loads((run / "gate_params.json").read_text())["features_used"]

    fig_distributions(rows, out)
    fig_night_day(rows, out)
    fig_cv_stability(folds, feats, out)
    fig_reliability(fit, out)
    fig_alpha_distributions(preds, out)
    fig_baselines(fit, out)
    print("wrote figures to", out)
    for p in sorted(out.glob("*.png")):
        print("  ", p.name)


if __name__ == "__main__":
    main()
