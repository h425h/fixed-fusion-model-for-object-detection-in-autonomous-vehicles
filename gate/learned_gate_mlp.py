"""
Learned gate: a small MLP with one hidden layer, exactly as specified in the
project brief, mapping the team's 5 raw indicators (src/gating.py::raw_measures)
to alpha - a genuinely different test from everything tried previously:

  - logistic regression / random forest (Sept-Oct): predicted a BINARY
    win/loss label (which single-modality detector scored higher F1).
    Failed sequence-held-out validation (AUC ~0.45-0.55, R^2 negative for RGB).
  - this MLP: regresses a CONTINUOUS target,
        target_alpha = rgb_f1 / (rgb_f1 + evt_f1)   (0.5 when both are 0)
    i.e. "how much more should RGB be trusted, in proportion to its actual
    measured advantage this frame" rather than "who won". Never tested before
    in this investigation.

Architecture: Linear(5 -> H) -> ReLU -> Linear(H -> 1) -> Sigmoid, H small
(default 8) per "small MLP with one hidden layer, lightweight at inference".
Trained with GroupKFold by sequence (never by frame) so the reported score is
an honest held-out estimate, matching every other test in this investigation.

This is a diagnostic CPU-only fit on cached features to establish whether the
continuous-target reframing finds signal the binary-target tests missed,
BEFORE committing GPU time to wiring it into src/fusion.py / src/train.py
for an end-to-end detection-loss evaluation.

Usage:
    python3 -m gate.learned_gate_mlp --run runs/gate_calibration_YYYYmmdd_HHMMSS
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
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold

FEATURES = ["brightness", "clip_fraction", "contrast", "density", "polarity_balance"]
SEED = 1337


class GateMLP(nn.Module):
    """Exactly: Linear -> ReLU -> Linear -> Sigmoid. One hidden layer."""

    def __init__(self, n_in: int = 5, n_hidden: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def load_data(run: Path, source: str = "team_indicators.csv"):
    rows = list(csv.DictReader((run / "calibration" / source).open()))
    X = np.array([[float(r[f]) for f in FEATURES] for r in rows], dtype=np.float32)
    rgb_f1 = np.array([float(r["rgb_f1"]) for r in rows], dtype=np.float32)
    evt_f1 = np.array([float(r["evt_f1"]) for r in rows], dtype=np.float32)
    denom = rgb_f1 + evt_f1
    target = np.where(denom > 0, rgb_f1 / np.maximum(denom, 1e-8), 0.5).astype(np.float32)
    groups = np.array([r["sequence"] for r in rows])
    is_night = np.array([int(r["is_night"]) for r in rows])
    return X, target, groups, is_night, rows


def train_fold(X_tr, y_tr, X_val, y_val, n_hidden, epochs, lr, weight_decay, seed):
    torch.manual_seed(seed)
    mean = X_tr.mean(axis=0, keepdims=True)
    std = X_tr.std(axis=0, keepdims=True) + 1e-8
    X_tr_n = (X_tr - mean) / std
    X_val_n = (X_val - mean) / std

    model = GateMLP(n_in=X_tr.shape[1], n_hidden=n_hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    Xtr_t = torch.from_numpy(X_tr_n)
    ytr_t = torch.from_numpy(y_tr)
    Xval_t = torch.from_numpy(X_val_n)

    best_val_loss = float("inf")
    best_state = None
    patience, bad_epochs = 30, 0

    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        pred = model(Xtr_t)
        loss = loss_fn(pred, ytr_t)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(Xval_t).numpy()
            val_loss = float(np.mean((val_pred - y_val) ** 2))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_pred = model(Xval_t).numpy()
    return model, val_pred, mean, std


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def spearman(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--hidden", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--source", default="team_indicators.csv",
                     help="held-out: team_indicators.csv (default). "
                          "in-sample, NOT held out: team_indicators_table_insample.csv")
    args = ap.parse_args()

    run = Path(args.run)
    X, target, groups, is_night, rows = load_data(run, args.source)
    if args.source != "team_indicators.csv":
        print("\n*** WARNING: this source was NOT excluded from model training. ***")
        print("*** Any result here reflects in-sample / seen-data behaviour,   ***")
        print("*** not genuine generalisation. Do not compare directly to the ***")
        print("*** held-out numbers without this caveat.                      ***\n")
    print(f"n={len(X)} frames, {len(set(groups))} sequences, features={FEATURES}")
    print(f"target_alpha: mean={target.mean():.4f} std={target.std():.4f} "
          f"min={target.min():.4f} max={target.max():.4f}")

    gkf = GroupKFold(n_splits=args.n_splits)
    oof_pred = np.full(len(X), np.nan, dtype=np.float32)
    fold_r2 = []

    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X, target, groups)):
        _, val_pred, _, _ = train_fold(
            X[tr_idx], target[tr_idx], X[val_idx], target[val_idx],
            n_hidden=args.hidden, epochs=args.epochs, lr=args.lr,
            weight_decay=args.weight_decay, seed=SEED + fold,
        )
        oof_pred[val_idx] = val_pred
        fold_r2.append(r2_score(target[val_idx], val_pred))
        val_seqs = sorted(set(groups[val_idx]))
        print(f"  fold {fold}: held-out seqs={val_seqs}, n={len(val_idx)}, "
              f"R2={fold_r2[-1]:.4f}")

    held_out_r2 = r2_score(target, oof_pred)
    baseline_mae = float(np.mean(np.abs(target - target.mean())))
    model_mae = float(np.mean(np.abs(target - oof_pred)))

    print(f"\n{'='*70}")
    print(f"HELD-OUT RESULTS (5-fold GroupKFold by sequence)")
    print(f"{'='*70}")
    print(f"R^2 (pooled across folds):       {held_out_r2:+.4f}")
    print(f"mean per-fold R^2:                {np.mean(fold_r2):+.4f}  (std {np.std(fold_r2):.4f})")
    print(f"MAE (model):                      {model_mae:.4f}")
    print(f"MAE (always predict mean={target.mean():.3f}):  {baseline_mae:.4f}")
    print(f"Spearman(predicted alpha, true target_alpha):  {spearman(oof_pred, target):+.4f}")

    # does the learned alpha correlate with which modality actually wins, as
    # a sanity check against the earlier binary-label tests
    rgb_wins = np.array([float(r["rgb_f1"]) >= float(r["evt_f1"]) for r in rows])
    acc_at_half = float(np.mean((oof_pred >= 0.5) == rgb_wins))
    always_rgb_acc = float(np.mean(rgb_wins))
    print(f"\nthresholding predicted alpha at 0.5 as a binary win/loss call:")
    print(f"  accuracy: {acc_at_half:.4f}   (always-predict-RGB baseline: {always_rgb_acc:.4f})")

    # night vs day breakdown
    for label, mask in [("day", is_night == 0), ("night", is_night == 1)]:
        if mask.sum() < 10:
            continue
        r2_sub = r2_score(target[mask], oof_pred[mask])
        print(f"  {label} (n={int(mask.sum())}): R^2={r2_sub:+.4f}")

    # -------------------------------------------------------- final fit for export
    print(f"\ntraining final model on ALL data for export...")
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-8
    torch.manual_seed(SEED)
    final_model = GateMLP(n_in=X.shape[1], n_hidden=args.hidden)
    opt = torch.optim.Adam(final_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()
    X_n = (X - mean) / std
    X_t = torch.from_numpy(X_n)
    y_t = torch.from_numpy(target)
    for epoch in range(args.epochs):
        final_model.train()
        opt.zero_grad()
        loss = loss_fn(final_model(X_t), y_t)
        loss.backward()
        opt.step()

    n_params = sum(p.numel() for p in final_model.parameters())
    print(f"final model params: {n_params} (tiny; inference is microseconds on CPU)")

    export = {
        "features": FEATURES,
        "feature_mean": mean.flatten().tolist(),
        "feature_std": std.flatten().tolist(),
        "hidden_units": args.hidden,
        "held_out_r2": held_out_r2,
        "state_dict": {k: v.tolist() for k, v in final_model.state_dict().items()},
        "n_params": n_params,
        "target_definition": "rgb_f1 / (rgb_f1 + evt_f1), 0.5 if both zero",
        "trained_on_n_frames": len(X),
        "cv_scheme": f"GroupKFold(n_splits={args.n_splits}) by sequence",
    }
    out_json = run / "calibration" / "learned_gate_mlp.json"
    out_json.write_text(json.dumps(export, indent=2))
    print(f"wrote {out_json}")

    # -------------------------------------------------------------- figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].scatter(target, oof_pred, s=3, alpha=0.15, c="#3a6ea5")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("target alpha = rgb_f1/(rgb_f1+evt_f1)")
    axes[0].set_ylabel("MLP predicted alpha (held-out)")
    axes[0].set_title(f"Held-out R² = {held_out_r2:+.3f}")
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.02)

    axes[1].hist(oof_pred[rgb_wins], bins=40, alpha=0.6, label="RGB actually won", color="#3a6ea5")
    axes[1].hist(oof_pred[~rgb_wins], bins=40, alpha=0.6, label="Event actually won", color="#d9534f")
    axes[1].axvline(0.5, color="k", ls="--", lw=1)
    axes[1].set_xlabel("MLP predicted alpha (held-out)")
    axes[1].set_ylabel("frame count")
    axes[1].set_title("Does predicted alpha separate actual winners?")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    out_png = run / "figures" / "learned_gate_mlp_holdout.png"
    out_png.parent.mkdir(exist_ok=True)
    fig.savefig(out_png, dpi=150)
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
