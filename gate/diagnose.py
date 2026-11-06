"""
Diagnostic pass: does ANY cheap per-frame feature separate "RGB wins" from
"event wins"? Answers the question before committing to a gate architecture.

Reuses the existing calibration table (c, g, d, f + label), adds a handful of
new GT-derived and event-derived candidate features that cost nothing extra
(no model inference), and reports single-variable and multivariate
separability on a stratified subset.

This is read-only diagnosis - it does not fit or freeze a gate.

Usage:
    python3 -m gate.diagnose --run runs/gate_calibration_YYYYmmdd_HHMMSS \
        --n-per-sequence 230
"""

from __future__ import annotations

import argparse
import csv
import warnings
from pathlib import Path

import numpy as np

from gate.io import find_sequence

warnings.filterwarnings("ignore")

EXISTING_FEATURES = ["c", "g", "d", "f"]
NEW_FEATURES = [
    "box_diag_median", "box_diag_min", "n_gt",
    "frac_pedestrian", "frac_small_class",
    "ev_centroid_spread", "ev_per_box_px",
]
ALL_FEATURES = EXISTING_FEATURES + NEW_FEATURES

# pedestrian=0, rider=1, bicycle=5, motorcycle=6 -> small/vulnerable classes
SMALL_CLASS_IDS = {0, 1, 5, 6}


def box_features(tracks: np.ndarray, width=640, height=480) -> dict:
    """Cheap GT-derived features: no model, just the labels already on disk."""
    if len(tracks) == 0:
        return {"box_diag_median": np.nan, "box_diag_min": np.nan, "n_gt": 0,
                "frac_pedestrian": np.nan, "frac_small_class": np.nan}
    x1 = np.clip(tracks["x"].astype(np.float64), 0, width)
    y1 = np.clip(tracks["y"].astype(np.float64), 0, height)
    x2 = np.clip(tracks["x"] + tracks["w"], 0, width)
    y2 = np.clip(tracks["y"] + tracks["h"], 0, height)
    w, h = x2 - x1, y2 - y1
    keep = (w > 0) & (h > 0)
    if not keep.any():
        return {"box_diag_median": np.nan, "box_diag_min": np.nan, "n_gt": 0,
                "frac_pedestrian": np.nan, "frac_small_class": np.nan}
    diag = np.hypot(w[keep], h[keep])
    cls = tracks["class_id"][keep]
    return {
        "box_diag_median": float(np.median(diag)),
        "box_diag_min": float(np.min(diag)),
        "n_gt": int(keep.sum()),
        "frac_pedestrian": float(np.mean(cls == 0)),
        "frac_small_class": float(np.mean(np.isin(cls, list(SMALL_CLASS_IDS)))),
    }


def event_motion_features(events: dict, width=640, height=480) -> dict:
    """
    Crude, free motion proxies from the raw event cloud (no optical flow model):
      - centroid spread: std of event (x,y) positions, pooled -> large when
        events are scattered across the frame (fast ego-motion / many movers),
        small when events cluster (one slow object, or near-empty window).
      - events per unit of GT box area: how much event signal typically lands
        on labelled objects vs background - a proxy for "do events trace the
        objects or just the background clutter".
    """
    x = np.asarray(events["x"], dtype=np.float64)
    y = np.asarray(events["y"], dtype=np.float64)
    if x.size < 2:
        return {"ev_centroid_spread": 0.0}
    spread = float(np.sqrt(x.var() + y.var()))
    return {"ev_centroid_spread": spread}


def ev_per_box(events: dict, tracks: np.ndarray, width=640, height=480) -> float:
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
    ex = np.asarray(events["x"]); ey = np.asarray(events["y"])
    if ex.size == 0:
        return 0.0
    total_ev_in_boxes = 0
    total_area = 0.0
    for xi1, yi1, xi2, yi2 in zip(x1[keep], y1[keep], x2[keep], y2[keep]):
        inb = (ex >= xi1) & (ex < xi2) & (ey >= yi1) & (ey < yi2)
        total_ev_in_boxes += int(inb.sum())
        total_area += (xi2 - xi1) * (yi2 - yi1)
    return total_ev_in_boxes / total_area if total_area > 0 else np.nan


def mutual_info_binary(x: np.ndarray, y: np.ndarray, n_bins=10) -> float:
    """MI between a continuous feature and the binary label, via equal-frequency binning."""
    mask = np.isfinite(x)
    x, y = x[mask], y[mask]
    if len(x) < 20 or len(np.unique(y)) < 2:
        return np.nan
    edges = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    if len(edges) < 2:
        return 0.0
    bins = np.digitize(x, edges[1:-1])
    mi = 0.0
    n = len(x)
    py = np.array([np.mean(y == 0), np.mean(y == 1)])
    for b in np.unique(bins):
        m = bins == b
        pb = m.mean()
        for yi in (0, 1):
            pxy = np.mean(y[m] == yi) * pb
            if pxy > 0 and py[yi] > 0 and pb > 0:
                mi += pxy * np.log2(pxy / (pb * py[yi]))
    return float(max(mi, 0.0))


def auc_single_feature(x: np.ndarray, y: np.ndarray) -> float:
    """ROC-AUC of using one feature alone (its raw value) as a classifier score."""
    mask = np.isfinite(x)
    x, y = x[mask], y[mask]
    if len(np.unique(y)) < 2:
        return np.nan
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    n_pos = int(y.sum()); n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    auc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(max(auc, 1 - auc))  # direction-agnostic: report separability, not sign


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n-per-sequence", type=int, default=230,
                    help="stratified subsample per sequence (~3000 total across 13-14 seqs)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run = Path(args.run)
    table_path = run / "calibration/table.csv"
    rows = list(csv.DictReader(table_path.open()))
    print(f"loaded {len(rows)} frames from {table_path}")

    by_seq = {}
    for r in rows:
        by_seq.setdefault(r["sequence"], []).append(r)

    rng = np.random.default_rng(1337)
    subset = []
    for seq, rs in by_seq.items():
        idx = rng.choice(len(rs), size=min(args.n_per_sequence, len(rs)), replace=False)
        subset.extend(rs[i] for i in idx)
    print(f"stratified subset: {len(subset)} frames across {len(by_seq)} sequences")

    # cache opened sequences
    seq_cache = {}

    enriched = []
    t0 = __import__("time").time()
    for i, r in enumerate(subset):
        sname = r["sequence"]
        if sname not in seq_cache:
            try:
                seq_cache[sname] = find_sequence(sname)
            except FileNotFoundError:
                seq_cache[sname] = None
        seq = seq_cache[sname]
        if seq is None:
            continue
        fi = int(r["frame_idx"])
        try:
            tracks = seq.boxes_for_frame(fi)
            events = seq.events_for_frame(fi)
        except Exception:
            continue

        feats = {**box_features(tracks)}
        feats.update(event_motion_features(events))
        feats["ev_per_box_px"] = ev_per_box(events, tracks)

        row = dict(r)
        row.update(feats)
        enriched.append(row)
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(subset)}  ({__import__('time').time()-t0:.0f}s)")

    for s in seq_cache.values():
        if s is not None:
            s.close()

    print(f"enriched {len(enriched)} frames in {__import__('time').time()-t0:.0f}s")

    y = np.array([int(float(r["label"])) for r in enriched])
    print(f"\nlabel balance in subset: RGB wins {y.mean()*100:.1f}%  (n={len(y)})")

    # ---------------------------------------------------- single-feature separability
    print(f"\n{'feature':<20}{'AUC':>8}{'MI(bits)':>10}{'n_valid':>9}  interpretation")
    print("-" * 80)
    single_results = {}
    for f in ALL_FEATURES:
        x = np.array([float(r[f]) if r[f] not in ("", "nan") else np.nan for r in enriched])
        auc = auc_single_feature(x, y)
        mi = mutual_info_binary(x, y)
        single_results[f] = {"auc": auc, "mi": mi, "n_valid": int(np.isfinite(x).sum())}
        tag = "near-random" if (np.isnan(auc) or auc < 0.55) else \
              ("weak" if auc < 0.60 else ("moderate" if auc < 0.70 else "strong"))
        print(f"{f:<20}{auc:>8.3f}{mi:>10.4f}{int(np.isfinite(x).sum()):>9}  {tag}")

    # ---------------------------------------------------- multivariate (all features)
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    X = np.column_stack([
        np.nan_to_num(
            np.array([float(r[f]) if r[f] not in ("", "nan") else np.nan for r in enriched]),
            nan=0.0
        )
        for f in ALL_FEATURES
    ])
    groups = np.array([r["sequence"] for r in enriched])
    uniq = np.unique(groups)
    n_splits = min(5, len(uniq))

    print(f"\nmultivariate check (GroupKFold={n_splits}, all {len(ALL_FEATURES)} features):")
    for name, make_model in [
        ("logistic (linear)", lambda: LogisticRegression(max_iter=1000, random_state=1337)),
        ("random forest (nonlinear, captures interactions)",
         lambda: RandomForestClassifier(n_estimators=200, max_depth=4, random_state=1337)),
    ]:
        gkf = GroupKFold(n_splits=n_splits)
        oof = np.full(len(y), np.nan)
        for tr, te in gkf.split(X, y, groups):
            Xtr = X[tr]
            mean, std = Xtr.mean(0), Xtr.std(0)
            std[std < 1e-9] = 1.0
            m = make_model()
            m.fit((Xtr - mean) / std, y[tr])
            oof[te] = m.predict_proba((X[te] - mean) / std)[:, 1]
        auc = auc_single_feature(oof, y)
        acc = float(((oof >= 0.5).astype(int) == y).mean())
        baseline_acc = max(y.mean(), 1 - y.mean())
        print(f"  {name:<52} held-out AUC={auc:.3f}  acc={acc:.3f}  (always-majority={baseline_acc:.3f})")

    # feature importance from the forest, fit on everything (for reporting, not for the AUC above)
    rf = RandomForestClassifier(n_estimators=300, max_depth=5, random_state=1337)
    mean, std = X.mean(0), X.std(0); std[std < 1e-9] = 1.0
    rf.fit((X - mean) / std, y)
    importances = sorted(zip(ALL_FEATURES, rf.feature_importances_), key=lambda t: -t[1])
    print("\nrandom forest feature importance (fit on full subset, for ranking only):")
    for f, imp in importances:
        print(f"  {f:<20}{imp:.4f}")

    out_path = Path(args.out) if args.out else run / "calibration" / "diagnose_enriched.csv"
    with open(out_path, "w", newline="") as fh:
        fieldnames = list(enriched[0].keys())
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader(); w.writerows(enriched)
    print(f"\nwrote enriched subset -> {out_path}")


if __name__ == "__main__":
    main()
