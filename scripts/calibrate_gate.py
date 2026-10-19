"""Fit the gate's thresholds on clean data, or check how they respond to corruption.

Calibration reads the clean split, takes percentiles of each raw measure, and
writes a GateConfig JSON.  Validation loads that config and reports the mean
indicator scores and blend weight under each corruption, which is how you check
the gate reacts in the right direction before spending GPU time.

Both modes run on CPU and never load a detector.

    # fit thresholds on the clean train split
    python scripts/calibrate_gate.py --data-dir $DSEC --split train \
        --out configs/gate_config.json

    # check the response, all conditions
    python scripts/calibrate_gate.py --data-dir $DSEC --split train \
        --gate-config configs/gate_config.json --validate --limit 300

    # compute frozen_q_rgb / frozen_q_event from an existing config
    python scripts/calibrate_gate.py --data-dir $DSEC --split train \
        --frozen-only --base-config configs/gate_config_v2.json \
        --out configs/gate_config_v2_frozen.json
"""

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from corruptions import ModalityCorruptor  # noqa: E402
from dataset import DSECDetection  # noqa: E402
from gating import (  # noqa: E402
    INDICATOR_NAMES,
    MEASURE_NAMES,
    GateConfig,
    compute_alpha,
    raw_measures,
    score_measures,
    side_qualities,
)

# (label, modality, corruption, severity)
CONDITIONS = [("clean", None, None, None)] + [
    (f"{name} sev{sev}", modality, name, sev)
    for modality, name in (
        ("rgb", "gamma_darkening"),
        ("rgb", "overexposure"),
        ("event", "event_dropout"),
        ("event", "background_noise"),
    )
    for sev in (1, 2)
]

PERCENTILES = (1, 5, 25, 50, 75, 95, 99)


def sample_indices(total: int, limit: int | None) -> list[int]:
    """Evenly spaced and deterministic, so repeat runs read the same frames."""
    if limit is None or limit >= total:
        return list(range(total))
    return [int(i) for i in np.linspace(0, total - 1, limit)]


def sweep(dataset, indices, corruptor, cfg):
    """Raw measures, indicator scores and alpha for every sampled frame."""
    measures = {name: [] for name in MEASURE_NAMES}
    scores = {name: [] for name in INDICATOR_NAMES}
    alphas = []

    for n, idx in enumerate(indices, 1):
        sample = dataset[idx]
        if corruptor is not None:
            sample = corruptor(sample, sample_index=idx)
        raw = raw_measures(sample["image"], sample["events"], cfg)
        indicators = score_measures(raw, cfg)

        for name in MEASURE_NAMES:
            measures[name].append(raw[name])
        for name in INDICATOR_NAMES:
            scores[name].append(indicators[name])
        alphas.append(compute_alpha(indicators, cfg))

        if n % 100 == 0:
            print(f"  {n}/{len(indices)} frames", file=sys.stderr)

    return (
        {k: np.array(v) for k, v in measures.items()},
        {k: np.array(v) for k, v in scores.items()},
        np.array(alphas),
    )


def sweep_conditions(dataset, indices, conditions, cfg, seed):
    """Every condition in one pass, so each frame is read from disk once."""
    corruptors = [
        (
            label,
            ModalityCorruptor(modality, name, severity, seed=seed) if name else None,
        )
        for label, modality, name, severity in conditions
    ]
    scores = {label: {n: [] for n in INDICATOR_NAMES} for label, _ in corruptors}
    alphas = {label: [] for label, _ in corruptors}

    for n, idx in enumerate(indices, 1):
        sample = dataset[idx]
        for label, corruptor in corruptors:
            s = corruptor(sample, sample_index=idx) if corruptor else sample
            indicators = score_measures(raw_measures(s["image"], s["events"], cfg), cfg)
            for name in INDICATOR_NAMES:
                scores[label][name].append(indicators[name])
            alphas[label].append(compute_alpha(indicators, cfg))
        if n % 50 == 0:
            print(f"  {n}/{len(indices)} frames", file=sys.stderr)

    return (
        {k: {n: np.array(v) for n, v in d.items()} for k, d in scores.items()},
        {k: np.array(v) for k, v in alphas.items()},
    )


def fit_config(measures, base, contrast_percentile, clip_percentile):
    """Turn clean-data percentiles into bands. Wider tails score lower."""

    def pct(name, p):
        return float(np.percentile(measures[name], p))

    return GateConfig(
        brightness_band=(
            pct("brightness", 1),
            pct("brightness", 5),
            pct("brightness", 95),
            pct("brightness", 99),
        ),
        density_band=(
            pct("density", 1),
            pct("density", 5),
            pct("density", 95),
            pct("density", 99),
        ),
        # A frame clipping worse than the worst clean frame scores 0.
        clip_max=max(pct("clip_fraction", clip_percentile), 1e-3),
        # Typical clean contrast reads as full quality; less than that drops.
        contrast_ref=max(pct("contrast", contrast_percentile), 1e-3),
        clip_low=base.clip_low,
        clip_high=base.clip_high,
        epsilon=base.epsilon,
        alpha_clamp=base.alpha_clamp,
        alpha_both_bad=base.alpha_both_bad,
        indicators=base.indicators,
        frozen_q_rgb=base.frozen_q_rgb,
        frozen_q_event=base.frozen_q_event,
        height=base.height,
        width=base.width,
        normalise_density_by_window=base.normalise_density_by_window,
        calibrated=True,
        calibration_note=(
            f"fitted on {len(measures['brightness'])} clean frames; "
            f"contrast_ref=p{contrast_percentile}, clip_max=p{clip_percentile}"
        ),
    )


def print_measure_table(measures):
    header = "measure".ljust(18) + "".join(f"{'p' + str(p):>9s}" for p in PERCENTILES)
    print(header)
    print("-" * len(header))
    for name in MEASURE_NAMES:
        values = measures[name]
        row = name.ljust(18)
        row += "".join(f"{np.percentile(values, p):9.4f}" for p in PERCENTILES)
        print(row)


def print_condition_row(label, scores, alphas, width=22):
    cells = "".join(f"{scores[n].mean():11.4f}" for n in INDICATOR_NAMES)
    print(f"{label:<{width}}{cells}{alphas.mean():11.4f}")


def run_calibrate(args, dataset, indices):
    base = GateConfig()
    print(
        f"reading {len(indices)} clean frames from '{args.split}' ...", file=sys.stderr
    )
    measures, _, _ = sweep(dataset, indices, None, base)

    print(f"\nRaw measures on clean '{args.split}' ({len(indices)} frames)\n")
    print_measure_table(measures)

    cfg = fit_config(measures, base, args.contrast_percentile, args.clip_percentile)

    # The raw measures do not depend on the fitted bands, so re-score them in
    # memory rather than reading every frame again.
    per_frame = [
        score_measures({name: measures[name][i] for name in MEASURE_NAMES}, cfg)
        for i in range(len(indices))
    ]
    scores = {n: np.array([f[n] for f in per_frame]) for n in INDICATOR_NAMES}
    alphas = np.array([compute_alpha(f, cfg) for f in per_frame])

    print("\nFitted thresholds")
    print(f"  brightness_band  {tuple(round(v, 4) for v in cfg.brightness_band)}")
    print(f"  density_band     {tuple(round(v, 4) for v in cfg.density_band)}")
    print(f"  contrast_ref     {cfg.contrast_ref:.4f}")
    print(f"  clip_max         {cfg.clip_max:.4f}")

    print("\nIndicator scores under this config")
    for name in INDICATOR_NAMES:
        v = scores[name]
        print(
            f"  {name:<14} mean {v.mean():.4f}   p5 {np.percentile(v, 5):.4f}"
            f"   p95 {np.percentile(v, 95):.4f}"
        )
    print(
        f"\n  blend weight   mean {alphas.mean():.4f}   p5 {np.percentile(alphas, 5):.4f}"
        f"   p95 {np.percentile(alphas, 95):.4f}"
    )

    cfg.to_json(args.out)
    print(f"\nwrote {args.out}")
    return cfg


def run_frozen_only(args, dataset, indices):
    """Load an existing config, compute frozen_q_rgb / frozen_q_event, write a copy."""
    if not args.base_config:
        raise SystemExit("--frozen-only needs --base-config")

    cfg = GateConfig.from_json(args.base_config)
    base_dict = asdict(cfg)

    print(
        f"computing frozen values from {len(indices)} clean '{args.split}' frames ...",
        file=sys.stderr,
    )
    _, scores_arrays, _ = sweep(dataset, indices, None, cfg)

    per_frame = [
        {name: scores_arrays[name][i] for name in INDICATOR_NAMES}
        for i in range(len(indices))
    ]
    q_rgb_vals, q_event_vals = zip(*(side_qualities(f, cfg) for f in per_frame))
    cfg.frozen_q_rgb = float(np.mean(q_rgb_vals))
    cfg.frozen_q_event = float(np.mean(q_event_vals))

    # Assert every other field is unchanged.
    out_dict = asdict(cfg)
    for key in base_dict:
        if key in ("frozen_q_rgb", "frozen_q_event"):
            continue
        if base_dict[key] != out_dict[key]:
            raise AssertionError(
                f"field {key!r} changed: {base_dict[key]!r} -> {out_dict[key]!r}"
            )

    print(f"\n  frozen_q_rgb   {cfg.frozen_q_rgb:.6f}")
    print(f"  frozen_q_event {cfg.frozen_q_event:.6f}")

    cfg.to_json(args.out)
    print(f"\nwrote {args.out}")

    # Also write a summary so the caller can verify.
    summary = {
        "base_config": str(args.base_config),
        "split": args.split,
        "n_frames": len(indices),
        "frozen_q_rgb": cfg.frozen_q_rgb,
        "frozen_q_event": cfg.frozen_q_event,
    }
    summary_path = Path(args.out).with_suffix(".frozen.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}")
    return cfg


def run_validate(args, dataset, indices):
    if not args.gate_config:
        raise SystemExit("--validate needs --gate-config")
    cfg = GateConfig.from_json(args.gate_config)
    if not cfg.calibrated:
        print(f"warning: {args.gate_config} is not calibrated", file=sys.stderr)

    if args.corruption == "all":
        wanted = CONDITIONS
    elif args.corruption == "clean":
        wanted = CONDITIONS[:1]
    else:
        wanted = [c for c in CONDITIONS if c[2] == args.corruption]
        if args.severity:
            wanted = [c for c in wanted if c[3] == args.severity]
    if not wanted:
        raise SystemExit(f"no condition matches --corruption {args.corruption}")

    width = max(len(label) for label, *_ in wanted) + 2
    header = "condition".ljust(width)
    header += "".join(f"{n.replace('q_', ''):>11s}" for n in INDICATOR_NAMES)
    header += f"{'alpha':>11s}"
    print(header)
    print("-" * len(header))

    all_scores, all_alphas = sweep_conditions(dataset, indices, wanted, cfg, args.seed)

    rows = []
    for label, *_ in wanted:
        scores, alphas = all_scores[label], all_alphas[label]
        print_condition_row(label, scores, alphas, width)
        rows.append(
            {
                "condition": label,
                **{n: scores[n].mean() for n in INDICATOR_NAMES},
                "alpha": alphas.mean(),
            }
        )

    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {args.csv}")
    return rows


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument(
        "--limit", type=int, default=None, help="evenly spaced subset of frames"
    )
    p.add_argument("--out", default="configs/gate_config.json")
    p.add_argument("--gate-config", default=None)
    p.add_argument(
        "--validate", action="store_true", help="report the response to corruption"
    )
    p.add_argument(
        "--frozen-only",
        action="store_true",
        help="load --base-config, compute frozen_q_rgb/frozen_q_event on clean "
        "data, write a copy with only those two fields changed",
    )
    p.add_argument(
        "--base-config",
        default=None,
        help="existing gate config to use as base for --frozen-only",
    )
    p.add_argument(
        "--corruption",
        default="all",
        choices=[
            "all",
            "clean",
            "gamma_darkening",
            "overexposure",
            "event_dropout",
            "background_noise",
        ],
    )
    p.add_argument("--severity", type=int, choices=[1, 2], default=None)
    p.add_argument("--csv", default=None, help="also write the validation table here")
    p.add_argument("--contrast-percentile", type=int, default=50)
    p.add_argument("--clip-percentile", type=int, default=99)
    p.add_argument("--seed", type=int, default=3888)
    return p.parse_args()


def main():
    args = parse_args()
    # Thresholds must never see the test split.
    if args.split == "test" and not (args.validate or args.frozen_only):
        raise SystemExit(
            "refusing to calibrate on the test split - fit thresholds on train only"
        )

    dataset = DSECDetection(data_dir=args.data_dir, split=args.split)
    indices = sample_indices(len(dataset), args.limit)
    print(
        f"{len(dataset)} frames in '{args.split}', using {len(indices)}",
        file=sys.stderr,
    )

    if args.frozen_only:
        run_frozen_only(args, dataset, indices)
    elif args.validate:
        run_validate(args, dataset, indices)
    else:
        run_calibrate(args, dataset, indices)


if __name__ == "__main__":
    main()
