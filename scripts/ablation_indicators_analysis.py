#!/usr/bin/env python3
"""Ablation 2 analysis: build the results table and alpha-vs-severity plot.

Reads the structured output written by evaluate_robustness.py (via
ablation_indicators_run.sh) and produces:

    out/ablation_indicators_table.csv   variant x condition mAP table
    out/ablation_indicators_alpha.png   mean alpha per variant per condition

Runs on a laptop without GPU or dataset — only reads JSON and CSV files.

Usage:
    python scripts/ablation_indicators_analysis.py --eval-dir out/eval [--out-dir out]
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

VARIANTS = ["fixed", "both", "rgb", "event"]
VARIANT_LABELS = {
    "fixed": "Fixed 0.5",
    "both": "Both",
    "rgb": "RGB only",
    "event": "Event only",
}

CORRUPTIONS = ["gamma_darkening", "overexposure", "event_dropout", "background_noise"]
SEVERITIES = [1, 2]

CONDITION_ORDER = [("clean", None)] + [
    (c, s) for c in CORRUPTIONS for s in SEVERITIES
]


def find_run_dirs(eval_dir):
    """Index every run directory by its (corruption, severity, variant) key."""
    index = {}
    for d in sorted(eval_dir.iterdir()):
        config_path = d / "config.json"
        if not config_path.exists():
            continue
        cfg = json.loads(config_path.read_text(encoding="utf-8"))

        corruption = cfg.get("corruption", "clean")
        severity = cfg.get("severity")
        modality = cfg.get("modality")
        if modality != "gated":
            continue

        indicators = cfg.get("gate_indicators")
        fixed_alpha = cfg.get("fixed_alpha")
        if fixed_alpha is not None:
            variant = "fixed"
        elif indicators in ("both", "rgb", "event"):
            variant = indicators
        elif indicators is None:
            variant = "both"
        else:
            continue

        key = (corruption, severity, variant)
        index[key] = d
    return index


def load_metrics(run_dir):
    path = run_dir / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_alpha_mean(run_dir):
    gate_log = run_dir / "gate_log.csv"
    if not gate_log.exists():
        return float("nan")
    alphas = []
    with open(gate_log, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            alphas.append(float(row["alpha"]))
    return sum(alphas) / len(alphas) if alphas else float("nan")


def condition_label(corruption, severity):
    if corruption == "clean":
        return "Clean"
    short = {
        "gamma_darkening": "Gamma dark",
        "overexposure": "Overexposure",
        "event_dropout": "Event dropout",
        "background_noise": "BG noise",
    }
    return f"{short.get(corruption, corruption)} S{severity}"


def build_table(index):
    rows = []
    for corruption, severity in CONDITION_ORDER:
        label = condition_label(corruption, severity)
        row = {"condition": label}

        for variant in VARIANTS:
            key = (corruption, severity, variant)
            run_dir = index.get(key)
            if run_dir is None:
                print(
                    f"warning: no run for {variant}/{corruption}/s{severity}",
                    file=sys.stderr,
                )
                continue

            metrics = load_metrics(run_dir)
            clean_map50 = metrics["clean"]["map50"]
            degraded_map50 = metrics["degraded"]["map50"]
            drop = metrics["drop"]
            mean_alpha = load_alpha_mean(run_dir)

            row[f"{variant}_map50"] = degraded_map50
            row[f"{variant}_delta"] = drop
            row[f"{variant}_alpha"] = mean_alpha
            row["clean_map50"] = clean_map50

        rows.append(row)
    return rows


def print_table(rows):
    header = f"{'Condition':<20}"
    for v in VARIANTS:
        header += f"  {VARIANT_LABELS[v]:>12} {'Δ':>7} {'α':>6}"
    print(header)
    print("-" * len(header))

    for row in rows:
        line = f"{row['condition']:<20}"
        for v in VARIANTS:
            m = row.get(f"{v}_map50", float("nan"))
            d = row.get(f"{v}_delta", float("nan"))
            a = row.get(f"{v}_alpha", float("nan"))
            line += f"  {m:>12.4f} {d:>+7.4f} {a:>6.3f}"
        print(line)


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["condition", "clean_map50"]
    for v in VARIANTS:
        fields.extend([f"{v}_map50", f"{v}_delta", f"{v}_alpha"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def plot_alpha(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plot", file=sys.stderr)
        return

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    corruption_groups = [
        ("Gamma darkening", "gamma_darkening"),
        ("Overexposure", "overexposure"),
        ("Event dropout", "event_dropout"),
        ("BG noise", "background_noise"),
    ]

    gate_variants = [v for v in VARIANTS if v != "fixed"]
    colors = {"both": "#2563eb", "rgb": "#dc2626", "event": "#16a34a"}
    markers = {"both": "o", "rgb": "s", "event": "^"}

    for ax, (title, corruption) in zip(axes.flat, corruption_groups):
        for variant in gate_variants:
            xs, ys = [], []
            for sev in SEVERITIES:
                label = condition_label(corruption, sev)
                row = next((r for r in rows if r["condition"] == label), None)
                if row is None:
                    continue
                alpha = row.get(f"{variant}_alpha", float("nan"))
                xs.append(sev)
                ys.append(alpha)

            clean_row = next((r for r in rows if r["condition"] == "Clean"), None)
            if clean_row:
                clean_alpha = clean_row.get(f"{variant}_alpha", float("nan"))
                xs = [0] + xs
                ys = [clean_alpha] + ys

            ax.plot(
                xs, ys,
                marker=markers[variant],
                color=colors[variant],
                label=VARIANT_LABELS[variant],
                linewidth=1.5,
                markersize=6,
            )

        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Severity")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["clean", "1", "2"])
        ax.set_ylim(0.15, 0.85)

    axes[0, 0].set_ylabel("Mean α (RGB weight)")
    axes[1, 0].set_ylabel("Mean α (RGB weight)")
    axes[0, 0].legend(fontsize=8, loc="best")

    fig.suptitle("Ablation 2: mean α by indicator variant and corruption", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--eval-dir",
        default="out/eval",
        help="root directory containing the run subdirectories",
    )
    parser.add_argument(
        "--out-dir",
        default="out",
        help="where to write the table and plot",
    )
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    out = Path(args.out_dir)

    if not eval_dir.exists():
        print(f"error: {eval_dir} not found", file=sys.stderr)
        sys.exit(1)

    index = find_run_dirs(eval_dir)
    if not index:
        print(
            f"error: no run directories found in {eval_dir}. "
            "Run ablation_indicators_run.sh first.",
            file=sys.stderr,
        )
        sys.exit(1)

    rows = build_table(index)
    print_table(rows)
    print()
    write_csv(rows, out / "ablation_indicators_table.csv")
    plot_alpha(rows, out / "ablation_indicators_alpha.png")


if __name__ == "__main__":
    main()
