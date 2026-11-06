"""
Computes the TEAM's own 5 raw gate measures (src/gating.py::raw_measures) on
every frame already present in the calibration table, so the learned-gate
experiment trains on exactly the indicators the brief and the merged
deterministic gate (PR #12) actually use - not my own c/g/d/f from the
earlier investigation.

Reuses gate/io.py's sequence loader (same frame/event pairing convention as
src/dataset.py) purely for reading raw pixels/events; src/gating.py is
imported unmodified for the measurement logic itself, so there's exactly one
place either exists that defines what each indicator means.

Output: runs/<run>/calibration/team_indicators.csv
    sequence, frame_idx, brightness, clip_fraction, contrast, density,
    polarity_balance, rgb_f1, evt_f1 (joined back in from table.csv)
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gating import GateConfig, raw_measures  # noqa: E402

from gate.io import find_sequence  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", default="table.csv",
                     help="which calibration CSV to read (table.csv for the "
                          "held-out set, table_insample.csv for the extra, "
                          "non-held-out sequences)")
    ap.add_argument("--out-name", default=None,
                     help="output filename; defaults to team_indicators.csv "
                          "for table.csv, or team_indicators_<source-stem>.csv otherwise")
    args = ap.parse_args()

    run = Path(args.run)
    table_path = run / "calibration" / args.source
    rows = list(csv.DictReader(table_path.open()))
    print(f"loaded {len(rows)} frames from {table_path}")

    by_seq: dict[str, list[dict]] = {}
    for r in rows:
        by_seq.setdefault(r["sequence"], []).append(r)

    cfg = GateConfig()  # raw_measures doesn't use the calibrated bands, only
                         # clip_low/clip_high/height/width - defaults match PR #12

    out_rows = []
    t0 = time.time()
    n_done = 0
    for seq_name, seq_rows in by_seq.items():
        seq = find_sequence(seq_name)
        for r in seq_rows:
            idx = int(r["frame_idx"])
            rgb = seq.load_rgb(idx)  # (H,W,3) RGB uint8, per gate/io.py
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)  # gating.py expects BGR
            events = seq.events_for_frame(idx)
            m = raw_measures(bgr, events, cfg)
            row_out = {
                "sequence": seq_name,
                "frame_idx": idx,
                "brightness": m["brightness"],
                "clip_fraction": m["clip_fraction"],
                "contrast": m["contrast"],
                "density": m["density"],
                "polarity_balance": m["polarity_balance"],
                "rgb_f1": r["rgb_f1"],
                "evt_f1": r["evt_f1"],
                "n_gt": r["n_gt"],
                "is_night": r["is_night"],
            }
            if "split" in r:
                row_out["split"] = r["split"]
            out_rows.append(row_out)
            n_done += 1
        seq.close() if hasattr(seq, "close") else None
        print(f"  {seq_name}: {len(seq_rows)} frames done "
              f"({n_done}/{len(rows)}, {time.time()-t0:.0f}s elapsed)")

    if args.out_name:
        out_name = args.out_name
    elif args.source == "table.csv":
        out_name = "team_indicators.csv"
    else:
        out_name = f"team_indicators_{Path(args.source).stem}.csv"
    out_path = run / "calibration" / out_name
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nwrote {len(out_rows)} rows to {out_path}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
