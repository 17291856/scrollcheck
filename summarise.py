#!/usr/bin/env python3
"""Turn results/refine_real.csv into the tables the write-up quotes."""

from __future__ import annotations

import argparse
import csv
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")

COLUMNS = [
    ("offset_before_vox", "offset_after_vox", "median |offset| (vox)"),
    ("off_gt1_before", "off_gt1_after", "share more than 1 vox off"),
    ("angle_before_deg", "angle_after_deg", "median normal angle (deg)"),
    ("coverage_before", "coverage_after", "share of laminae covered"),
    ("pred_fraction_before", "pred_fraction_after", "predicted volume fraction"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=os.path.join(OUT, "refine_real.csv"))
    ap.add_argument("--mode", default="snap-only")
    args = ap.parse_args()
    with open(args.csv) as fh:
        rows = [r for r in csv.DictReader(fh) if r["mode"] == args.mode]
    if not rows:
        sys.exit(f"no rows for mode {args.mode}")

    for check in sorted({r["check_field"] for r in rows}):
        sub = [r for r in rows if r["check_field"] == check]
        print(f"\n## mode={args.mode} checked with {check} "
              f"({len(sub)} crops over {len({r['scroll'] for r in sub})} scrolls)")
        print("| quantity | before | after |")
        print("| --- | --- | --- |")
        for a, b, label in COLUMNS:
            before = st.median(float(r[a]) for r in sub)
            after = st.median(float(r[b]) for r in sub)
            print(f"| {label} | {before:.3f} | {after:.3f} |")
        print("\n| scroll | crop | offset | off>1 | angle | coverage |")
        print("| --- | --- | --- | --- | --- | --- |")
        for r in sub:
            print(f"| {r['scroll']} | {r['crop']} | {r['offset_before_vox']} -> "
                  f"{r['offset_after_vox']} | {r['off_gt1_before']} -> {r['off_gt1_after']} "
                  f"| {r['angle_before_deg']} -> {r['angle_after_deg']} | "
                  f"{r['coverage_before']} -> {r['coverage_after']} |")


if __name__ == "__main__":
    main()
