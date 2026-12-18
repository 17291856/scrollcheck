#!/usr/bin/env python3
"""Measure a published Vesuvius surface prediction against the scan itself.

Reads matched crops of the raw volume and the prediction straight from the
public open-data bucket, measures the prediction with every evidence field,
writes the per-crop and per-block tables, and renders the figures. The
measurement exists to show whether the correction in ``refine_real.py``
moves the surface the right way; it is not the contribution on its own.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scrollcheck import audit as A, fields as F           # noqa: E402
from scrollcheck.datasets import DEFAULT_SCROLL, SCROLLS   # noqa: E402
from scrollcheck.zarrio import ZarrArray                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
CACHE = os.environ.get("SCROLLCHECK_CACHE") or os.path.join(HERE, "cache")


def crop_list(ds, crops_file: str, legacy: bool):
    if legacy:
        if not ds.crops:
            raise SystemExit(f"{ds.name} has no hand-picked crops")
        return list(ds.crops)
    with open(crops_file) as fh:
        table = json.load(fh)
    if ds.name not in table:
        raise SystemExit(f"{ds.name} missing from {crops_file}; run find_crops.py first")
    return [(r["name"], tuple(r["origin"])) for r in table[ds.name]]


def run_crop(ds, name, origin, size, methods, radius, args):
    vol_arr = ZarrArray(ds.volume, cache_dir=CACHE)
    pred_arr = ZarrArray(ds.prediction, cache_dir=CACHE)
    t0 = time.time()
    vol = vol_arr.crop(origin, size)
    pred = pred_arr.crop(origin, size) > 0
    io_s = time.time() - t0
    rows = []
    fields_cache = {}
    for method in methods:
        t1 = time.time()
        ev, evn = F.evidence_field(vol, method)
        field_s = time.time() - t1
        t2 = time.time()
        res = A.audit(ev, evn, pred, radius=radius, ev_threshold=args.ev_threshold,
                      support_threshold=args.support_threshold,
                      sample_limit=args.sample_limit, block=args.block)
        audit_s = time.time() - t2
        row = res.as_row()
        row.update(
            scroll=ds.name, crop=name, method=method,
            z=origin[0], y=origin[1], x=origin[2],
            size=size[0], voxel_um=round(ds.voxel_um, 3),
            median_abs_offset_um=round(res.median_abs_offset * ds.voxel_um, 1),
            p90_abs_offset_um=round(res.p90_abs_offset * ds.voxel_um, 1),
            io_seconds=round(io_s, 1), field_seconds=round(field_s, 1),
            audit_seconds=round(audit_s, 1),
        )
        rows.append(row)
        fields_cache[method] = (ev, evn, res)
        print(f"  {method:13s} support={res.support_rate:.3f} "
              f"|off|={res.median_abs_offset:.2f} vox coverage={res.coverage_rate:.3f} "
              f"angle={res.median_normal_angle_deg:.1f} deg  ({field_s:.0f}s field)", flush=True)
    return vol, pred, rows, fields_cache


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scroll", default=DEFAULT_SCROLL, choices=sorted(SCROLLS))
    ap.add_argument("--crops-file", default=os.path.join(OUT, "crops.json"))
    ap.add_argument("--legacy-crops", action="store_true",
                    help="use the hand-picked crops from v1 instead")
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--radius", type=int, default=8)
    ap.add_argument("--block", type=int, default=48)
    ap.add_argument("--ev-threshold", type=float, default=0.4)
    ap.add_argument("--support-threshold", type=float, default=0.4)
    ap.add_argument("--sample-limit", type=int, default=120_000)
    ap.add_argument("--crops", default="")
    ap.add_argument("--methods", default=",".join(F.EVIDENCE_METHODS))
    ap.add_argument("--suffix", default="", help="appended to the output file names")
    ap.add_argument("--figures", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    ds = SCROLLS[args.scroll]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    wanted = {c.strip() for c in args.crops.split(",") if c.strip()}
    crops = [c for c in crop_list(ds, args.crops_file, args.legacy_crops)
             if not wanted or c[0] in wanted]
    size = (args.size,) * 3

    all_rows, all_blocks = [], []
    first = None
    for name, origin in crops:
        print(f"{ds.name} {name} at {origin}, {args.size}^3", flush=True)
        vol, pred, rows, cache = run_crop(ds, name, origin, size, methods, args.radius, args)
        all_rows.extend(rows)
        res = cache[methods[-1]][2]
        for b in res.blocks:
            b = dict(b)
            b.update(scroll=ds.name, crop=name, method=methods[-1],
                     z=origin[0] + b["block_z"], y=origin[1] + b["block_y"],
                     x=origin[2] + b["block_x"])
            all_blocks.append(b)
        if first is None:
            first = (name, vol, pred, cache)

    sfx = args.suffix
    with open(os.path.join(OUT, f"real_audit{sfx}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    all_blocks.sort(key=lambda r: -r["disagreement"])
    with open(os.path.join(OUT, f"worst_blocks{sfx}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_blocks[0]))
        w.writeheader()
        w.writerows(all_blocks)
    with open(os.path.join(OUT, f"run_config{sfx}.json"), "w") as fh:
        json.dump({"scroll": ds.name, "volume": ds.volume, "prediction": ds.prediction,
                   "voxel_um": ds.voxel_um, "crops": crops, **vars(args)}, fh, indent=2)
    print(f"\nwrote results/real_audit{sfx}.csv ({len(all_rows)} rows) "
          f"and results/worst_blocks{sfx}.csv ({len(all_blocks)} rows)")

    if args.figures and first is not None:
        from scrollcheck.report import figures
        figures(os.path.join(OUT, "figs"), *first, voxel_um=ds.voxel_um,
                radius=args.radius, support_threshold=args.support_threshold)
        print("wrote results/figs/")


if __name__ == "__main__":
    main()
