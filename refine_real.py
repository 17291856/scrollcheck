#!/usr/bin/env python3
"""Snap published surface predictions onto the scan, across several scrolls.

For every crop of every scroll: read the matched volume and prediction, build
the plate evidence field, snap the predicted sheets onto it, then score both
the original and the corrected prediction against two *different* evidence
fields. Scoring against the field used for the snap would be circular, so it
is not reported as the result.

Crops come from ``results/crops.json``, written by ``find_crops.py`` from a
published rule, so the test regions are not hand-picked.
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
from scrollcheck import fields as F, refine as R      # noqa: E402
from scrollcheck.datasets import SCROLLS              # noqa: E402
from scrollcheck.zarrio import ZarrArray              # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
CACHE = os.environ.get("SCROLLCHECK_CACHE") or os.path.join(HERE, "cache")
CHECK_METHODS = ("intensity", "structure")


def crop_list(key: str, crops_file: str, legacy: bool):
    ds = SCROLLS[key]
    if legacy:
        if not ds.crops:
            raise SystemExit(f"{key} has no hand-picked crops")
        return list(ds.crops)
    with open(crops_file) as fh:
        table = json.load(fh)
    if key not in table:
        raise SystemExit(f"{key} missing from {crops_file}; run find_crops.py first")
    return [(r["name"], tuple(r["origin"])) for r in table[key]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scrolls", nargs="*", default=sorted(SCROLLS))
    ap.add_argument("--crops-file", default=os.path.join(OUT, "crops.json"))
    ap.add_argument("--legacy-crops", action="store_true",
                    help="use the hand-picked crops from v1 instead")
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--radius", type=int, default=6)
    ap.add_argument("--threshold", type=float, default=None,
                    help="peak strength to accept; omitted means read it off the crop")
    ap.add_argument("--threshold-quantile", type=float, default=0.40)
    ap.add_argument("--check-threshold", type=float, default=0.4,
                    help="threshold used when scoring, kept fixed so before and after match")
    ap.add_argument("--max-shift", type=float, default=4.0)
    ap.add_argument("--half-width", type=float, default=None,
                    help="band half thickness; omitted means match the prediction's own")
    ap.add_argument("--modes", nargs="*", default=["snap-only", "snap-and-drop"])
    ap.add_argument("--normals", default="evidence",
                    choices=["prediction", "evidence", "auto"],
                    help="direction each sheet is moved along")
    ap.add_argument("--out", default=os.path.join(OUT, "refine_real.csv"))
    ap.add_argument("--figures", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    size = (args.size,) * 3

    rows = []
    keep = {}
    writer = None
    fh_out = None
    for key in args.scrolls:
        ds = SCROLLS[key]
        for name, origin in crop_list(key, args.crops_file, args.legacy_crops):
            vol = ZarrArray(ds.volume, cache_dir=CACHE).crop(origin, size)
            pred = ZarrArray(ds.prediction, cache_dir=CACHE).crop(origin, size) > 0
            if not pred.any():
                print(f"{key} {name}: prediction empty, skipped", flush=True)
                continue
            ev, evn = F.evidence_field(vol, "plate-multi")
            for mode in args.modes:
                drop = mode == "snap-and-drop"
                t0 = time.time()
                fixed, shift, stats = R.snap(
                    pred, ev, evn, radius=args.radius, threshold=args.threshold,
                    threshold_quantile=args.threshold_quantile,
                    half_width=args.half_width,
                    max_shift=args.max_shift, drop_unsupported=drop,
                    normals=args.normals,
                )
                snap_s = time.time() - t0
                print(f"{key} {name} [{mode}]: moved {stats['n_moved']}/{stats['n_centres']} "
                      f"sheet voxels, dropped {stats['n_dropped']}, mean shift "
                      f"{stats['mean_shift_vox']:.2f} vox, threshold "
                      f"{stats.get('threshold', float('nan')):.3f} ({snap_s:.0f}s)", flush=True)
                for method in CHECK_METHODS:
                    res, _, _ = R.independent_check(
                        vol, pred, fixed, radius=args.radius,
                        threshold=args.check_threshold, method=method,
                    )
                    b, a = res["before"], res["after"]
                    rows.append({
                        "scroll": key, "crop": name, "origin": "|".join(str(v) for v in origin),
                        "normals": args.normals,
                        "voxel_um": round(ds.voxel_um, 3),
                        "mode": mode, "check_field": method,
                        "offset_before_vox": round(b.median_abs_offset, 3),
                        "offset_after_vox": round(a.median_abs_offset, 3),
                        "offset_before_um": round(b.median_abs_offset * ds.voxel_um, 1),
                        "offset_after_um": round(a.median_abs_offset * ds.voxel_um, 1),
                        "off_gt1_before": round(b.offset_gt1_rate, 4),
                        "off_gt1_after": round(a.offset_gt1_rate, 4),
                        "angle_before_deg": round(b.median_normal_angle_deg, 2),
                        "angle_after_deg": round(a.median_normal_angle_deg, 2),
                        "support_before": round(b.support_rate, 4),
                        "support_after": round(a.support_rate, 4),
                        "coverage_before": round(b.coverage_rate, 4),
                        "coverage_after": round(a.coverage_rate, 4),
                        "pred_fraction_before": round(b.pred_volume_fraction, 5),
                        "pred_fraction_after": round(a.pred_volume_fraction, 5),
                        "n_moved": stats["n_moved"], "n_dropped": stats["n_dropped"],
                        "mean_shift_vox": round(stats["mean_shift_vox"], 3),
                        "snap_threshold": round(stats.get("threshold", float("nan")), 4),
                        "half_width": round(stats.get("half_width", float("nan")), 3),
                        "snap_seconds": round(snap_s, 1),
                    })
                    if writer is None:
                        fh_out = open(args.out, "w", newline="")
                        writer = csv.DictWriter(fh_out, fieldnames=list(rows[-1]))
                        writer.writeheader()
                    writer.writerow(rows[-1])
                    fh_out.flush()
                    print(f"   checked with {method:9s}: |off| {b.median_abs_offset:.2f} -> "
                          f"{a.median_abs_offset:.2f} vox, angle {b.median_normal_angle_deg:.1f} -> "
                          f"{a.median_normal_angle_deg:.1f} deg, coverage {b.coverage_rate:.3f} -> "
                          f"{a.coverage_rate:.3f}", flush=True)
                if mode == "snap-only" and key not in keep:
                    keep[key] = (f"{key} {name}", vol, pred, fixed)

    if not rows:
        raise SystemExit("no crops produced a row")
    if fh_out is not None:
        fh_out.close()
    print("wrote", args.out)

    if args.figures and keep:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
        order = [k for k in args.scrolls if k in keep]
        fig, axes = plt.subplots(len(order), 3, figsize=(12.5, 4.3 * len(order)), squeeze=False)
        for row, key in enumerate(order):
            title, vol, pred, fixed = keep[key]
            mid = vol.shape[0] // 2
            ax = axes[row]
            for a in ax:
                a.set_xticks([]); a.set_yticks([])
            ax[0].imshow(vol[mid], cmap="gray")
            ax[0].imshow(np.ma.masked_where(~pred[mid], pred[mid]), cmap="autumn", alpha=0.45)
            ax[0].set_title(f"{title}: published prediction", fontsize=9)
            ax[1].imshow(vol[mid], cmap="gray")
            ax[1].imshow(np.ma.masked_where(~fixed[mid], fixed[mid]), cmap="winter", alpha=0.45)
            ax[1].set_title("after snapping to the scan", fontsize=9)
            ax[2].imshow(vol[mid], cmap="gray")
            only_before = pred[mid] & ~fixed[mid]
            only_after = fixed[mid] & ~pred[mid]
            ax[2].imshow(np.ma.masked_where(~only_before, only_before), cmap="autumn", alpha=0.6)
            ax[2].imshow(np.ma.masked_where(~only_after, only_after), cmap="winter", alpha=0.6)
            ax[2].set_title("what moved (red out, blue in)", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "figs", "snap.png"), dpi=110)
        plt.close(fig)
        print("wrote results/figs/snap.png")


if __name__ == "__main__":
    main()
