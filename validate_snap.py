#!/usr/bin/env python3
"""Ground truth for the correction itself, on the synthetic phantom.

The real-scroll numbers are measured against an evidence field, which is only
a proxy for where the papyrus is. On the phantom the sheet positions are known
exactly, so the error before and after the correction can be stated outright.
Each case injects a known offset into the prediction and, in the dropped
cases, blanks a share of blocks as well.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scrollcheck import audit as A, fields as F, refine as R, synthetic as S  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
OFFSETS = (0.0, 1.0, 2.0, 3.0)
REGIMES = (("clean", False), ("hard", True))


def true_error(pred, dist, radius):
    centres = A._trim(A.band_centres(pred, A.prediction_normals(pred)), pred.shape, radius)
    if len(centres) == 0:
        return float("nan")
    return float(np.median(dist[tuple(centres.T)]))


def sweep(args) -> None:
    """How the chosen threshold quantile affects the true error."""
    rows = []
    for regime, hard in REGIMES:
        vol, phase, _ = S.phantom(shape=tuple(args.shape), pitch=args.pitch,
                                  noise=args.noise, hard=hard, seed=0)
        frac = np.mod(phase, args.pitch)
        dist = np.minimum(frac, args.pitch - frac).astype(np.float32)
        ev, evn = F.evidence_field(vol, "plate-multi")
        for q in args.quantiles:
            for off in OFFSETS:
                pred = S.prediction_from_phase(phase, args.pitch, offset=off)
                fixed, _, stats = R.snap(pred, ev, evn, radius=args.radius,
                                         threshold_quantile=q, drop_unsupported=False)
                rows.append({
                    "regime": regime, "threshold_quantile": q,
                    "injected_offset_vox": off,
                    "true_error_before_vox": round(true_error(pred, dist, args.radius), 3),
                    "true_error_after_vox": round(true_error(fixed, dist, args.radius), 3),
                    "threshold": round(stats["threshold"], 4),
                    "moved_fraction": round(stats["n_moved"] / stats["n_centres"], 4),
                })
                print(f"{regime:5s} q={q:.2f} offset={off:.0f}: "
                      f"{rows[-1]['true_error_before_vox']:.2f} -> "
                      f"{rows[-1]['true_error_after_vox']:.2f} vox "
                      f"(moved {rows[-1]['moved_fraction']:.2f})", flush=True)
    path = os.path.join(OUT, "quantile_sweep.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shape", type=int, nargs=3, default=(48, 128, 128))
    ap.add_argument("--pitch", type=float, default=10.0)
    ap.add_argument("--radius", type=int, default=6)
    ap.add_argument("--noise", type=float, default=8.0)
    ap.add_argument("--quantiles", type=float, nargs="*", default=None,
                    help="sweep these threshold quantiles instead of one run")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if args.quantiles:
        sweep(args)
        return
    rows = []
    for regime, hard in REGIMES:
        vol, phase, _ = S.phantom(shape=tuple(args.shape), pitch=args.pitch,
                                  noise=args.noise, hard=hard, seed=0)
        frac = np.mod(phase, args.pitch)
        dist = np.minimum(frac, args.pitch - frac).astype(np.float32)
        ev, evn = F.evidence_field(vol, "plate-multi")
        for off in OFFSETS:
            for drop in (0.0, 0.25):
                pred = S.prediction_from_phase(phase, args.pitch, offset=off,
                                               drop_fraction=drop)
                fixed, _, stats = R.snap(pred, ev, evn, radius=args.radius,
                                         drop_unsupported=False)
                before = true_error(pred, dist, args.radius)
                after = true_error(fixed, dist, args.radius)
                rows.append({
                    "regime": regime, "injected_offset_vox": off,
                    "dropped_block_fraction": drop,
                    "true_error_before_vox": round(before, 3),
                    "true_error_after_vox": round(after, 3),
                    "threshold": round(stats["threshold"], 4),
                    "half_width": round(stats["half_width"], 3),
                    "moved_fraction": round(stats["n_moved"] / stats["n_centres"], 4),
                })
                print(f"{regime:5s} offset={off:.0f} drop={drop:.2f}: "
                      f"true error {before:.2f} -> {after:.2f} vox "
                      f"(thr {stats['threshold']:.3f}, hw {stats['half_width']:.2f}, "
                      f"moved {stats['n_moved'] / stats['n_centres']:.2f})", flush=True)

    path = os.path.join(OUT, "validate_snap.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


if __name__ == "__main__":
    main()
