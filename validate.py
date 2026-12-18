#!/usr/bin/env python3
"""Ground-truth check of the audit metrics on a synthetic rolled-sheet phantom.

The phantom's sheet positions are known, so a 'prediction' can be built from
the same phase field with a chosen radial offset and a chosen share of blocks
blanked. A metric that works has to read those two numbers back. The table
this writes is what justifies trusting the same metrics on a real crop, where
no ground truth exists.
"""

from __future__ import annotations

import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scrollcheck import audit as A, fields as F, synthetic as S  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CASES = [(0, 0.0), (1, 0.0), (2, 0.0), (3, 0.0), (0, 0.25), (2, 0.25), (0, 0.5)]
NOISES = (4.0, 8.0, 16.0)
REGIMES = (("clean", False), ("hard", True))


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for regime, hard in REGIMES:
      for noise in NOISES:
        vol, phase, _ = S.phantom(shape=(48, 128, 128), noise=noise, hard=hard, seed=0)
        for method in F.EVIDENCE_METHODS:
            t0 = time.time()
            ev, evn = F.evidence_field(vol, method)
            build_s = time.time() - t0
            for off, drop in CASES:
                pred = S.prediction_from_phase(phase, 10.0, offset=off, drop_fraction=drop, seed=2)
                r = A.audit(ev, evn, pred, radius=6, ev_threshold=0.4,
                            sample_limit=40_000, block=32)
                rows.append(
                    {
                        "regime": regime,
                        "noise_sigma": noise,
                        "method": method,
                        "injected_offset_vox": off,
                        "injected_drop": drop,
                        "measured_abs_offset_vox": round(r.median_abs_offset, 3),
                        "offset_error_vox": round(abs(r.median_abs_offset - off), 3),
                        "measured_coverage": round(r.coverage_rate, 4),
                        "coverage_error": round(abs(r.coverage_rate - (1.0 - drop)), 4),
                        "support_rate": round(r.support_rate, 4),
                        "median_normal_angle_deg": round(r.median_normal_angle_deg, 2),
                        "ridge_volume_fraction": round(r.ridge_volume_fraction, 4),
                        "field_seconds": round(build_s, 2),
                    }
                )
                print(
                    f"{regime:5s} noise={noise:4.1f} {method:13s} off={off} drop={drop:.2f} "
                    f"-> off={r.median_abs_offset:5.2f} cov={r.coverage_rate:5.3f} "
                    f"ang={r.median_normal_angle_deg:5.1f}"
                )
    path = os.path.join(OUT, "validation.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {path} ({len(rows)} rows)")

    print("\nmean absolute error by method (lower is better)")
    for regime, _ in REGIMES:
      print(f" {regime}:")
      for method in F.EVIDENCE_METHODS:
        sel = [r for r in rows if r["method"] == method and r["regime"] == regime]
        oe = np.mean([r["offset_error_vox"] for r in sel])
        ce = np.mean([r["coverage_error"] for r in sel])
        ang = np.mean([r["median_normal_angle_deg"] for r in sel])
        rf = np.mean([r["ridge_volume_fraction"] for r in sel])
        print(f"  {method:13s} offset {oe:5.2f} vox   coverage {ce:6.3f}   "
              f"normal {ang:5.1f} deg   ridge frac {rf:.3f}")


if __name__ == "__main__":
    main()
