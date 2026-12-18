#!/usr/bin/env python3
"""How much the real-crop numbers move when the two knobs move.

Support and coverage both depend on a search radius and an evidence
threshold. A single number from a single setting is not worth much, so this
walks both knobs over one crop and writes the table.
"""
from __future__ import annotations
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scrollcheck import audit as A, fields as F                     # noqa: E402
from scrollcheck.zarrio import ZarrArray                            # noqa: E402
from scrollcheck.datasets import DEFAULT_SCROLL, SCROLLS            # noqa: E402
from run_audit import CACHE, OUT, crop_list                          # noqa: E402

def main() -> None:
    import argparse, json
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scroll", default=DEFAULT_SCROLL, choices=sorted(SCROLLS))
    ap.add_argument("--crops-file", default=os.path.join(OUT, "crops.json"))
    ap.add_argument("--legacy-crops", action="store_true")
    args = ap.parse_args()
    ds = SCROLLS[args.scroll]
    VOXEL_UM = ds.voxel_um
    name, origin = crop_list(ds, args.crops_file, args.legacy_crops)[0]
    name = f"{ds.name} {name}"
    size = (192, 192, 192)
    vol = ZarrArray(ds.volume, cache_dir=CACHE).crop(origin, size)
    pred = ZarrArray(ds.prediction, cache_dir=CACHE).crop(origin, size) > 0
    ev, evn = F.evidence_field(vol, "plate-multi")
    rows = []
    for radius in (4, 6, 8):
        for thr in (0.25, 0.40, 0.55):
            r = A.audit(ev, evn, pred, radius=radius, ev_threshold=thr,
                        support_threshold=thr, sample_limit=120_000, block=48)
            rows.append({
                "crop": name, "radius_vox": radius, "threshold": thr,
                "support_rate": round(r.support_rate, 4),
                "median_abs_offset_vox": round(r.median_abs_offset, 3),
                "median_abs_offset_um": round(r.median_abs_offset * VOXEL_UM, 1),
                "coverage_rate": round(r.coverage_rate, 4),
                "median_normal_angle_deg": round(r.median_normal_angle_deg, 2),
                "ridge_volume_fraction": round(r.ridge_volume_fraction, 4),
            })
            print(f"radius={radius} thr={thr:.2f} support={r.support_rate:.3f} "
                  f"|off|={r.median_abs_offset:.2f} cov={r.coverage_rate:.3f} "
                  f"ang={r.median_normal_angle_deg:.1f}")
    path = os.path.join(OUT, "sensitivity.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", path)

if __name__ == "__main__":
    main()
