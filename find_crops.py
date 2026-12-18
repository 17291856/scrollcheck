#!/usr/bin/env python3
"""Pick test crops for a scroll without looking at the answer first.

Reads a coarse level of the published prediction, scores every candidate
192-voxel block by how much predicted sheet it holds, keeps the blocks whose
occupancy sits in a sensible band, spreads the picks out so they are not all
the same neighbourhood, then confirms each pick at full resolution. Writing
the crops down this way keeps the choice of test region out of the author's
hands: the rule is published, not the coordinates.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scrollcheck.datasets import SCROLLS, matched_volume_level  # noqa: E402
from scrollcheck.zarrio import ZarrArray                      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
CACHE = os.path.join(HERE, "cache")
COARSE_LEVEL = 3          # 1/8 of the matched grid
COARSE_STEP = 8


def candidates(ds, *, size: int, span: int, lo: float, hi: float, sep: int, want: int,
               min_scanned: float = 0.9):
    pred3 = ZarrArray(ds.prediction_level(COARSE_LEVEL), cache_dir=CACHE)
    vol3 = ZarrArray(matched_volume_level(ds, COARSE_LEVEL, cache_dir=CACHE), cache_dir=CACHE)
    block = size // COARSE_STEP                       # candidate block side, coarse voxels
    centre = [s // 2 for s in pred3.shape]
    half = span // 2
    origin3 = tuple(max(0, c - half) for c in centre)
    span3 = tuple(min(span, pred3.shape[d] - origin3[d]) for d in range(3))
    span3 = tuple((s // block) * block for s in span3)
    if min(span3) < block:
        raise SystemExit(f"{ds.name}: coarse level too small for a {size} crop")
    occ = (pred3.crop(origin3, span3) > 0).astype(np.float32)
    n = tuple(s // block for s in span3)
    dens = occ.reshape(n[0], block, n[1], block, n[2], block).mean(axis=(1, 3, 5))
    # The masked scan does not cover everywhere the prediction claims surface,
    # so a block is only a fair test region if the scan is actually there.
    scanned = (vol3.crop(origin3, span3) > 0).astype(np.float32)
    scanned = scanned.reshape(n[0], block, n[1], block, n[2], block).mean(axis=(1, 3, 5))
    dens = np.where(scanned >= min_scanned, dens, 0.0)

    order = np.argsort(dens, axis=None)[::-1]
    picked: list[tuple[tuple[int, int, int], float]] = []
    for flat in order:
        idx = np.unravel_index(flat, dens.shape)
        d = float(dens[idx])
        if d < lo or d > hi:
            continue
        if any(max(abs(idx[k] - p[k]) for k in range(3)) < sep for p, _ in picked):
            continue
        picked.append((tuple(int(i) for i in idx), d))
        if len(picked) >= want:
            break
    out = []
    for idx, d in picked:
        o3 = tuple(origin3[k] + idx[k] * block for k in range(3))
        out.append((tuple(int(v * COARSE_STEP) for v in o3), d))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scrolls", nargs="*", default=sorted(SCROLLS))
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--span", type=int, default=288, help="coarse-level slab side to search")
    ap.add_argument("--lo", type=float, default=0.06)
    ap.add_argument("--hi", type=float, default=0.32)
    ap.add_argument("--sep", type=int, default=2, help="minimum gap between picks, in blocks")
    ap.add_argument("--want", type=int, default=4)
    ap.add_argument("--min-scanned", type=float, default=0.9,
                    help="fraction of the block the masked scan must actually cover")
    ap.add_argument("--confirm", action="store_true", help="re-read each pick at full resolution")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    table: dict[str, list] = {}
    for key in args.scrolls:
        ds = SCROLLS[key]
        picks = candidates(
            ds, size=args.size, span=args.span,
            lo=args.lo, hi=args.hi, sep=args.sep, want=args.want,
            min_scanned=args.min_scanned,
        )
        rows = []
        pred = ZarrArray(ds.prediction, cache_dir=CACHE) if args.confirm else None
        for i, (origin, coarse) in enumerate(picks):
            row = {"name": f"c{i}", "origin": list(origin), "coarse_fraction": round(coarse, 4)}
            if pred is not None:
                crop = pred.crop(origin, (args.size,) * 3) > 0
                row["fraction"] = round(float(crop.mean()), 4)
            rows.append(row)
            print(f"{ds.name} {row['name']} origin={origin} coarse={coarse:.3f} "
                  f"{'full=' + format(row.get('fraction', float('nan')), '.4f') if pred else ''}",
                  flush=True)
        table[key] = rows

    path = os.path.join(OUT, "crops.json")
    with open(path, "w") as fh:
        json.dump(table, fh, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
