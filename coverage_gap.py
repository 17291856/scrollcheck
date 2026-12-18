#!/usr/bin/env python3
"""How much of a published surface prediction lies where the scan has no data.

The masked volumes do not cover everywhere the surface predictions claim
papyrus. Where a volume chunk is simply absent from the bucket, the scan has
nothing to say about that place, yet the prediction asserts sheet there. Any
downstream step that trusts the prediction will carry that surface forward,
and anyone measuring a prediction against the scan will read those voxels as
a failure of the scan rather than of the prediction.

This walks the coarsest scale where the two pyramids share a grid and reports,
per scroll, what fraction of the predicted surface sits outside the scan, plus
the worst whole blocks so they can be looked at. It reads coarse data only, so
it is cheap to re-run when a prediction is republished.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scrollcheck.datasets import SCROLLS, matched_volume_level   # noqa: E402
from scrollcheck.zarrio import ZarrArray                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
CACHE = os.environ.get("SCROLLCHECK_CACHE") or os.path.join(HERE, "cache")


def walk(pred: ZarrArray, vol: ZarrArray, step: int):
    for z in range(0, pred.shape[0], step):
        for y in range(0, pred.shape[1], step):
            for x in range(0, pred.shape[2], step):
                size = tuple(min(step, pred.shape[d] - (z, y, x)[d]) for d in range(3))
                p = pred.crop((z, y, x), size) > 0
                if not p.any():
                    continue
                v = vol.crop((z, y, x), size) > 0
                yield (z, y, x), p, v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scrolls", nargs="*", default=sorted(SCROLLS))
    ap.add_argument("--level", type=int, default=3, help="prediction scale to walk")
    ap.add_argument("--step", type=int, default=192, help="block side at that scale")
    ap.add_argument("--worst", type=int, default=12)
    ap.add_argument("--figure", action="store_true",
                    help="also draw a mid-slice of scan coverage against the prediction")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    summary, blocks, slices = [], [], []
    for key in args.scrolls:
        ds = SCROLLS[key]
        pred = ZarrArray(ds.prediction_level(args.level), cache_dir=CACHE)
        vol = ZarrArray(matched_volume_level(ds, args.level, cache_dir=CACHE), cache_dir=CACHE)
        scale = 1 << args.level
        n_pred = n_outside = 0
        worst = []
        for origin, p, v in walk(pred, vol, args.step):
            tot = int(p.sum())
            out = int((p & ~v).sum())
            n_pred += tot
            n_outside += out
            worst.append({
                "scroll": key,
                "z": origin[0] * scale, "y": origin[1] * scale, "x": origin[2] * scale,
                "block_side_full_res": args.step * scale,
                "predicted_voxels": tot,
                "outside_scan": out,
                "outside_fraction": round(out / tot, 4),
            })
            print(f"  {key} block {origin} pred={tot} outside={out} "
                  f"({out / tot:.3f})", flush=True)
        if args.figure:
            mid = pred.shape[0] // 2
            side = (min(pred.shape[1], 512), min(pred.shape[2], 512))
            o = (mid, (pred.shape[1] - side[0]) // 2, (pred.shape[2] - side[1]) // 2)
            slices.append((
                key,
                vol.crop(o, (1,) + side)[0],
                pred.crop(o, (1,) + side)[0] > 0,
            ))
        worst.sort(key=lambda r: (-r["outside_fraction"], -r["outside_scan"]))
        blocks.extend(worst[: args.worst])
        frac = n_outside / n_pred if n_pred else float("nan")
        summary.append({
            "scroll": key, "level": args.level,
            "volume": matched_volume_level(ds, args.level, cache_dir=CACHE),
            "prediction": ds.prediction_level(args.level),
            "predicted_voxels": n_pred, "outside_scan": n_outside,
            "outside_fraction": round(frac, 5),
            "blocks_with_any_prediction": len(worst),
            "blocks_entirely_outside": sum(1 for r in worst if r["outside_fraction"] > 0.999),
        })
        print(f"{key}: {frac:.2%} of predicted surface lies outside the masked scan "
              f"({n_outside}/{n_pred} voxels at level {args.level})", flush=True)

    with open(os.path.join(OUT, "coverage_gap.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(OUT, "coverage_gap_blocks.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(blocks[0]))
        w.writeheader()
        w.writerows(blocks)
    print("wrote results/coverage_gap.csv and results/coverage_gap_blocks.csv")

    if slices:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
        fig, axes = plt.subplots(1, len(slices), figsize=(4.2 * len(slices), 4.4), squeeze=False)
        for ax, (key, v, p) in zip(axes[0], slices):
            ax.set_xticks([]); ax.set_yticks([])
            ax.imshow(v, cmap="gray")
            scanned = v > 0
            ax.imshow(np.ma.masked_where(scanned, np.ones_like(v)), cmap="autumn", alpha=0.25)
            ax.imshow(np.ma.masked_where(~(p & ~scanned), p), cmap="cool", alpha=0.85)
            ax.imshow(np.ma.masked_where(~(p & scanned), p), cmap="summer", alpha=0.6)
            ax.set_title(f"{key}: predicted surface\ngreen inside the scan, blue outside",
                         fontsize=9)
        fig.tight_layout()
        path = os.path.join(OUT, "figs", "coverage_gap.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    main()
