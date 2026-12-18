"""Snap a published surface prediction onto the laminar evidence.

The audit says a predicted sheet typically sits a couple of voxels off the
lamina the scan actually shows, and that some predicted surface has no lamina
under it at all. Both are fixable after the fact: move each predicted sheet
along its own normal onto the nearest evidence peak, and drop the stretches
that have no peak to move to. Nothing is retrained and nothing needs a GPU.
"""

from __future__ import annotations

import numpy as np

from . import audit as A
from . import fields as F


def snap(
    pred: np.ndarray,
    evidence: np.ndarray,
    ev_normals: np.ndarray,
    *,
    radius: int = 6,
    threshold: float | None = None,
    threshold_quantile: float = 0.15,
    max_shift: float = 4.0,
    half_width: float | None = None,
    drop_unsupported: bool = True,
    normals: str = "evidence",
):
    """Return (corrected prediction, per-sheet shift map, statistics).

    ``max_shift`` caps how far a sheet may move, so that a sheet whose nearest
    peak belongs to its neighbour is left where it is rather than dragged onto
    the wrong lamina. ``half_width`` sets how thick the rewritten band is. Left at
    ``None`` it is read off the prediction being corrected: its mean band
    thickness is its occupied voxels divided by its band centres, and the
    rewritten band is given the same thickness. A correction that quietly
    thins the surface would lose laminae the prediction used to cover and
    would make the other numbers hard to read, and the right thickness is not
    the same on every scan: on PHerc0332 it comes out near the 1.25 that was
    hand-set there, on PHerc0175A nearer 1.7.

    ``normals`` chooses the direction each sheet is moved along.
    ``"prediction"`` uses the prediction's own surface normal, which is what
    the first version did. That only works where the prediction is already
    smooth: on scrolls where its sheets are rough the normal is tens of
    degrees out and moving along it drags the sheet sideways instead of onto
    the lamina. ``"evidence"`` instead takes the normal from the Hessian of
    the scan at the same place, sign-aligned to the prediction's normal so the
    sign-free eigenvector does not flip the move. The eigenvector stays
    meaningful in the dark gap between two laminae, where the plateness score
    is zero, so no fallback is needed there. ``"auto"`` uses the scan's normal
    only where the evidence is at least half the peak threshold.

    ``threshold`` is how strong a peak has to be before a sheet is moved onto
    it. Left at ``None`` it is read off this crop: the ``threshold_quantile``
    quantile of the strongest evidence available along each sheet's own
    normal. A fixed number cannot travel between scans, because the evidence
    field's range depends on the beam energy and the state of the papyrus; on
    a 9.36 um 113 keV scan the same 0.4 that accepted 55 per cent of sheets on
    PHerc0332 accepted only 16 per cent, so most of the surface was left where
    it was. The quantile keeps the accepted share of the surface the same on
    every scan. Its default was chosen once on the synthetic phantom, where
    the sheet positions are known exactly, by sweeping it against the true
    error: see ``results/quantile_sweep.csv``. Below about 0.2 the true error
    stops falling, and a prediction that was already correct is not made worse
    at any setting, so 0.15 is the knee rather than a tuned number.
    """
    if normals not in ("prediction", "evidence", "auto"):
        raise ValueError(f"unknown normals mode {normals!r}")
    pred = pred.astype(bool)
    pn = A.prediction_normals(pred)
    centres = A.band_centres(pred, pn)
    stats = {
        "n_centres": int(len(centres)),
        "n_moved": 0,
        "n_dropped": 0,
        "mean_shift_vox": float("nan"),
    }
    if len(centres) == 0:
        return pred.copy(), np.zeros(pred.shape, dtype=np.float32), stats

    pts = centres.astype(np.float32)
    dirs = pn[tuple(centres.T)]
    if normals != "prediction":
        en = ev_normals[tuple(centres.T)].astype(np.float32)
        sign = np.sign(np.einsum("ij,ij->i", en, dirs))
        sign[sign == 0] = 1.0
        en = en * sign[:, None]
        norm = np.linalg.norm(en, axis=1)
        ok = norm > 1e-6
        if normals == "auto":
            floor = 0.5 * (threshold if threshold is not None else 0.4)
            ok &= evidence[tuple(centres.T)] >= floor
        dirs = np.where(ok[:, None], en / np.maximum(norm, 1e-6)[:, None], dirs)
        stats["n_scan_normals"] = int(ok.sum())
    prof, taps = A.profile_along(evidence, pts, dirs, radius)
    if threshold is None:
        threshold = float(np.quantile(prof.max(axis=1), threshold_quantile))
    stats["threshold"] = float(threshold)
    offset, _, found = A.nearest_peak(prof, taps, threshold)
    move = found & (np.abs(offset) <= max_shift)

    out = np.zeros(pred.shape, dtype=bool)
    shift_map = np.zeros(pred.shape, dtype=np.float32)

    # Keep the band thickness the original has: rasterise a band of the same
    # half width around each relocated centre.
    # Half-voxel steps, because rounding whole-voxel steps of a tilted sheet
    # leaves holes in the raster wherever the normal is near 45 degrees.
    if half_width is None:
        thickness = float(pred.sum()) / max(len(centres), 1)
        half_width = float(np.clip((thickness - 1.0) / 2.0, 0.5, 3.0))
    stats["half_width"] = float(half_width)
    taps_fill = np.arange(-half_width, half_width + 1e-6, 0.5)
    sel = move if drop_unsupported else np.ones(len(centres), dtype=bool)
    shifted = pts[sel] + np.where(move[sel], offset[sel], 0.0)[:, None] * dirs[sel]
    for t in taps_fill:
        coords = np.rint(shifted + t * dirs[sel]).astype(np.int64)
        for d in range(3):
            np.clip(coords[:, d], 0, pred.shape[d] - 1, out=coords[:, d])
        out[tuple(coords.T)] = True
    shift_map[tuple(centres[move].T)] = np.abs(offset[move])

    stats["n_moved"] = int(move.sum())
    stats["n_dropped"] = int((~move).sum()) if drop_unsupported else 0
    stats["mean_shift_vox"] = float(np.abs(offset[move]).mean()) if move.any() else 0.0
    return out, shift_map, stats


def independent_check(vol: np.ndarray, pred_before: np.ndarray, pred_after: np.ndarray,
                      *, radius: int = 6, threshold: float = 0.4, method: str = "intensity"):
    """Score both predictions against an evidence field the snap did not use.

    Scoring the corrected surface with the same field it was snapped to would
    only prove that the snap ran. The check has to come from elsewhere, so it
    is run against a different evidence field entirely.
    """
    ev, evn = F.evidence_field(vol, method)
    out = {}
    for label, pred in (("before", pred_before), ("after", pred_after)):
        r = A.audit(ev, evn, pred, radius=radius, ev_threshold=threshold,
                    support_threshold=threshold, sample_limit=120_000, block=48)
        out[label] = r
    return out, ev, evn
