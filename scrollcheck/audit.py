"""Audit a surface prediction against the volume's own laminar evidence.

No ground truth is involved anywhere. Every number compares the prediction
with structure that is visible in the raw scan, so the output is a list of
places where the prediction and the scan disagree, ranked worst first.

Three quantities carry the audit:

``support``  whether any laminar evidence peak sits within +/- R voxels of a
             predicted surface voxel, measured along that voxel's own normal.
             Surface with no such peak is surface the scan does not back up,
             which is what bridging across a gap looks like.
``offset``   the distance, in voxels along the normal, from a predicted
             sheet's own mid-surface to the strongest evidence near it. This
             is the positional error of the sheet. It is reported unsigned:
             the normals come from a structure tensor, whose eigenvector has
             no inherent sign, so a signed offset would not be comparable
             between voxels.
``coverage`` the share of evidence ridges that have predicted surface within
             +/- R voxels along the ridge normal. What is missing here is a
             sheet the model did not pick up.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field

import numpy as np

from . import fields as F

EPS = 1e-12


# ------------------------------------------------------------------ sampling
def trilinear(volume: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Sample ``volume`` at float coordinates ``pts`` (N, 3), clamped at edges."""
    shape = np.array(volume.shape, dtype=np.float32)
    p = np.clip(pts, 0.0, shape - 1.0001)
    base = np.floor(p).astype(np.int64)
    frac = (p - base).astype(np.float32)
    out = np.zeros(len(p), dtype=np.float32)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                w = (
                    (frac[:, 0] if dz else 1.0 - frac[:, 0])
                    * (frac[:, 1] if dy else 1.0 - frac[:, 1])
                    * (frac[:, 2] if dx else 1.0 - frac[:, 2])
                )
                idx = (
                    np.minimum(base[:, 0] + dz, volume.shape[0] - 1),
                    np.minimum(base[:, 1] + dy, volume.shape[1] - 1),
                    np.minimum(base[:, 2] + dx, volume.shape[2] - 1),
                )
                out += w * volume[idx]
    return out


def nearest_peak(prof: np.ndarray, taps: np.ndarray, threshold: float):
    """For each profile, the closest local maximum that clears ``threshold``.

    Taking the window's global maximum instead would report the distance to
    whichever lamina happens to be strongest inside the window, so a sheet
    sitting right on its own lamina scores the same as one sitting between
    two. The nearest qualifying peak is what 'is this surface on the sheet'
    actually asks.
    """
    interior = prof[:, 1:-1]
    is_peak = (interior >= prof[:, :-2]) & (interior >= prof[:, 2:]) & (interior >= threshold)
    cost = np.where(is_peak, np.abs(taps[1:-1])[None, :], np.inf)
    pick = cost.argmin(axis=1)
    found = np.isfinite(cost[np.arange(len(cost)), pick])
    offset = taps[1:-1][pick]
    value = interior[np.arange(len(interior)), pick]
    return offset, value, found


def profile_along(volume: np.ndarray, pts: np.ndarray, dirs: np.ndarray, radius: int):
    """Sample ``volume`` at pts + t*dirs for integer t in [-radius, radius]."""
    taps = np.arange(-radius, radius + 1, dtype=np.float32)
    prof = np.empty((len(pts), taps.size), dtype=np.float32)
    for i, t in enumerate(taps):
        prof[:, i] = trilinear(volume, pts + t * dirs)
    return prof, taps


# --------------------------------------------------------------- normals etc.
def prediction_normals(pred: np.ndarray, sigma_d: float = 1.0, sigma_i: float = 2.0) -> np.ndarray:
    """Unit normal of the predicted sheet.

    The gradient of a blurred band vanishes at the band's own centre, which is
    exactly where the audit samples, so the normal comes from the structure
    tensor instead: it averages the two opposing face gradients into one
    sign-free orientation that stays well defined through the band.
    """
    comps = F.structure_tensor(pred.astype(np.float32), sigma_d, sigma_i)
    l1, l2, l3 = F.sym_eigvals(comps)
    return F.eigvector_for(comps, l2, l3)


def band_centres(pred: np.ndarray, normals: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Predicted voxels that sit on the band's own mid-surface.

    Offsets are measured here rather than over the whole band, so the number
    reports where the sheet was placed and not how thick the band is.
    """
    smooth = F.gaussian(pred.astype(np.float32), sigma)
    idx = np.argwhere(pred.astype(bool))
    if len(idx) == 0:
        return idx
    pts = idx.astype(np.float32)
    dirs = normals[tuple(idx.T)]
    here = smooth[tuple(idx.T)]
    fwd = trilinear(smooth, pts + dirs)
    bwd = trilinear(smooth, pts - dirs)
    return idx[(here >= fwd - 1e-6) & (here >= bwd - 1e-6)]


def ridge_mask(evidence: np.ndarray, normals: np.ndarray, threshold: float) -> np.ndarray:
    """Evidence voxels that are a local maximum along their own normal."""
    idx = np.argwhere(evidence >= threshold)
    if len(idx) == 0:
        return np.zeros(evidence.shape, dtype=bool)
    pts = idx.astype(np.float32)
    dirs = normals[tuple(idx.T)]
    here = evidence[tuple(idx.T)]
    keep = np.ones(len(idx), dtype=bool)
    for step in (0.75, 1.5):
        keep &= here >= trilinear(evidence, pts + step * dirs) - 1e-6
        keep &= here >= trilinear(evidence, pts - step * dirs) - 1e-6
    out = np.zeros(evidence.shape, dtype=bool)
    sel = idx[keep]
    out[tuple(sel.T)] = True
    return out


def _trim(idx: np.ndarray, shape, margin: int) -> np.ndarray:
    """Drop samples within ``margin`` voxels of the crop face."""
    keep = np.ones(len(idx), dtype=bool)
    for d in range(3):
        keep &= (idx[:, d] >= margin) & (idx[:, d] < shape[d] - margin)
    return idx[keep]


def _subsample(idx: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    if limit and len(idx) > limit:
        return idx[rng.choice(len(idx), size=limit, replace=False)]
    return idx


# ------------------------------------------------------------------- results
@dataclass
class AuditResult:
    n_pred_voxels: int
    n_sampled_pred: int
    n_ridge_voxels: int
    n_sampled_ridge: int
    support_rate: float
    median_abs_offset: float
    p90_abs_offset: float
    offset_gt1_rate: float
    coverage_rate: float
    median_normal_angle_deg: float
    p90_normal_angle_deg: float
    pred_volume_fraction: float
    ridge_volume_fraction: float
    blocks: list = dc_field(default_factory=list)

    def as_row(self) -> dict:
        row = {k: v for k, v in self.__dict__.items() if k != "blocks"}
        return row


def audit(
    evidence: np.ndarray,
    ev_normals: np.ndarray,
    pred: np.ndarray,
    *,
    radius: int = 8,
    ev_threshold: float = 0.25,
    support_threshold: float = 0.25,
    sample_limit: int = 150_000,
    block: int = 64,
    margin: int = 8,
    seed: int = 0,
) -> AuditResult:
    rng = np.random.default_rng(seed)
    pred_bool = pred.astype(bool)
    pn = prediction_normals(pred_bool)

    pred_idx_all = band_centres(pred_bool, pn)
    if margin > 0 and len(pred_idx_all):
        pred_idx_all = _trim(pred_idx_all, evidence.shape, margin)
    pred_idx = _subsample(pred_idx_all, sample_limit, rng)
    if len(pred_idx):
        pts = pred_idx.astype(np.float32)
        dirs = pn[tuple(pred_idx.T)]
        prof, taps = profile_along(evidence, pts, dirs, radius)
        offset, support, ok = nearest_peak(prof, taps, support_threshold)
        support_rate = float(ok.mean())
        abs_off = np.abs(offset[ok]) if ok.any() else np.array([np.nan])
        # Read the evidence normal where the evidence actually is, not at the
        # predicted voxel: when a band sits in a gap the normal under it is
        # meaningless, and comparing against it would report noise.
        at = pts + offset[:, None] * dirs
        evn_here = np.stack(
            [trilinear(np.ascontiguousarray(ev_normals[..., c]), at) for c in range(3)],
            axis=-1,
        )
        evn_here /= np.linalg.norm(evn_here, axis=-1, keepdims=True) + EPS
        cos = np.abs(np.einsum("ij,ij->i", dirs, evn_here))
        angle = np.degrees(np.arccos(np.clip(cos, 0.0, 1.0)))
        angle_ok = angle[ok] if ok.any() else np.array([np.nan])
    else:
        support_rate = float("nan")
        abs_off = angle_ok = np.array([np.nan])
        offset = support = np.array([])

    ridges = ridge_mask(evidence, ev_normals, ev_threshold)
    ridge_idx_all = np.argwhere(ridges)
    if margin > 0 and len(ridge_idx_all):
        ridge_idx_all = _trim(ridge_idx_all, evidence.shape, margin)
    ridge_idx = _subsample(ridge_idx_all, sample_limit, rng)
    if len(ridge_idx):
        rpts = ridge_idx.astype(np.float32)
        rdirs = ev_normals[tuple(ridge_idx.T)]
        rprof, _ = profile_along(pred_bool.astype(np.float32), rpts, rdirs, radius)
        covered = rprof.max(axis=1) >= 0.5
        coverage_rate = float(covered.mean())
    else:
        coverage_rate = float("nan")
        covered = np.array([], dtype=bool)

    blocks = _block_table(
        evidence.shape, block, pred_idx, ok if len(pred_idx) else np.array([], dtype=bool),
        np.abs(offset) if len(pred_idx) else np.array([]),
        ridge_idx, covered,
    )

    return AuditResult(
        n_pred_voxels=int(pred_bool.sum()),
        n_sampled_pred=int(len(pred_idx)),
        n_ridge_voxels=int(ridges.sum()),
        n_sampled_ridge=int(len(ridge_idx)),
        support_rate=support_rate,
        median_abs_offset=float(np.nanmedian(abs_off)),
        p90_abs_offset=float(np.nanpercentile(abs_off, 90)),
        offset_gt1_rate=float(np.mean(abs_off > 1.0)),
        coverage_rate=coverage_rate,
        median_normal_angle_deg=float(np.nanmedian(angle_ok)),
        p90_normal_angle_deg=float(np.nanpercentile(angle_ok, 90)),
        pred_volume_fraction=float(pred_bool.mean()),
        ridge_volume_fraction=float(ridges.mean()),
        blocks=blocks,
    )


def _block_table(shape, block, pred_idx, ok, abs_off, ridge_idx, covered):
    """Per-block support, offset and coverage, worst block first."""
    if block <= 0:
        return []
    nb = [int(np.ceil(s / block)) for s in shape]
    acc: dict[tuple[int, int, int], dict] = {}

    def slot(key):
        return acc.setdefault(key, {"n_pred": 0, "n_ok": 0, "off": [], "n_ridge": 0, "n_cov": 0})

    if len(pred_idx):
        keys = pred_idx // block
        for i in range(len(pred_idx)):
            s = slot(tuple(keys[i]))
            s["n_pred"] += 1
            if ok[i]:
                s["n_ok"] += 1
                s["off"].append(abs_off[i])
    if len(ridge_idx):
        keys = ridge_idx // block
        for i in range(len(ridge_idx)):
            s = slot(tuple(keys[i]))
            s["n_ridge"] += 1
            if covered[i]:
                s["n_cov"] += 1

    rows = []
    for key, s in acc.items():
        if s["n_pred"] < 50 and s["n_ridge"] < 50:
            continue
        sup = s["n_ok"] / s["n_pred"] if s["n_pred"] else float("nan")
        cov = s["n_cov"] / s["n_ridge"] if s["n_ridge"] else float("nan")
        med = float(np.median(s["off"])) if s["off"] else float("nan")
        worst = np.nanmean([1.0 - sup, 1.0 - cov])
        rows.append(
            {
                "block_z": int(key[0]) * block,
                "block_y": int(key[1]) * block,
                "block_x": int(key[2]) * block,
                "n_pred": s["n_pred"],
                "support_rate": sup,
                "median_abs_offset": med,
                "n_ridge": s["n_ridge"],
                "coverage_rate": cov,
                "disagreement": float(worst),
            }
        )
    rows.sort(key=lambda r: -r["disagreement"])
    _ = nb
    return rows
