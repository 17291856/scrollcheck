"""Classical scalar/vector fields computed from a raw scroll crop.

Everything here is numpy only and runs on a CPU. The point of the module is
the structure tensor: for a papyrus lamina the smoothed intensity gradient
points along the sheet normal, so the tensor has one large eigenvalue and two
small ones. That gives both a sheet-likeness score and a normal direction
without any learned model, which is what makes it usable as an independent
reference when auditing a learned surface prediction.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


# ---------------------------------------------------------------- smoothing
def gaussian_kernel(sigma: float, truncate: float = 3.0) -> np.ndarray:
    radius = max(1, int(round(truncate * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


def correlate1d(a: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    """Reflect-padded 1-D correlation, written as a sum of shifted slices."""
    radius = k.size // 2
    pad = [(0, 0)] * a.ndim
    pad[axis] = (radius, radius)
    ap = np.pad(a, pad, mode="reflect")
    out = np.zeros_like(a, dtype=np.float32)
    for i, w in enumerate(k):
        if w == 0.0:
            continue
        sl = [slice(None)] * a.ndim
        sl[axis] = slice(i, i + a.shape[axis])
        out += w * ap[tuple(sl)]
    return out


def gaussian(a: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return a.astype(np.float32, copy=True)
    k = gaussian_kernel(sigma)
    out = a.astype(np.float32, copy=False)
    for axis in range(a.ndim):
        out = correlate1d(out, k, axis)
    return out


def gradients(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Central differences with edge replication, one array per axis."""
    grads = []
    for axis in range(3):
        fwd = np.roll(a, -1, axis=axis)
        bwd = np.roll(a, 1, axis=axis)
        g = 0.5 * (fwd - bwd)
        sl_hi = [slice(None)] * 3
        sl_hi[axis] = 0
        sl_lo = [slice(None)] * 3
        sl_lo[axis] = -1
        g[tuple(sl_hi)] = 0.0
        g[tuple(sl_lo)] = 0.0
        grads.append(g.astype(np.float32, copy=False))
    return tuple(grads)


# ----------------------------------------------------------- structure tensor
def structure_tensor(vol: np.ndarray, sigma_d: float, sigma_i: float) -> tuple[np.ndarray, ...]:
    """Return the six independent components (zz, yy, xx, zy, zx, yx)."""
    smooth = gaussian(vol.astype(np.float32), sigma_d)
    gz, gy, gx = gradients(smooth)
    comps = (gz * gz, gy * gy, gx * gx, gz * gy, gz * gx, gy * gx)
    return tuple(gaussian(c, sigma_i) for c in comps)


def sym_eigvals(comps: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form eigenvalues of a symmetric 3x3 field, descending."""
    a11, a22, a33, a12, a13, a23 = comps
    q = (a11 + a22 + a33) / 3.0
    p2 = (
        (a11 - q) ** 2
        + (a22 - q) ** 2
        + (a33 - q) ** 2
        + 2.0 * (a12 ** 2 + a13 ** 2 + a23 ** 2)
    )
    p = np.sqrt(np.maximum(p2 / 6.0, 0.0)) + EPS
    b11, b22, b33 = (a11 - q) / p, (a22 - q) / p, (a33 - q) / p
    b12, b13, b23 = a12 / p, a13 / p, a23 / p
    det = (
        b11 * (b22 * b33 - b23 * b23)
        - b12 * (b12 * b33 - b23 * b13)
        + b13 * (b12 * b23 - b22 * b13)
    )
    r = np.clip(det / 2.0, -1.0, 1.0)
    phi = np.arccos(r) / 3.0
    l1 = q + 2.0 * p * np.cos(phi)
    l3 = q + 2.0 * p * np.cos(phi + 2.0 * np.pi / 3.0)
    l2 = 3.0 * q - l1 - l3
    return l1, l2, l3


def eigvector_for(comps: tuple[np.ndarray, ...], other_a: np.ndarray, other_b: np.ndarray) -> np.ndarray:
    """Unit eigenvector of the eigenvalue that is *not* ``other_a``/``other_b``.

    Built from (A - other_a I)(A - other_b I), whose columns all lie along the
    remaining eigenvector; the longest column is the numerically safe one.
    """
    l2, l3 = other_a, other_b
    a11, a22, a33, a12, a13, a23 = comps
    m11, m22, m33 = a11 - l2, a22 - l2, a33 - l2
    n11, n22, n33 = a11 - l3, a22 - l3, a33 - l3
    cols = []
    cols.append(np.stack([m11 * n11 + a12 * a12 + a13 * a13,
                          a12 * n11 + m22 * a12 + a23 * a13,
                          a13 * n11 + a23 * a12 + m33 * a13], axis=-1))
    cols.append(np.stack([m11 * a12 + a12 * n22 + a13 * a23,
                          a12 * a12 + m22 * n22 + a23 * a23,
                          a13 * a12 + a23 * n22 + m33 * a23], axis=-1))
    cols.append(np.stack([m11 * a13 + a12 * a23 + a13 * n33,
                          a12 * a13 + m22 * a23 + a23 * n33,
                          a13 * a13 + a23 * a23 + m33 * n33], axis=-1))
    stacked = np.stack(cols, axis=-2)                      # (..., 3 cols, 3 rows)
    norms = np.linalg.norm(stacked, axis=-1)
    pick = np.argmax(norms, axis=-1)
    vec = np.take_along_axis(stacked, pick[..., None, None], axis=-2)[..., 0, :]
    vec /= np.linalg.norm(vec, axis=-1, keepdims=True) + EPS
    return vec.astype(np.float32)


def sheetness(vol: np.ndarray, sigma_d: float, sigma_i: float, contrast: float | None = None):
    """Sheet-likeness in [0, 1] plus the unit normal field, at one scale.

    The score multiplies two factors: how plate-like the tensor is,
    (l1 - l2) / l1, and how much gradient energy there is at all, saturated
    against ``contrast`` so that flat regions score near zero.
    """
    comps = structure_tensor(vol, sigma_d, sigma_i)
    l1, l2, l3 = sym_eigvals(comps)
    plate = (l1 - l2) / (l1 + EPS)
    if contrast is None:
        contrast = float(np.percentile(l1, 90)) or 1.0
    energy = 1.0 - np.exp(-l1 / (2.0 * contrast + EPS))
    score = np.clip(plate, 0.0, 1.0) * energy
    normal = eigvector_for(comps, l2, l3)
    return score.astype(np.float32), normal, float(contrast)


def multiscale_sheetness(vol: np.ndarray, scales=(1.0, 2.0, 3.0), ratio: float = 1.5):
    """Max sheetness over scales, keeping the winning scale's normal."""
    best = None
    best_normal = None
    best_scale = None
    contrasts = {}
    for s in scales:
        score, normal, contrast = sheetness(vol, sigma_d=s, sigma_i=s * ratio)
        contrasts[s] = contrast
        if best is None:
            best, best_normal = score, normal
            best_scale = np.full(score.shape, s, dtype=np.float32)
        else:
            take = score > best
            best = np.where(take, score, best)
            best_normal = np.where(take[..., None], normal, best_normal)
            best_scale = np.where(take, np.float32(s), best_scale)
    return best, best_normal.astype(np.float32), best_scale, contrasts


# ------------------------------------------------------------------ Hessian
def hessian(vol: np.ndarray, sigma: float) -> tuple[np.ndarray, ...]:
    """Scale-normalised Hessian of the smoothed volume (zz, yy, xx, zy, zx, yx).

    Multiplying by sigma**2 is Lindeberg's gamma=1 normalisation, which makes
    the eigenvalues comparable between scales so a max over scales is meaningful.
    """
    s = gaussian(vol.astype(np.float32), sigma)
    gz, gy, gx = gradients(s)
    gzz, gzy, gzx = gradients(gz)
    _, gyy, gyx = gradients(gy)
    _, _, gxx = gradients(gx)
    w = np.float32(max(sigma, 1.0) ** 2)
    return tuple(w * c for c in (gzz, gyy, gxx, gzy, gzx, gyx))


def plateness(vol: np.ndarray, sigma: float, contrast: float | None = None):
    """Bright-sheet (plate) response in [0, 1] plus the unit sheet normal.

    A bright lamina in a dark matrix is a ridge in 3-D: the Hessian has one
    strongly negative eigenvalue along the sheet normal and two near zero in
    the sheet plane. The score is how plate-like that spectrum is, saturated
    against the local contrast so that flat matrix scores near zero.
    """
    comps = hessian(vol, sigma)
    l1, l2, l3 = sym_eigvals(comps)
    # Order by magnitude, not by sign: a bright sheet is the case where the
    # largest-magnitude eigenvalue is negative and the other two are small.
    # Ordering by signed value instead lets a dark gap between two sheets
    # score as a plate, because there the extreme eigenvalue is positive.
    stack = np.stack([l1, l2, l3], axis=-1)
    order = np.argsort(np.abs(stack), axis=-1)
    la = np.take_along_axis(stack, order[..., 0:1], axis=-1)[..., 0]
    lb = np.take_along_axis(stack, order[..., 1:2], axis=-1)[..., 0]
    lc = np.take_along_axis(stack, order[..., 2:3], axis=-1)[..., 0]
    plate = np.where(np.abs(lc) > EPS, (np.abs(lc) - np.abs(lb)) / (np.abs(lc) + EPS), 0.0)
    plate = np.where(lc < 0, plate, 0.0)
    frob = np.sqrt(l1 ** 2 + l2 ** 2 + l3 ** 2)
    if contrast is None:
        contrast = 0.5 * float(np.percentile(frob, 99.5)) or 1.0
    energy = 1.0 - np.exp(-(frob ** 2) / (2.0 * contrast ** 2 + EPS))
    score = np.clip(plate, 0.0, 1.0) * energy
    normal = eigvector_for(comps, la, lb)
    return score.astype(np.float32), normal, float(contrast)


def multiscale_plateness(vol: np.ndarray, scales=(1.5, 2.0, 3.0)):
    """Max plate response over scales, keeping the winning scale's normal."""
    best = best_normal = best_scale = None
    contrasts = {}
    for s in scales:
        score, normal, contrast = plateness(vol, s)
        contrasts[s] = contrast
        if best is None:
            best, best_normal = score, normal
            best_scale = np.full(score.shape, s, dtype=np.float32)
        else:
            take = score > best
            best = np.where(take, score, best)
            best_normal = np.where(take[..., None], normal, best_normal)
            best_scale = np.where(take, np.float32(s), best_scale)
    return best.astype(np.float32), best_normal.astype(np.float32), best_scale, contrasts


# --------------------------------------------------------------- baselines
def intensity_evidence(vol: np.ndarray, sigma: float = 1.5):
    """Simplest possible reference: the blurred intensity itself.

    Laminae are brighter than the matrix, so a smoothed and rescaled
    intensity already works as a crude evidence field. Its normal still has
    to come from the structure tensor, because intensity alone has no
    orientation at a ridge crest.
    """
    smooth = gaussian(vol.astype(np.float32), sigma)
    lo, hi = np.percentile(smooth, (5.0, 99.5))
    score = np.clip((smooth - lo) / max(hi - lo, EPS), 0.0, 1.0)
    comps = structure_tensor(vol, sigma, sigma * 1.5)
    _, l2, l3 = sym_eigvals(comps)
    normal = eigvector_for(comps, l2, l3)
    return score.astype(np.float32), normal


EVIDENCE_METHODS = ("intensity", "structure", "plate-single", "plate-multi")


def evidence_field(vol: np.ndarray, method: str = "plate-multi", **kw):
    """Return (evidence in [0, 1], unit normal field) for a named method."""
    if method == "intensity":
        return intensity_evidence(vol, **kw)
    if method == "structure":
        score, normal, _ = sheetness(vol, kw.get("sigma_d", 2.0), kw.get("sigma_i", 3.0))
        return score, normal
    if method == "plate-single":
        score, normal, _ = plateness(vol, kw.get("sigma", 2.0))
        return score, normal
    if method == "plate-multi":
        score, normal, _, _ = multiscale_plateness(vol, kw.get("scales", (1.5, 2.0, 3.0)))
        return score, normal
    raise ValueError(f"unknown evidence method {method!r}")
