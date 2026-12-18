"""A synthetic rolled-sheet phantom with known ground truth.

The audit metrics have to be checked against something whose answer is known,
and no scroll crop offers that. This builds an Archimedean spiral of bright
laminae in a dark matrix, then derives a 'prediction' from the same phase
field with a controlled radial offset and a controlled share of the sheets
dropped. Running the audit on that pair tells us whether the reported offset
and coverage match the ones that were put in.
"""

from __future__ import annotations

import numpy as np


def spiral_phase(shape, pitch: float, centre=None) -> np.ndarray:
    nz, ny, nx = shape
    if centre is None:
        centre = (ny / 2.0, nx / 2.0)
    y, x = np.mgrid[0:ny, 0:nx].astype(np.float32)
    dy, dx = y - centre[0], x - centre[1]
    r = np.sqrt(dy * dy + dx * dx)
    theta = np.arctan2(dy, dx)
    phase = r + pitch * theta / (2.0 * np.pi)
    return np.repeat(phase[None, :, :], nz, axis=0)


def phantom(
    shape=(64, 128, 128),
    pitch: float = 10.0,
    thickness: float = 2.5,
    noise: float = 8.0,
    bright: float = 170.0,
    base: float = 35.0,
    hard: bool = False,
    n_blobs: int = 40,
    seed: int = 0,
):
    """Return (volume uint8, phase field, sheet-centre mask).

    ``hard`` adds the nuisances a real crop has and a clean phantom does not:
    a slow illumination gradient, sheet-to-sheet contrast variation, and
    bright compact inclusions that are not sheets at all. Without them every
    evidence field scores perfectly and the comparison says nothing.
    """
    rng = np.random.default_rng(seed)
    phase = spiral_phase(shape, pitch)
    frac = np.mod(phase, pitch)
    dist = np.minimum(frac, pitch - frac)            # distance to nearest sheet centre
    sheet = np.exp(-0.5 * (dist / (thickness / 2.0)) ** 2)
    amp = np.full(shape, bright, dtype=np.float32)
    if hard:
        turn = np.floor(phase / pitch)
        gain = 0.35 + 0.65 * rng.random(int(turn.max() - turn.min()) + 2)
        amp = bright * gain[(turn - turn.min()).astype(int)]
    vol = base + amp * sheet + rng.normal(0.0, noise, size=shape)
    if hard:
        nz, ny, nx = shape
        z, y, x = np.mgrid[0:nz, 0:ny, 0:nx].astype(np.float32)
        vol *= 0.75 + 0.5 * (x / max(nx - 1, 1))          # illumination gradient
        for _ in range(n_blobs):                          # dense inclusions
            cz, cy, cx = (rng.random(3) * np.array(shape)).astype(np.float32)
            r = 1.5 + 2.0 * rng.random()
            d2 = (z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2
            vol += 190.0 * np.exp(-0.5 * d2 / (r * r))
    centres = dist < 0.5
    return np.clip(vol, 0, 255).astype(np.uint8), phase.astype(np.float32), centres


def prediction_from_phase(
    phase: np.ndarray,
    pitch: float,
    *,
    offset: float = 0.0,
    half_width: float = 1.5,
    drop_fraction: float = 0.0,
    drop_block: int = 32,
    seed: int = 1,
):
    """A binary 'prediction' band on the same spiral, shifted by ``offset``.

    ``offset`` moves the band outward along the sheet normal in voxels;
    ``drop_fraction`` blanks that share of blocks so coverage can be checked.
    """
    frac = np.mod(phase - offset, pitch)
    dist = np.minimum(frac, pitch - frac)
    pred = dist <= half_width
    if drop_fraction > 0:
        rng = np.random.default_rng(seed)
        nb = [int(np.ceil(s / drop_block)) for s in phase.shape]
        keep = rng.random(nb) >= drop_fraction
        keep_full = np.kron(keep, np.ones((drop_block,) * 3, dtype=bool))
        keep_full = keep_full[: phase.shape[0], : phase.shape[1], : phase.shape[2]]
        pred &= keep_full
    return pred
