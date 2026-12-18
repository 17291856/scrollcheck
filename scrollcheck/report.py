"""Figures for an audit run. matplotlib is only needed here."""

from __future__ import annotations

import csv
import os

import numpy as np

from . import audit as A


def _panel(ax, img, title, **kw):
    ax.imshow(img, **kw)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def figures(outdir, name, vol, pred, cache, *, voxel_um, radius, support_threshold):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(outdir, exist_ok=True)
    method = "plate-multi" if "plate-multi" in cache else list(cache)[-1]
    ev, evn, res = cache[method]
    mid = vol.shape[0] // 2

    # --- where prediction and scan disagree, on one slice --------------
    pn = A.prediction_normals(pred)
    idx = A.band_centres(pred, pn)
    idx = A._trim(idx, vol.shape, 8)
    pts = idx.astype(np.float32)
    prof, taps = A.profile_along(ev, pts, pn[tuple(idx.T)], radius)
    _, _, found = A.nearest_peak(prof, taps, support_threshold)
    weak = idx[~found]
    ridges = A.ridge_mask(ev, evn, 0.4)
    ridx = A._trim(np.argwhere(ridges), vol.shape, 8)
    rprof, _ = A.profile_along(pred.astype(np.float32), ridx.astype(np.float32),
                               evn[tuple(ridx.T)], radius)
    missed = ridx[rprof.max(axis=1) < 0.5]

    fig, ax = plt.subplots(1, 4, figsize=(15, 4.2))
    _panel(ax[0], vol[mid], f"volume, slice z={mid}", cmap="gray")
    _panel(ax[1], ev[mid], f"laminar evidence ({method})", cmap="magma", vmin=0, vmax=1)
    _panel(ax[2], pred[mid], "published surface prediction", cmap="gray")
    ax[3].imshow(vol[mid], cmap="gray")
    near = lambda a: a[np.abs(a[:, 0] - mid) <= 1]  # noqa: E731
    w, m = near(weak), near(missed)
    if len(w):
        ax[3].scatter(w[:, 2], w[:, 1], s=2.0, c="red", label="unsupported surface")
    if len(m):
        ax[3].scatter(m[:, 2], m[:, 1], s=1.2, c="deepskyblue", label="missed lamina")
    ax[3].set_title("disagreement", fontsize=9)
    ax[3].set_xticks([]); ax[3].set_yticks([])
    ax[3].legend(fontsize=7, loc="lower right", framealpha=0.8)
    fig.suptitle(f"{name}: audit of a published surface prediction", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "overview.png"), dpi=120)
    plt.close(fig)

    # --- offset distributions, one line per evidence field --------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    for m_name, (e, en, r) in cache.items():
        p, t = A.profile_along(e, pts, pn[tuple(idx.T)], radius)
        o, _, f = A.nearest_peak(p, t, support_threshold)
        off = np.abs(o[f])
        if len(off):
            ax[0].hist(off * voxel_um, bins=np.arange(0, radius + 1) * voxel_um,
                       histtype="step", lw=1.6, label=m_name, density=True)
    ax[0].set_xlabel("distance from predicted sheet to nearest evidence (um)")
    ax[0].set_ylabel("density")
    ax[0].legend(fontsize=8)
    ax[0].set_title("positional error of the prediction", fontsize=10)

    names = list(cache)
    sup = [cache[n][2].support_rate for n in names]
    cov = [cache[n][2].coverage_rate for n in names]
    xs = np.arange(len(names))
    ax[1].bar(xs - 0.18, sup, width=0.34, label="supported share of surface")
    ax[1].bar(xs + 0.18, cov, width=0.34, label="covered share of laminae")
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels(names, fontsize=8, rotation=12)
    ax[1].set_ylim(0, 1.05)
    ax[1].legend(fontsize=8)
    ax[1].set_title("agreement by evidence field", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "offsets.png"), dpi=120)
    plt.close(fig)

    # --- where the disagreement sits -----------------------------------
    block = 48
    nb = [int(np.ceil(s / block)) for s in vol.shape]
    grid = np.full((nb[1], nb[2]), np.nan)
    for b in res.blocks:
        gy, gx = b["block_y"] // block, b["block_x"] // block
        prev = grid[gy, gx]
        grid[gy, gx] = b["disagreement"] if np.isnan(prev) else max(prev, b["disagreement"])
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(grid, cmap="inferno", vmin=0, vmax=max(0.3, np.nanmax(grid)))
    ax.set_title(f"{name}: worst disagreement per {block}-voxel block", fontsize=9)
    ax.set_xlabel("x block"); ax.set_ylabel("y block")
    fig.colorbar(im, ax=ax, shrink=0.85, label="disagreement")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "blocks.png"), dpi=120)
    plt.close(fig)


def validation_figure(csv_path, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(csv_path)))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.0))
    for regime, marker in (("clean", "o"), ("hard", "s")):
        for method in sorted({r["method"] for r in rows}):
            sel = [r for r in rows if r["method"] == method and r["regime"] == regime]
            if not sel:
                continue
            ax[0].scatter([float(r["injected_offset_vox"]) for r in sel],
                          [float(r["measured_abs_offset_vox"]) for r in sel],
                          marker=marker, alpha=0.65, s=26,
                          label=f"{method} ({regime})")
            ax[1].scatter([1.0 - float(r["injected_drop"]) for r in sel],
                          [float(r["measured_coverage"]) for r in sel],
                          marker=marker, alpha=0.65, s=26)
    lim = [-0.3, 3.6]
    ax[0].plot(lim, lim, "k--", lw=0.8)
    ax[0].set_xlim(lim); ax[0].set_ylim(lim)
    ax[0].set_xlabel("injected offset (voxels)")
    ax[0].set_ylabel("measured offset (voxels)")
    ax[0].set_title("offset is recovered", fontsize=10)
    ax[0].legend(fontsize=6, ncol=2)
    ax[1].plot([0.4, 1.05], [0.4, 1.05], "k--", lw=0.8)
    ax[1].set_xlabel("injected coverage")
    ax[1].set_ylabel("measured coverage")
    ax[1].set_title("coverage is recovered", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
