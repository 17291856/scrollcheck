"""Minimal read-only Zarr v2 client for the Vesuvius open-data bucket.

Only what an audit needs: read the array metadata, work out which chunks a
crop touches, fetch just those chunks over HTTPS, cache them on disk and
assemble the crop. No zarr/dask/fsspec, so it runs in a bare container.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request

import numpy as np

DEFAULT_BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com"
TIMEOUT_S = 120


class ZarrError(RuntimeError):
    pass


def _fetch(url: str) -> bytes | None:
    """Return the body, or None when the key is absent (an empty chunk)."""
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 404):
            return None
        raise ZarrError(f"HTTP {exc.code} for {url}") from exc


def _decode(raw: bytes, compressor: dict | None, dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
    if compressor is None:
        buf = raw
    else:
        cid = compressor.get("id")
        if cid == "blosc":
            try:
                from numcodecs import Blosc
            except ImportError as exc:  # pragma: no cover - depends on env
                raise ZarrError("numcodecs is required for blosc-compressed arrays") from exc
            buf = Blosc().decode(raw)
        elif cid == "zstd":
            try:
                from numcodecs import Zstd
            except ImportError as exc:  # pragma: no cover
                raise ZarrError("numcodecs is required for zstd-compressed arrays") from exc
            buf = Zstd().decode(raw)
        else:
            raise ZarrError(f"unsupported compressor {cid!r}")
    out = np.frombuffer(buf, dtype=dtype)
    if out.size != int(np.prod(shape)):
        raise ZarrError(f"chunk has {out.size} elements, expected {int(np.prod(shape))}")
    return out.reshape(shape)


class ZarrArray:
    """A single Zarr v2 array addressed by its prefix inside a bucket."""

    def __init__(self, prefix: str, bucket: str = DEFAULT_BUCKET, cache_dir: str | None = None):
        self.bucket = bucket.rstrip("/")
        self.prefix = prefix.strip("/")
        self.cache_dir = cache_dir
        meta = _fetch(f"{self.bucket}/{self.prefix}/.zarray")
        if meta is None:
            raise ZarrError(f"no .zarray under {self.prefix}")
        self.meta = json.loads(meta)
        self.shape = tuple(int(v) for v in self.meta["shape"])
        self.chunks = tuple(int(v) for v in self.meta["chunks"])
        self.dtype = np.dtype(self.meta["dtype"])
        self.fill_value = self.meta.get("fill_value") or 0
        self.compressor = self.meta.get("compressor")
        self.sep = self.meta.get("dimension_separator", ".")
        if self.meta.get("filters"):
            raise ZarrError("filtered arrays are not supported")
        if len(self.shape) != 3:
            raise ZarrError(f"expected a 3-D array, got shape {self.shape}")

    # -- chunk access -----------------------------------------------------
    def _chunk_key(self, idx: tuple[int, int, int]) -> str:
        return self.sep.join(str(i) for i in idx)

    def _cache_path(self, key: str) -> str | None:
        if not self.cache_dir:
            return None
        digest = hashlib.sha256(f"{self.prefix}/{key}".encode()).hexdigest()[:32]
        return os.path.join(self.cache_dir, f"{digest}.npy")

    def chunk(self, idx: tuple[int, int, int]) -> np.ndarray:
        key = self._chunk_key(idx)
        path = self._cache_path(key)
        if path and os.path.exists(path):
            return np.load(path)
        raw = _fetch(f"{self.bucket}/{self.prefix}/{key}")
        if raw is None:
            block = np.full(self.chunks, self.fill_value, dtype=self.dtype)
        else:
            block = _decode(raw, self.compressor, self.dtype, self.chunks)
        if path:
            os.makedirs(self.cache_dir, exist_ok=True)
            tmp = f"{path}.{os.getpid()}.tmp.npy"
            with open(tmp, "wb") as fh:
                np.save(fh, block)
            os.replace(tmp, path)
        return block

    # -- crop assembly ----------------------------------------------------
    def crop(self, origin: tuple[int, int, int], size: tuple[int, int, int]) -> np.ndarray:
        """Read ``size`` voxels starting at ``origin``; out-of-range is filled."""
        out = np.full(size, self.fill_value, dtype=self.dtype)
        starts = [max(0, o) for o in origin]
        stops = [min(self.shape[d], origin[d] + size[d]) for d in range(3)]
        if any(stops[d] <= starts[d] for d in range(3)):
            return out
        ranges = [
            range(starts[d] // self.chunks[d], (stops[d] - 1) // self.chunks[d] + 1)
            for d in range(3)
        ]
        for cz in ranges[0]:
            for cy in ranges[1]:
                for cx in ranges[2]:
                    block = self.chunk((cz, cy, cx))
                    base = (cz * self.chunks[0], cy * self.chunks[1], cx * self.chunks[2])
                    src = []
                    dst = []
                    for d, c in enumerate((cz, cy, cx)):
                        lo = max(starts[d], base[d])
                        hi = min(stops[d], base[d] + self.chunks[d])
                        src.append(slice(lo - base[d], hi - base[d]))
                        dst.append(slice(lo - origin[d], hi - origin[d]))
                    out[tuple(dst)] = block[tuple(src)]
        return out

    def chunks_touched(self, origin: tuple[int, int, int], size: tuple[int, int, int]) -> int:
        total = 1
        for d in range(3):
            lo = max(0, origin[d])
            hi = min(self.shape[d], origin[d] + size[d])
            if hi <= lo:
                return 0
            total *= (hi - 1) // self.chunks[d] - lo // self.chunks[d] + 1
        return total
