"""The scroll / prediction pairs this package is tested on.

Each entry names a raw volume array and a published surface prediction that
covers exactly the same voxel grid, so a crop read at the same origin from
both lines up without resampling. ``level`` in a prediction's name says which
level of the scan it was run on: an ``L2`` prediction's scale 0 matches level
2 of the volume, an ``L0`` prediction's scale 0 matches level 0. The voxel
size below is the size on that matched grid, which is what the measurements
are reported in.

Nothing here is downloaded at import time.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Dataset:
    name: str
    volume: str
    prediction: str
    voxel_um: float
    note: str = ""
    crops: tuple[tuple[str, tuple[int, int, int]], ...] = field(default=())

    def prediction_level(self, level: int) -> str:
        """Prefix of a coarser scale of the same prediction pyramid."""
        base = self.prediction.rsplit("/", 1)[0]
        return f"{base}/{level}"


_P0332 = (
    "PHerc0332/representations/predictions/surfaces/"
    "20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr/0"
)
_P0500 = (
    "PHerc0500P2/representations/predictions/surfaces/"
    "20250526151718-surface-20260413222639-surface-m7-L2-th0.2.zarr/0"
)
_P1545 = (
    "PHerc1545/representations/predictions/surfaces/"
    "20250821151648-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
)
_P0175 = (
    "PHerc0175A/representations/predictions/surfaces/"
    "20250521115057-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
)

SCROLLS: dict[str, Dataset] = {
    "PHerc0332": Dataset(
        name="PHerc0332",
        volume="PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2",
        prediction=_P0332,
        voxel_um=2.399 * 4.0,
        note="2.399 um scan, prediction run on level 2",
        crops=(
            ("core-a", (4000, 1800, 1800)),
            ("core-b", (4000, 2100, 1900)),
            ("outer-a", (3400, 1500, 2100)),
            ("outer-b", (4600, 2200, 1600)),
        ),
    ),
    "PHerc0500P2": Dataset(
        name="PHerc0500P2",
        volume="PHerc0500P2/volumes/20250526151718-2.215um-0.4m-111keV-masked.zarr/2",
        prediction=_P0500,
        voxel_um=2.215 * 4.0,
        note="2.215 um scan at 111 keV, prediction run on level 2",
    ),
    "PHerc1545": Dataset(
        name="PHerc1545",
        volume="PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/0",
        prediction=_P1545,
        voxel_um=9.362,
        note="9.362 um scan, prediction run on level 0 (native grid)",
    ),
    "PHerc0175A": Dataset(
        name="PHerc0175A",
        volume="PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr/0",
        prediction=_P0175,
        voxel_um=8.640,
        note="8.640 um scan at 116 keV, prediction run on level 0 (native grid)",
    ),
}

DEFAULT_SCROLL = "PHerc0332"


def volume_level_prefix(ds: Dataset, level: int) -> str:
    """Prefix of a scale of the volume pyramid."""
    base = ds.volume.rsplit("/", 1)[0]
    return f"{base}/{level}"


def matched_volume_level(ds: Dataset, pred_level: int, *, cache_dir: str | None = None,
                         search: int = 8) -> str:
    """The volume scale that sits on the same grid as ``pred_level``.

    The two pyramids do not start at the same scale: a prediction run on level
    2 of the scan has its own scale 0 on the scan's level 2, so its scale k is
    the scan's level k+2. Rather than hard-code the offset, this matches on
    array shape, which is unambiguous.
    """
    from .zarrio import ZarrArray, ZarrError

    want = ZarrArray(ds.prediction_level(pred_level), cache_dir=cache_dir).shape
    for level in range(search):
        try:
            arr = ZarrArray(volume_level_prefix(ds, level), cache_dir=cache_dir)
        except ZarrError:
            continue
        if arr.shape == want:
            return volume_level_prefix(ds, level)
    raise ZarrError(f"{ds.name}: no volume level matches prediction level {pred_level}")
