# scrollcheck

Author: CHENG-EN JHENG

A CPU-only post-processing step for Vesuvius Challenge surface predictions, the
measurement that shows what it changed, and a check on how much of a published
prediction the released scan can say anything about at all.

Published surface predictions follow the laminae closely but do not sit on them.
Across sixteen 192-voxel crops on four scrolls, measured against the scan
itself, the predicted sheet sits a median of 2 voxels from the nearest lamina
and 0.60 of it is more than one voxel off. `scrollcheck snap` moves each
predicted sheet along its normal onto the nearest laminar peak. Checked against
an evidence field the snap did not use, the median error halves to 1 voxel, the
share more than one voxel off falls to 0.345 — on every one of the sixteen
crops — and the normal disagreement falls from 14.6 to 12.1 degrees.

Separately, `coverage_gap.py` reports that between 51 and 85 per cent of each
published prediction lies where the masked volume holds no data at all.

Nothing is retrained. There is no GPU, no model download and no login: the tool
reads the crop it needs out of the public open-data bucket over HTTPS. numpy is
the only hard dependency.

## Install

```
pip install numpy numcodecs matplotlib
```

`numcodecs` is needed only for blosc-compressed arrays, which includes the
published surface predictions. `matplotlib` is needed only for the figures.

## Use

Pick test crops by rule rather than by hand, for every scroll in the table:

```
python3 find_crops.py --confirm
```

Snap the predictions onto the scans and score before against after:

```
python3 refine_real.py --figures
python3 summarise.py --mode snap-only
```

Measure a single prediction without correcting it:

```
python3 run_audit.py --scroll PHerc0332 --size 192 --radius 6 --figures
```

Report how much of each prediction sits outside the masked scan:

```
python3 coverage_gap.py --level 3 --figure
```

Reproduce the ground-truth work on the synthetic phantom:

```
python3 validate.py                                   # the measurements
python3 validate_snap.py                              # the correction
python3 validate_snap.py --quantiles 0.05 0.1 0.15 0.2 0.3 0.4 0.55
```

Run the unit tests (no network):

```
python3 -I -m unittest discover -s tests
```

As a library:

```python
from scrollcheck import fields, refine
from scrollcheck.datasets import SCROLLS
from scrollcheck.zarrio import ZarrArray

ds = SCROLLS["PHerc0332"]
origin, size = (4776, 1968, 1008), (192,) * 3
vol  = ZarrArray(ds.volume,     cache_dir="cache").crop(origin, size)
pred = ZarrArray(ds.prediction, cache_dir="cache").crop(origin, size) > 0

evidence, normals = fields.evidence_field(vol, "plate-multi")
fixed, shift, stats = refine.snap(pred, evidence, normals, radius=6)
```

`snap` returns a corrected binary volume on the same grid as the input, so it
drops straight back into any pipeline that already consumes the prediction.

## How it works

A papyrus lamina is a bright sheet in a dark matrix, which in 3-D is a ridge:
the Hessian of the smoothed volume has one strongly negative eigenvalue along
the sheet normal and two near zero in the sheet plane. Taking the eigenvalues in
order of magnitude rather than sign matters here, because ordering by sign lets
the dark gap between two sheets score as a sheet. The response is taken over
scales 1.5, 2 and 3 voxels and the winning scale keeps its normal.

For each predicted sheet, `scrollcheck` finds the sheet's own mid-surface, walks
along its normal and takes the *nearest* evidence peak above threshold rather
than the strongest one in the window. The strongest peak in a window wide enough
to be useful is often the neighbouring lamina, which would make a sheet sitting
correctly on its own lamina score the same as one sitting between two.

Nothing in the correction is set per scroll. Two settings that were hand-chosen
in the first version are now read off the data:

- **How strong a peak has to be.** A fixed 0.4 accepted 55 per cent of the
  surface on PHerc0332 and only 16 per cent on PHerc1545, because the evidence
  field's range depends on the beam energy and the state of the papyrus. The
  threshold is now a quantile of the strongest evidence along each sheet's own
  normal, so the accepted share is the same on any scan. The quantile itself
  was chosen once against phantom ground truth, in `results/quantile_sweep.csv`.
- **How thick the rewritten band is.** Taken from the prediction being
  corrected, so a scroll whose predicted sheets are thicker gets a thicker
  band back.

Three numbers come out, and the code reports them separately because they do not
behave alike:

| quantity | what it says | how stable |
| --- | --- | --- |
| offset | how far the predicted sheet is from the lamina | stable: 2 voxels on all sixteen crops, and across every knob setting tried |
| normal angle | how far the predicted orientation is from the lamina's | varies by scroll: 12 to 15 degrees on three of them, 35 to 40 on PHerc1545 |
| support, coverage | share of surface backed by a lamina, share of laminae reached | moves with the search radius and threshold, so use for ranking, not as an absolute |

`results/sensitivity.csv` is the knob sweep those claims rest on.

## What the correction does, on real data

Sixteen crops, four scrolls, `snap-only` mode, scored against the smoothed
intensity field, which the snap does not use. Medians over the crops:

| quantity | before | after |
| --- | --- | --- |
| median offset to nearest lamina | 2.000 vox | 1.000 vox |
| share of surface more than 1 vox off | 0.600 | 0.345 |
| median normal disagreement | 14.55 deg | 12.12 deg |
| share of laminae covered | 0.888 | 0.842 |
| predicted volume fraction | 0.283 | 0.200 |

The offset improves on fifteen of the sixteen crops and the share more than one
voxel off improves on all sixteen. Coverage slips by about 0.05 while the
predicted volume falls by 29 per cent, so most of what the correction removes
was surface with no lamina under it, but not all of it: a little real coverage
goes too, which is why the stricter dropping mode is not the default.

The second scored field, a structure tensor, reports the offset as unchanged.
That is expected: it responds at a lamina's two faces rather than at its centre,
so a sheet snapped to the centre still reads about a voxel off either face. Its
useful signal here is the normal agreement, 9.88 to 7.07 degrees.

`results/refine_real.csv` has every row, including the threshold and band
thickness each crop chose for itself.

## Validation

The metrics are checked on a synthetic rolled-sheet phantom whose sheet
positions are known, in a clean regime and a hard one that adds an illumination
gradient, sheet-to-sheet contrast variation and bright non-sheet inclusions.
Offsets of 0 to 3 voxels and coverage of 100, 75 and 50 per cent are injected
and read back; `results/validation.csv` has all 84 runs.

The correction has its own ground-truth table, `results/validate_snap.csv`. On
the hard phantom an injected error of 1, 2 or 3 voxels comes back as 0.39, 0.40
and 0.42 voxels, and a prediction that was already right is left alone: its
error stays at 0.30 voxels, unchanged.

Scoring the corrected surface with the field used to correct it would only prove
the snap ran, so `refine_real.py` scores it against two other evidence fields.

## How much of a prediction the scan can speak to

`coverage_gap.py` walks the coarsest scale where a prediction and its masked
volume share a grid and counts predicted voxels where the volume holds nothing.
The volume's missing chunks are absent from the bucket at every scale, so this
is not a downsampling artefact; measuring PHerc0332 one scale finer gives 69.79
per cent against 69.80.

| scroll | predicted surface outside the masked scan | blocks with any prediction | blocks entirely outside |
| --- | --- | --- | --- |
| PHerc0175A | 50.7% | 247 | 39 |
| PHerc0332 | 69.8% | 50 | 8 |
| PHerc0500P2 | 85.1% | 22 | 4 |
| PHerc1545 | 51.3% | 201 | 40 |

Two things follow. Anything that scores a prediction against the released volume
has to exclude those voxels or it will read them as the prediction's failure, or
the scan's, when neither array has anything to say there. And the test crops in
this repository are chosen only where the scan is present, which is what
`find_crops.py --min-scanned` enforces; without it, three of the first four
crops it picked on PHerc0500P2 were in unscanned space.

`results/coverage_gap_blocks.csv` lists the worst blocks with their
full-resolution coordinates.

## Data

Read directly from `s3://vesuvius-challenge-open-data`, no credentials. Four
scroll and prediction pairs, listed in `scrollcheck/datasets.py`:

| scroll | scan | prediction run on | voxel on the matched grid |
| --- | --- | --- | --- |
| PHerc0332 | 2.399 um, 78 keV | level 2 | 9.596 um |
| PHerc0500P2 | 2.215 um, 111 keV | level 2 | 8.860 um |
| PHerc1545 | 9.362 um, 113 keV | level 0 | 9.362 um |
| PHerc0175A | 8.640 um, 116 keV | level 0 | 8.640 um |

Scan data is CC BY-NC 4.0 and is not redistributed. Fetched chunks are cached
under `cache/`; the sixteen crops need a few GB, and the coverage-gap walk reads
coarse scales only.

## Licence

MIT, see `LICENSE`.
