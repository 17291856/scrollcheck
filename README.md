# scrollcheck

Author: CHENG-EN JHENG · Repository: https://github.com/17291856/scrollcheck · Licence: MIT

**In one sentence: published Vesuvius surface predictions sit a median of
2 voxels off the papyrus laminae they follow, and `scrollcheck snap` moves
them onto the laminae — median offset 2 → 1 voxel, share of surface more
than 1 voxel off 0.600 → 0.345, on all thirty-two real crops tested across
PHerc0332, PHerc0500P2, PHerc1545 and PHerc0175A, scored against evidence
the correction did not use.**

![Before/after: share of predicted surface more than 1 voxel from the nearest lamina, one point per crop, 32 crops on PHerc0332, PHerc0500P2, PHerc1545 and PHerc0175A](results/figs/fig-before-after.png)

*Every crop improves. Left: one point per 192-voxel crop (32 crops, eight
per scroll) on PHerc0332, PHerc0500P2, PHerc1545 and PHerc0175A, before (x)
vs after (y) snapping; the dashed line is no change. Right: median per
scroll (eight crops each).
Snap-only mode, scored against the smoothed-intensity field, which the snap
does not use. Data: `results/refine_real.csv`.*

A CPU-only post-processing step for Vesuvius Challenge surface predictions, the
measurement that shows what it changed, and a check on how much of a published
prediction the released scan can say anything about at all.

Published surface predictions follow the laminae closely but do not sit on them.
Across thirty-two 192-voxel crops on four scrolls (eight per scroll), measured against the scan
itself, the predicted sheet sits a median of 2 voxels from the nearest lamina
and 0.60 of it is more than one voxel off. `scrollcheck snap` moves each
predicted sheet along its normal onto the nearest laminar peak. Checked against
an evidence field the snap did not use, the median error halves to 1 voxel, the
share more than one voxel off falls to 0.345 — on every one of the
thirty-two crops — and the normal disagreement falls from 14.540 to
12.115 degrees.

Separately, `coverage_gap.py` reports that between 51 and 85 per cent of each
published prediction lies where the masked volume holds no data at all.

Nothing is retrained. There is no GPU, no model download and no login: the tool
reads the crop it needs out of the public open-data bucket over HTTPS. numpy is
the only hard dependency.

## Scrolls and crops tested

Thirty-two 192-voxel crops, eight per scroll (c0–c7, chosen by rule with
`find_crops.py`, origins in `results/crops.json`), on four scrolls:

| scroll | scan | prediction run on | voxel on matched grid | crops | median share > 1 vox off, before → after | prediction outside masked scan |
| --- | --- | --- | --- | --- | --- | --- |
| PHerc0332 | 2.399 um, 78 keV | level 2 | 9.596 um | c0–c7 | 0.599 → 0.343 | 69.8% |
| PHerc0500P2 | 2.215 um, 111 keV | level 2 | 8.860 um | c0–c7 | 0.588 → 0.323 | 85.1% |
| PHerc1545 | 9.362 um, 113 keV | level 0 | 9.362 um | c0–c7 | 0.615 → 0.487 | 51.3% |
| PHerc0175A | 8.640 um, 116 keV | level 0 | 8.640 um | c0–c7 | 0.591 → 0.359 | 50.7% |

Per-scroll medians are over that scroll's eight crops (snap-only, intensity
check field); the last column is the separate coverage-gap measurement
below. PHerc1545 improves least and keeps the largest normal disagreement
(median 36.715 → 34.955 degrees, against medians of 12.800–14.735 degrees
before correction on the other three) — it is in the table, not hidden,
because the correction is meant to be judged on the hard scroll too.

![Published prediction, snapped prediction, and what moved, for one crop on each of the four scrolls](results/figs/snap.png)

*Side by side on real data, one c0 crop per scroll (PHerc0332,
PHerc0500P2, PHerc1545 and PHerc0175A): published prediction
(red), after snapping to the scan (blue), and what moved (red out, blue in).
The snapped sheet is thinner and sits on the bright laminae; the published
sheet is offset from them. All four scrolls, not a single chosen region.*

## Why this is released the way it is

- **Early, open release.** The code, results tables and figures are public
  under the MIT licence, so anyone can run, check or build on this now
  rather than after a prize decision. Nothing needs a login, a GPU or a
  model download: crops are read from the public open-data bucket over
  HTTPS, and numpy is the only hard dependency.
- **Built for community use.** `snap` returns a corrected binary volume on
  exactly the same grid as the input prediction, so it drops into any
  pipeline that already consumes the published prediction — no format
  conversion, no retraining. It is usable as a library
  (`scrollcheck.fields`, `scrollcheck.refine`) or from the command line,
  and every number in this README regenerates from the scripts and CSVs in
  `results/`. If you run it on a scroll or crop not covered here, opening
  an issue with the scroll ID and crop origin is the most useful feedback
  there is.
- **Quantified on real data, not only on a phantom.** The headline numbers
  are measured on thirty-two real crops across four scrolls against an
  evidence field the correction did not use, with a synthetic-phantom
  ground-truth check behind the measurement itself (Validation, below).
  The known costs are reported with the gains: lamina coverage slips from
  0.892 to 0.841 while predicted volume falls 29 per cent, and no
  ink-detection improvement is claimed — a sheet sitting on the lamina is
  the input downstream unwrapping and ink sampling assume, but that
  downstream gain is motivation, not a measured result here.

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

## Technical integration

- **Input format.** The published volumes and surface predictions are Zarr
  v2 arrays (levels of an OME-Zarr-style pyramid) in the public
  `s3://vesuvius-challenge-open-data` bucket. `scrollcheck.zarrio` reads
  them directly over HTTPS, crop by crop, with no login and no
  zarr/dask/fsspec dependency: it fetches the array metadata and only the
  chunks a crop touches. Volume and prediction are read on the grid where
  they already match (see the table above), so nothing is resampled.
  At library level the input is plain numpy: a volume crop and a boolean
  prediction crop on the same grid, from whatever source.
- **Output format and grid.** `refine.snap` returns a tuple of a corrected
  binary numpy volume, a per-sheet shift map and a statistics dict. The
  corrected volume has exactly the same shape, grid and origin as the
  input prediction crop — sheets move within the grid, the grid itself
  does not change — so downstream unwrapping and ink-sampling steps that
  consume the published prediction need no coordinate change to consume
  the corrected one instead. Serialisation is left to the caller:
  scrollcheck returns the array, and writing it back as a Zarr/OME-Zarr
  level (or any other format a pipeline expects) is a plain array write
  at the same origin, with no geometry conversion.
- **Modular structure.** The pieces are separate modules that can be used
  independently: `scrollcheck.datasets` (the scroll/prediction registry),
  `scrollcheck.zarrio` (bucket IO), `scrollcheck.fields` (laminar
  evidence fields), `scrollcheck.refine` (the snap correction) and
  `scrollcheck.audit` (the measurement). The command-line scripts
  (`find_crops.py`, `refine_real.py`, `run_audit.py`, `coverage_gap.py`,
  `validate.py`, `validate_snap.py`) are thin wrappers over that library,
  and numpy is the only hard dependency (`numcodecs` only for
  blosc-compressed chunks, `matplotlib` only for figures). Adding a scroll
  is one entry in `scrollcheck/datasets.py` naming its volume and
  prediction arrays.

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
| offset | how far the predicted sheet is from the lamina | stable: 2 voxels on all thirty-two crops, and across every knob setting tried |
| normal angle | how far the predicted orientation is from the lamina's | varies by scroll: median 12.800–14.735 degrees on three of them, 36.715 on PHerc1545 (before correction) |
| support, coverage | share of surface backed by a lamina, share of laminae reached | moves with the search radius and threshold, so use for ranking, not as an absolute |

`results/sensitivity.csv` is the knob sweep those claims rest on.

![Audit overview: volume slice, laminar evidence, published prediction, disagreement](results/figs/overview.png)

*What the audit sees on one slice (PHerc0332 c0, z=96): the scan, the
laminar evidence field, the published prediction, and where they disagree
(red: predicted surface with no lamina under it; blue: lamina the prediction
misses).*

![Positional error distribution and agreement by evidence field](results/figs/offsets.png)

*The offset measurement under four evidence fields. The fields disagree
about support and coverage but agree the sheet sits about 2 voxels off —
which is why offset is the headline number and support/coverage are
ranking signals, not absolutes.*

## What the correction does, on real data

Thirty-two crops (eight per scroll), four scrolls, `snap-only` mode, scored
against the smoothed intensity field, which the snap does not use. Medians
over the crops:

| quantity | before | after |
| --- | --- | --- |
| median offset to nearest lamina | 2.000 vox | 1.000 vox |
| share of surface more than 1 vox off | 0.600 | 0.345 |
| median normal disagreement | 14.540 deg | 12.115 deg |
| share of laminae covered | 0.892 | 0.841 |
| predicted volume fraction | 0.279 | 0.198 |

The offset improves on 30 of the 32 crops (unchanged on 2), the share more
than one voxel off improves on all 32, and the normal disagreement improves
on 29 of 32. Coverage slips by about 0.05 while the
predicted volume falls by 29 per cent, so most of what the correction removes
was surface with no lamina under it, but not all of it: a little real coverage
goes too, which is why the stricter dropping mode is not the default.

For comparison, the first-submission measurement on sixteen crops (four per
scroll) gave the same headline values — median offset 2.000 → 1.000 vox,
share more than 1 vox off 0.600 → 0.345, median normal disagreement
14.550 → 12.115 degrees, coverage 0.888 → 0.842 — which is the point of
expanding to thirty-two: the result is not an artefact of the first sixteen
regions. All other numbers in this README are the thirty-two-crop
measurement unless marked first-submission.

The second scored field, a structure tensor, reports the offset as unchanged.
That is expected: it responds at a lamina's two faces rather than at its centre,
so a sheet snapped to the centre still reads about a voxel off either face. Its
useful signal here is the normal agreement, 9.700 to 7.360 degrees.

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

![Phantom validation: injected vs measured offset and coverage](results/figs/validation.png)

*Ground-truth check on the synthetic phantom: injected offset and coverage
against what the measurement reads back, clean and hard regimes. The one
large miss (structure field, clean, 3 voxels injected) is left in the plot:
that field responds at a lamina's faces, not its centre.*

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

![Prediction inside vs outside the masked scan, four scrolls](results/figs/coverage_gap.png)

*One slice per scroll: predicted surface inside the masked scan (green)
against predicted surface where the released volume holds no data (cyan).
The cyan band is prediction no released scan can confirm or refute — the
reason test crops are chosen only where the scan is present. Panels left
to right: PHerc0175A (50.7% outside), PHerc0332 (69.8%), PHerc0500P2
(85.1%), PHerc1545 (51.3%).*

## Data

The four scroll/prediction pairs are the ones in the table at the top.

Read directly from `s3://vesuvius-challenge-open-data`, no credentials. Four
scroll and prediction pairs, listed in `scrollcheck/datasets.py`:

| scroll | scan | prediction run on | voxel on the matched grid |
| --- | --- | --- | --- |
| PHerc0332 | 2.399 um, 78 keV | level 2 | 9.596 um |
| PHerc0500P2 | 2.215 um, 111 keV | level 2 | 8.860 um |
| PHerc1545 | 9.362 um, 113 keV | level 0 | 9.362 um |
| PHerc0175A | 8.640 um, 116 keV | level 0 | 8.640 um |

Scan data is CC BY-NC 4.0 and is not redistributed. Fetched chunks are cached
under `cache/`; the thirty-two crops need a few GB, and the coverage-gap walk reads
coarse scales only.

## Feedback and issues

Bug reports, feature requests and results on other scrolls or crops are
welcome at <https://github.com/17291856/scrollcheck/issues>. The most
useful report names the scroll ID (for example PHerc0332, PHerc0500P2,
PHerc1545 or PHerc0175A, or another scroll entirely), the crop origin and
size, the prediction array and level used, the command or library call
that was run, and — if you measured it — the before/after numbers or a
figure of the region. A report that a crop got worse is as useful as one
that it improved; PHerc1545 above is the standing example of a scroll
where the correction helps least, and knowing where else it struggles is
what would most improve the method.

## Licence

MIT, see `LICENSE`.
