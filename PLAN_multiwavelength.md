# Plan proposal: detection across datasets (multi-wavelength), 0.2.1

Status: proposal, 3 December 2026, with the first decisions recorded
in §9. Nothing here is implemented. It is an add-on of the 0.2 line,
released as 0.2.1 on the way to 1.0.0: everything is new code, and
the current g + r path keeps its behaviour. The statements about the
current code were checked in the source of `dev-0.2` on that day,
with file and line references.

## 1. Goal

Compare and combine images taken with different cameras: the VST
optical mosaic (g, r) and the near-infrared (NIR) VIRCAM images of
the same field (§2b). Four ways of doing it are wanted:

| Mode | What is done |
| --- | --- |
| A | Detect in the optical, project the segments onto the NIR, compare. |
| B | The inverse: detect in the NIR, project onto the optical. |
| C | Detect in both, project the segments to a common grid, intersect. |
| D | Stack all the bands into one detection image and detect once. |

Today ATTILA stacks bands that are close in wavelength and share the
pixel grid (g + r), to raise the S/N and wash out the artefacts of a
single band. Across cameras this is not possible: the pixel scale,
the PSF, the distortion, the units and the noise are different.

Principle (the user's idea, kept as the design rule):

1. **Image-level work per consistent dataset.** Detection,
   deblending and the measurements run on each dataset on its own
   pixels, as they do now.
2. **Cross-dataset work on sources and segments.** The segments are
   small binary arrays, so moving them between grids, pairing them
   and intersecting them is cheap.
3. **Pixels are resampled only in mode D**, and only to build the
   detection image. The measurements stay on native pixels.

## 2. Terms

| Term | Meaning |
| --- | --- |
| Dataset | Images that share one pixel grid, camera and units, for example VST g and r, or NIR J and Ks. |
| Grid | The pixel grid of a dataset: its WCS and shape. |
| Segment | The boolean footprint of a source inside its bounding box, on the grid of its dataset (`Source.segment`, `Source.bbox`). |
| Projection | Expressing a segment on another grid, without touching any image. |
| Coverage | For a pixel of the target grid, the fraction of its area that lies inside the projected segment, between 0 and 1. |
| Reference grid | The grid on which modes C and D work. |

## 2b. The NIR data: VIRCAM

The data are VIRCAM images (the NIR camera of VISTA). What is known
of the instrument, to be checked on the files at M0:

| Item | VST (Hydra mosaic) | VIRCAM |
| --- | --- | --- |
| Pixel scale | 0.20" (resampled mosaic, from its WCS) | 0.339" native |
| Bands | g, r | Z, Y, J, H, Ks (which ones: to check) |
| Noise | RMS maps (`_noise`) | Usually confidence or weight maps; `Field(noise_type='weights')` reads them but does not convert them to an RMS |
| Calibration | Gaia-tied astrometry (to check) | Archive products are commonly calibrated on 2MASS (to check) |

Consequences for the design:

- The pixel-scale ratio is about 1.7. Projecting a VST segment onto
  VIRCAM uses `s = ceil(2 * 0.339 / 0.20) = 4` samples per side; the
  other way 2. Small enough that binary footprints stay meaningful.
- Every dataset is tied to Gaia. The VIRCAM solution (2MASS) is good
  over its large field, so it is not solved again: a small correction
  of its pixel coordinates, fitted on Gaia stars, is applied on top
  of it (`AstrometricPatch`, §4.2). The model of the correction is a
  parameter: `'shift'` (default) or `'affine'`.
- The weight maps must be turned into RMS maps (`1 / sqrt(w)`, up to
  a scale to calibrate on empty sky) before the S/N of the detection
  array has a meaning.
- The filter curves (SVO identifiers `Paranal/VISTA.J` and so on) go
  into `synphot_filters/` for the extinction.

What arrived (first part of M0): one band, H. The inventory of the
files and the first checks are kept with the data, not in this
repository.

## 3. What the HEALPix tiling already does

### 3.1 Already in place

| Capability | Where | Use across datasets |
| --- | --- | --- |
| Cells defined on the sky (nested, ICRS); a cell identifier is the same region for every band and survey | `attila/tiling/healpix.py:1-25` | The join key between datasets, as foreseen in `NOTES_future_features.md` §1 |
| One WCS and one pixel box per band (`header_dict`, `_boxes[band]`, `cell_box(index, band)`) | `healpix.py:163`, `298-331`, `441-477` | Every dataset is cut on its own grid around the same cell. Nothing is resampled. Works today. |
| Cells kept only where every band has data, with optional coverage masks per band | `make_tiles`, `healpix.py:333-401` | The overlap of the optical and the NIR is the region where they can be compared. A NIR weight map gives the mask. |
| Registering an extra "band" with its own header (`add_band`) | `healpix.py:403-439` | One detection band per dataset, as `'gr'` is today. |
| Detection by cell ownership on the grid of one band (`detect_in_cells(det_arr, tiling, band, ...)`); the cell of a peak is found with the WCS of that band (`cells_of_pixels`) | `healpix.py:1192-1436`, `234-254` | Each dataset is detected on its own grid with the same tiling. The `cell_id` of the two catalogues refers to the same sky cells. The result does not depend on the tiling, so the two runs are independent and comparable. |
| A detection array computed piece by piece (`LazyDetectionArray`) | `healpix.py:763-854` | The hook for mode D: the function that computes a piece can resample the other dataset on that piece only. |
| Catalogue written per cell, with the HEALPix order | `pipelines.py:322-515` | One catalogue folder per dataset. |
| Neighbouring cells (`HEALPix.neighbours`) | `astropy_healpix` 1.1.3 | Pairs across a cell border are found by looking at the 8 neighbours. |

In short, HEALPix already answers **where** each dataset is: a common
index, cutouts on native grids, ownership of every source, and pieces
computed on request.

### 3.2 Missing

| Gap | Where it shows |
| --- | --- |
| No notion of a dataset. The detection array is the S/N of g + r, hardwired, and the `'gr'` band takes the header of g. | `pipelines.py:139-163`, `241-319` |
| A source lives on one grid: `bbox` is in mosaic pixels and `Sources.header` gives the WCS. A segment cannot be expressed on another grid. | `sources.py:546-620`, `807-844` |
| Measuring a source on an image with another grid is wrong. `Source.get_data` cuts the image around the sky position of the box (`Cutout2D`), but the segment stays on the original grid, so pixel masks do not line up. It is correct only when the grids are identical (`_same_grid`). | `sources.py:447-519`, `630-672` |
| No pairing of two catalogues (matches, splits, merges). | none |
| No resampling of images (deliberate, `NOTES_future_features.md` §1). | none |
| The extinction is computed for `SLOAN_SDSS.g` and `.r` only. NIR filter curves are not in `synphot_filters/`. | `pipelines.py:108`, `422` |
| The smoothing kernel of the detection array is given in pixels (2 px), which means a different angle on each camera. | `pipelines.py:241` |

What is missing is **how to move a footprint between grids** and
**how to pair sources**. Sections 4.2 and 4.3 add them; the rest is
plumbing.

## 4. Design

### 4.1 Datasets

A `Dataset` groups the images of one camera on one grid:

| Field | Content |
| --- | --- |
| `name` | For example `'vst'`, `'nir'`. |
| `images` | A `MultibandImage` whose bands share the grid (checked at construction). |
| `header`, `wcs`, `pixel_scale` | Those of the grid. |
| `psf_fwhm` | Per band, in arcsec. |
| `zero_points`, `units` | Per band. |
| `detection` | The recipe of the detection array: the bands used, their weights, the smoothing scale **in arcsec**. |

`Field` gains a mapping of datasets. The current constructor stays
and builds one dataset, so existing scripts run unchanged.

As implemented (8 December 2026): the dataset built by the
constructor is named `'main'` and keeps the detection band `'gr'`;
`Field.select(name)` returns the field of a dataset, which the
stages, `Extinction` and `Properties` take as any field; the dataset
also names its filter curves (`filters`), needed by the extinction.

The detection array of a dataset generalises `_snr_smoothed`: the
S/N of the sum of its bands, `sum(d_i) / sqrt(sum(n_i^2))`, smoothed
with a kernel whose width is given in arcsec. Inside one dataset the
bands share units and grid, so this is the same operation as today.

Each dataset registers its detection band in the tiling, as `'gr'` is
registered now, for example `'vst:gr'` and `'nir:JK'`. The cells are
those covered by every dataset.

### 4.2 Projection of a segment (the core of the add-on)

Input: a segment `S` with its box on grid A. Output: the coverage map
`C` on grid B, the fraction of every B pixel that lies inside `S`,
and from it a binary footprint.

1. **Local affine map.** Over the box of a source the mapping
   between two grids is, to high accuracy, affine. It is fitted from
   the full WCS transformation of a few points of the box (the
   corners and the centre). The residual is checked; above a
   tolerance (for example 0.02 pixel) the box is split or the full
   WCS is used. All the other points are then mapped with one matrix
   product, with no WCS call.
2. **Target box.** The corners of the A box, mapped to B, enlarged
   by one pixel.
3. **Supersampling.** Every B pixel is sampled with `s x s` points,
   `s = ceil(k * p_B / p_A)`, where `p` is the pixel scale and `k` is
   2 by default, so that a sample is at most half an A pixel.
4. **Lookup.** Every sample is mapped to A and reads the A pixel it
   falls in (0 outside the box). `C` is the mean over the samples of
   a B pixel.
5. **Binary footprint.** `C >= f`, with `f = 0.5` by default (most
   of the pixel area). `C` itself is kept for weighted sums.

The peak, the centroid and the cell are carried along.

Cost. The work that depends only on the source is done once and
kept in the source, so repeated projections (onto VIRCAM, back, onto
a stack grid, in tests) reuse it:

- the **sky frame** (`compute_sky_frames`): the affine map from the
  pixels of the source to the tangent plane at the centre of its
  box, 8 numbers, computed for all the sources with one WCS call;
- the **map of distances to the edge** of the footprint
  (`compute_edge_distances`), one byte per pixel of the box padded
  by 8 pixels, as much as the footprint itself.

A projection then fits the map from the tangent plane to the target
grid for all the sources with one WCS call, maps the centre of every
target pixel, and samples `s x s` points only in the pixels near the
edge of the footprint; the pixels wholly inside or outside are set
from their centre. The result is identical to sampling every pixel
(tested). Sources whose map is not affine within the tolerance fall
back on the block-by-block path with the full WCS.

Measured on 3 December 2026 (VST 0.20" to VIRCAM 0.339", one CPU
thread, `s = 4`), against the first version of M2:

| Footprints (VST pixels) | First version, per projection | Preparation, once | Per projection |
| --- | --- | --- | --- |
| 100-300 | 0.31 ms | 0.10 ms | 0.14 ms |
| 100-20 000 (median 1500) | 1.37 ms | 0.58 ms | 0.25 ms |
| 5000-50 000 | 5.7 ms | 2.5 ms | 0.71 ms |
| 10^5-10^6 | 147 ms | 82 ms | 16 ms |

Even the first projection, preparation included, is faster than the
first version. A catalogue like the Hydra mosaic (about 8 x 10^5
sources, mostly small) takes a few minutes per projection on one
thread, and runs in parallel per cell.

Checks that must hold (unit tests):

| Case | Expected |
| --- | --- |
| Identical grids | `C` equals `S` exactly. |
| Grid shifted by whole pixels | `S`, shifted. |
| Rotated or rescaled grid | `C` agrees with `reproject_exact` applied to `S` as a float image, within the sampling error. |
| A to B and back, with B coarser | Area conserved; detail lost, as expected. |

`project_sources(sources, target)`, or `sources.project_to(header)`,
returns a new `Sources` on the
target grid: the same labels and `cell_id`, an attribute giving the
origin, the binary footprint as `segment`, the coverage kept as an
extra array. Everything downstream (`get_data` with `same_grid=True`,
`Properties`, packing, plots) then works on the target grid without
change.

Two effects are not errors of the projection and must be kept apart
in the comparison:

- **Relative astrometry.** A systematic offset between the cameras
  (a few tenths of an arcsec is common) shifts every projected
  footprint. Each grid can carry an `AstrometricPatch`, an affine
  correction of its pixel coordinates, `(x', y') = M (x, y) + t`,
  applied before its WCS. It is fitted on Gaia stars
  (`AstrometricPatch.fit`, with sigma clipping) as a shift
  (`'shift'`, default) or a full affine map (`'affine'`), and the map
  between the grids includes it.
- **PSF and depth.** The same galaxy has a larger or smaller
  footprint in each dataset. Modes A to C measure exactly this.

### 4.3 Pairing two catalogues

1. Project the sources of B onto the grid of A, or both onto the
   reference grid.
2. Candidate pairs: sources of the same cell or of its 8 neighbours
   whose boxes overlap on the common grid.
3. For every pair, the pixels in common `n_AB`, the fractions
   `n_AB / n_A` and `n_AB / n_B`, and the intersection over union.
4. The pairs form a graph; its connected parts give the classes: 1 to
   1, 1 to n (A split in B), n to 1 (merged in B), n to m, A only,
   B only.
5. Output: a table of pairs and a table of groups, each group owned
   by one cell (the cell of its largest member on the reference
   grid), so the work runs per cell in parallel, like the detection.

### 4.4 The four modes

**A. Optical to NIR.** Detect on the optical. Project the optical
segments onto the NIR grid. Measure the NIR inside them (flux, mean
surface brightness, S/N within the footprint, weighted by the
coverage). Pair with the NIR's own detection (4.3), when it exists,
to see which optical sources the NIR finds by itself, as a function
of surface brightness and size.

**B. NIR to optical.** The same with the roles swapped.

**C. Intersection.** Detect on both. Project the NIR segments onto
the reference grid. For every group of 4.3, the intersection of the
footprints is a footprint confirmed by both datasets; the union is
kept as an alternative. The catalogue records the class of every
group. Because the PSF and the depth differ, the intersection is set
by the shallower or sharper dataset; an optional dilation of the
sharper footprints by the PSF difference is worth testing.

**D. Stack.** This is the only mode that resamples images.

1. **Reference grid: a parameter** of the combination, set in the
   driver script (`reference='vst'`). Default: the finest grid of the
   datasets, the VST here.
2. **Resampling: a parameter**, default `'nearest'`. Every pixel of
   the reference grid takes the value of the pixel of the other grid
   that contains its centre, so a VIRCAM pixel fills about 1.7 x 1.7
   VST pixels with its own value. The pixel-to-pixel lookup is the
   same local affine map as the projection of segments (4.2), so the
   default needs no new dependency. Why it suits detection:
   - the values are not averaged, so the S/N of every pixel keeps
     its distribution (unit scatter on empty sky);
   - the price is blocks of identical values, which correlate the
     noise on the scale of the coarse pixel; after the smoothing of
     the detection array this changes the scatter, hence step 5.
   The alternatives `'interp'` and `'adaptive'` use `reproject`
   (0.19.0 is in the `sunrise` env).
3. Resample per cell, inside the function of a `LazyDetectionArray`,
   so memory stays bounded as now. The margin of a piece grows by
   one coarse pixel.
4. Combine in S/N space: every dataset contributes its own S/N map,
   which needs no common units or zero points. Both usual choices are
   offered, as a parameter: the weighted sum
   `sum(w_i S/N_i) / sqrt(sum(w_i^2))` (default) and the chi-square
   image of Szalay, Connolly & Szokoly (1999).
5. Correlated noise: the stacked, smoothed S/N no longer has unit
   scatter. It is renormalised by the scatter measured on empty sky
   in each cell.
6. Detect as usual. Then project the segments back to every dataset
   (4.2) and measure on native pixels.

PSF matching is not needed for detection. It is needed for colours
measured through the same apertures, and is the follow-up once the
projection works (M7).

### 4.6 Catalogue outputs

Every output that the modes allow is written, in the catalogue folder
of the run, one table per item:

| Output | Mode | Content |
| --- | --- | --- |
| Catalogue of each dataset | all | As today: packed segments and properties, with `cell_id`. |
| Forced measurements | A, B | For every source, the other dataset measured inside the projected footprint: flux, mean surface brightness, S/N, area, coverage-weighted and binary. |
| Pairs | A, B, C | Every overlapping pair: labels, cells, `n_AB`, both fractions, intersection over union, centroid offset. |
| Groups | A, B, C | Every connected group: members, class (1-1, 1-n, n-1, n-m, A only, B only), owning cell. |
| Confirmed footprints | C | Intersection and union of every group, as segments on the reference grid, with their properties in every dataset. |
| Stacked catalogue | D | Sources of the stacked detection, projected back and measured in every dataset on native pixels. |
| Recovery summary | A, B, C, D | Recovered fraction and footprint-size ratio in bins of surface brightness and area, per dataset. |
| Colours inside footprints | A, B, C, D | Flagged as not PSF-matched until M7. |

The parameters of the run (reference grid, resampling, coverage
threshold, S/N combination, astrometric offset applied) are written
with the catalogue, as `write_catalogue` does now.

### 4.5 Where the code goes

| Piece | Location |
| --- | --- |
| `Dataset`, `Field` with datasets | `attila/field/field.py` |
| Detection array of a dataset (generalised `_snr_smoothed`, kernel in arcsec) | `attila/pipelines.py` |
| Astrometric patch, map between grids | `attila/field/astrometry.py` |
| PSFs and matching kernels | `attila/field/psf.py` |
| `project_segment`, `project_sources` (`Sources.project_to`) | `attila/tiling/projection.py` |
| Photometry of projected footprints (`Properties`) | `attila/properties/photometry.py` |
| Pairing and groups | new `attila/tiling/association.py` |
| Mode D (resampling, S/N combination, renormalisation) | new `attila/detection/stacking.py` |
| Drivers of modes A to D | `attila/pipelines.py` |

Changed on 8 December 2026: the first pieces were written in a
separate `attila/multiwavelength/` sub-package. They were moved into
the sub-packages of the original design (field, tiling, detection,
properties), and the pieces still to write follow the same rule: a
piece goes where the object it works on lives. The file references of
§3.1 are those of 3 December; `healpix.py` is now
`attila/tiling/tilingrid.py` (the tiling) and
`attila/detection/detection.py` (`detect_in_cells`,
`LazyDetectionArray`).

Dependencies: the projection, the pairing and mode D with nearest
resampling need only `numpy`, `astropy` and `astropy-healpix`, which
are already required. The other resampling methods of mode D need
`reproject`, added as an optional extra
(`multiwavelength = ["reproject"]`). NIR filter curves go into
`synphot_filters/` for the extinction.

No existing function changes its behaviour, so the 1.x API is not
affected.

## 5. Milestones

| Milestone | Content | Done when |
| --- | --- | --- |
| M0 | Inventory of the VIRCAM data (§2b): bands, pixel scale, PSF, units, weight maps and their conversion to RMS, how the background was subtracted, coverage of the Hydra fields. Relative astrometry against the VST with Gaia stars. | The overlap, the noise model and the offset are known. |
| M1 | `Dataset`, detection array per dataset with the kernel in arcsec. VIRCAM detected alone with `detect_in_cells` on the tiling of the VST. | A VIRCAM catalogue whose `cell_id` matches the VST one. **Code done 8 December 2026**: `Dataset`, `Field.add_dataset`, `Field.select` in `attila/field/field.py`, the stages on a dataset, tests in `tests/test_field.py` (a second synthetic dataset detected on the tiling of the first). The VIRCAM run is still to do. |
| M2 | Projection (4.2) with its unit tests and a timing; astrometric patch. | **Done 3 December 2026**: `attila/tiling/projection.py` (first written as `attila/multiwavelength/projection.py`), 13 tests in `tests/test_projection.py`, timing in 4.2. |
| M3 | Modes A and B, pairing (4.3), forced measurements, their outputs (4.6). | Recovered fraction versus surface brightness on the Hydra overlap. |
| M4 | Mode C and its outputs. | Catalogue of confirmed footprints, with the classes of the groups. |
| M5 | Mode D: reference grid and resampling as parameters, nearest by default; both S/N combinations. | Stacked detection, compared with C. |
| M6 | Documentation, CHANGELOG, tests. | Release 0.2.1. |
| M7 | PSF matching, once the projection works. Whether it enters 0.2.1 or follows is decided then. | Colours inside footprints no longer flagged. **Started 3 December 2026**: `attila/field/psf.py`, tests in `tests/test_psf.py`; the PSF of the VIRCAM H image and the matching kernels were built. Segment aperture corrections and coverage-weighted photometry of projected sources: `attila/properties/photometry.py`, tests in `tests/test_photometry.py`. Still to do: apply the kernels in modes C and D. |

## 6. Risks

- **Astrometric offsets between the cameras** look like footprint
  differences. Measure them first (M0).
- **PSF and depth differences** are easy to read as detection
  differences. The comparison must be made as a function of surface
  brightness and size, not as a single fraction.
- **Large pixel-scale ratios.** Not an issue for VIRCAM (1.7), but
  with a coarse camera (WISE, 2.75") one pixel covers about 170 VST
  pixels and a binary footprint means little. The coverage map and
  the weighted sums are kept for that case.
- **Noise model of VIRCAM.** Weight maps are relative; the RMS they
  imply must be scaled on empty sky, or every S/N is off by a
  constant.
- **Background subtraction in the NIR.** NIR reductions often remove
  the background on small scales, which removes low-surface-brightness
  light. For LSB galaxies this can dominate any comparison. Check how
  the NIR mosaics were reduced (M0).
- **Correlated noise in mode D**, which raises false detections if
  not renormalised.
- **Coverage edges**: cells partly covered by the NIR. Use the
  coverage masks of `make_tiles`.

## 7. Out of scope

- PSF-matched multi-band photometry, until M7: the colours inside
  the footprints are written but flagged.
- Joint deblending of several datasets. It belongs to the scene
  modelling of the 0.3 line (future 2.x); scarlet2 is designed to fit
  observations with different resolutions together (not verified for
  version 0.5.1).
- HATS Parquet output (`NOTES_future_features.md` §1).

## 8. Earlier attempts

The only earlier code found that resamples between grids is
`sunrise_Hydra_mosaic/intersections/E_SE/cutout_reproject.py`, which
resamples whole VST images of two pointings with `reproject_interp`.
Nothing projects segments.

## 9. Decisions and questions

Decided on 3 December 2026:

| # | Question | Decision |
| --- | --- | --- |
| 1 | Which NIR data? | VIRCAM; download in progress. Details at M0 (§2b). |
| 2 | VIRCAM coverage and bands | H only; the coverage is recorded with the data (§2b). |
| 3 | Reference grid for C and D | A parameter of the combination, set in the driver script. Default: the finest grid (VST), with the other datasets resampled by nearest pixel (§4.4 D). |
| 4 | Threshold of the binary projected footprint | A parameter, default 0.5 of the pixel area. |
| 5 | What to compare in A and B | Every catalogue output the modes allow (§4.6). |
| - | Astrometry | Every dataset tied to Gaia, by a correction patch on top of the existing solution (`'shift'` by default, `'affine'` as option), not by solving it again. |
| 7 | Releases | One release, 0.2.1. |
| - | PSF matching | After the projection works (M7). |

Open:

| # | Question | Why it matters |
| --- | --- | --- |
| 9 | Which version of the H image to use, and its zero point? | Extended light and colours of large galaxies; photometry in H. |
| 6 | Default S/N combination in D: weighted sum (proposed) or chi-square image? | Both are offered; only the default is open. |
| 8 | Is there code from the earlier attempt, outside what §8 lists? | Reuse. |
