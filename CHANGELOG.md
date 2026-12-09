# Changelog

## 0.2.1 (9 December 2026)

Minor additions on the 0.2 line, on the way to 1.0.0.

- **Datasets** (`attila.field.field.Dataset`, milestone M1 of
  `PLAN_multiwavelength.md`). A dataset groups the images of one
  camera on one pixel grid (checked at construction) with their zero
  points, units, PSF widths, filter curves and the recipe of their
  detection array: the bands that are summed, their weights and the
  width of the smoothing kernel in arcsec.
  - `Field.datasets`, `Field.dataset`, `Field.add_dataset` and
    `Field.select(name)`, which returns the field of one dataset. A
    field built as before has one dataset, `'main'`, and its
    catalogues are unchanged.
  - `pipelines.combine` builds the detection array from the recipe of
    the dataset (`Dataset.signal_to_noise`, `Dataset.sigma_pixels`)
    and registers it as the detection band of the dataset (`'gr'` as
    before for the main one, `'<name>:<bands>'` for the others). It
    accepts the tiling of another dataset, so that the sources of
    both carry the same cell identifiers.
  - `pipelines.detect` and `deblend` write the catalogues of the
    other datasets in `./output/<name>/`, and take the filter curves
    of the extinction from `Dataset.filters`.
  - Changed: `combine` sums all the bands of the field. A field with
    bands other than g and r was summed over g and r only; give
    `detection={'bands': ['g', 'r']}` to a `Dataset` to keep that.
  - Not done yet: the run on the VIRCAM images (the data were not at
    hand) and the NIR filter curves in `synphot_filters/`.

- **Restructuring: one design.** What 0.2.0 and 0.2.1 added next to
  the original modules now takes the place of what it replaces, in
  the original layout. The catalogues are unchanged (identical
  tables, footprints, cells and peaks on a synthetic field). Scripts
  need the new names:

  | Before | Now |
  | --- | --- |
  | `attila.tiling.healpix.HealpixTiling` | `attila.tiling.tilingrid.Tiling` |
  | `attila.tiling.tilingrid.Tiling` (RA/Dec rectangles), `guess_shape` | removed; `guess_order` gives the order for a tile area |
  | `attila.tiling.healpix.detect_in_cells`, `LazyDetectionArray` | `attila.detection.detection` |
  | `pipelines._combine_healpix`, `_detect_healpix`, `_deblend_healpix` | `pipelines.combine`, `detect`, `deblend`, with the same keyword arguments |
  | `attila.multiwavelength.projection` | `attila.tiling.projection`; `AstrometricPatch` and `GridMap` in `attila.field.astrometry` |
  | `attila.multiwavelength.psf` | `attila.field.psf` |
  | `attila.multiwavelength.photometry` | `attila.properties.photometry` |

  - `Tiling(header_dict, order, margin_sky, grid_type, centres)`:
    the order and the margin stand for the tile shape and the
    overlap; `grid_type='sparse'` keeps the cells that contain
    `centres`. `get_box_data` returns any pixel box as a tile.
    Removed with the rectangles: the stitching of the tile
    segmentations (`_combine_labels`, `combine_func`), the grid and
    sparse builders, `wcs_intersection`.
  - Tiles are cells: `BaseTile` has `cell_id`, `inner_box` and
    `outer_box`, and `remove_overlap()` crops the margin.
    `DetectionTile` turns its segments into sources (`to_source`,
    `touches_border`, `overlaps_cell`, `segment_pixel`, `label_at`);
    `detect_in_cells` works through it.
  - `Source(cell_id=..., peak=...)` and `Sources.catalogue` are
    attributes that always exist (None when not set).
  - `pipelines.detect(threshold=1, nconn=100, ...)` and
    `pipelines.deblend(nlevels=10, contrast=1/8, ...)`: the values
    of the template are keyword arguments. `deblend` reads the
    catalogue file when there is one and deblends in memory
    otherwise.
  - `Image.psf`, `Image.psf_oversampling` and `Image.build_psf`: the
    PSF stays with the image and its cutouts, and `AP_initialize`
    uses it when no `psf_path` is given.
  - `Properties` measures projected sources: `flux_projected`,
    `flux_projected_err`, `flux_binary`, `area_coverage`,
    `frac_bad`, `coverage_lost` and `aperture_correction`, set up
    with `background`, `correlation`, `bad_value` and `kernels`.
  - `ConvolutionTile.apply_convolution_function` keeps the WCS of the
    detection array (it was replaced by None).
  - Tests of the tiling, the tiles, the detection by cells and the
    three stages on a synthetic field (`tests/`).
  - The profiling harness builds the HEALPix tiling (`--order`,
    `--margin-arcmin`) and profiles the stages of the package by
    default; a driver script is given with `--pipeline`.

- `Extinction`: when `extinction_maps_folder` is not given, the dust
  maps are read from the `data_dir` of the `dustmaps` configuration
  (`~/.dustmapsrc`) if it holds an `sfd/` folder, and otherwise from
  `dustmaps/` at the repository root as before.
- Added `envs/`: exports of the conda environments used in
  development.
- Added `attila.tiling.projection` (first as
  `attila.multiwavelength.projection`), the first part of the
  work across datasets (`PLAN_multiwavelength.md`): the footprints of
  a catalogue are projected onto the pixel grid of another dataset
  without resampling any image (`project_segment`,
  `project_sources`), with the covered fraction of every target pixel
  and a binary footprint (threshold 0.5 by default).
  `AstrometricPatch` ties a grid to a reference catalogue (Gaia) with
  a shift or an affine correction of its pixel coordinates, fitted
  on stars, on top of its WCS.
  The parts of the work that depend only on the source (its sky
  frame and the distances of its pixels to the edge of the
  footprint) are computed once and kept in the source, so repeated
  projections are 2 to 9 times faster than the first version; only
  the pixels near the edge of a footprint are sampled, with the same
  result. `Sources.project_to` is a shortcut for `project_sources`.
- `attila.field.psf`: the PSF of a dataset built from star
  positions (`build_epsf`, photutils `EPSFBuilder` with the settings
  of the VST core PSFs, without the smoothing that broadens PSFs at
  oversampling 1), its curve of growth, FWHM and 1D profile for the
  profile fits, resampling to another pixel scale, and the kernels
  that match a set of PSFs to the broadest one (`match_psfs`).
  `write_psf` writes the files that `AP_initialize` reads.
- `attila.properties.photometry`: photometry of a footprint
  across datasets. `segment_aperture_correction` (and
  `aperture_corrections` for a catalogue) gives, at fixed segment, the
  fraction of light that a PSF difference moves in or out of it,
  `F_S(image * K) / F_S(image)` with the matching kernel `K`, from a
  padded cutout and no model; `psf_aperture_correction` gives the same
  for a point source from the PSFs. `projected_fluxes` measures
  projected sources on the target image with coverage-weighted pixels
  (area conserved), errors with a noise-correlation factor
  (`noise_correlation`, which keeps the partly masked blocks so that
  large blocks can be measured among masked sources), and the
  fraction on missing pixels.
  For a catalogue, `aperture_corrections` convolves the image once,
  by tiles with threaded FFTs (`convolve_image`), and reads every
  correction off it (`corrections_from_convolved`): the same values as
  per-source cutouts (`method='cutout'`), about 7 times faster on
  25,000 sources.
- `compute_edge_distances(method='image')` (the default): one label map
  of the catalogue and one tiled chessboard distance transform instead
  of one Euclidean transform per footprint. The maps are lower bounds
  of the exact ones (all a projection needs), so the coverages are the
  same; overlapping footprints fall back to `method='segment'`.
  About 1.5 times faster on 73,000 Hydra segments, for slightly more
  edge sampling.

## 0.2.0 (19 November 2026)

- Added `attila.tiling.healpix`: tiles defined as HEALPix cells and
  detection by cell ownership (`detect_in_cells`), with no stitching
  of the tile segmentations. `pipelines.combine` and
  `pipelines.detect` accept a `HealpixTiling`.
- Added `segment(merge_touching=True)`, which merges the segments
  that touch after the closing, as the relabelling of the mosaic did.
- Faster measurements: the image cutouts of the sources are sliced
  directly when the images share the pixel grid of the catalogue
  (`Image.cutout_pixels`, with the WCS built only on request), the
  sky coordinates of the centroids are computed in one call, and
  `Properties.detection_properties(n_workers=...)` measures stacks of
  sources in parallel. The tables are unchanged.
- `detect_in_cells`: sources cut by a cutout are grouped and detected
  again in parallel on a box found in one step (`threshold`), and the
  cells can run in worker processes (`backend='processes'`).
- Streaming HEALPix detection: `combine` returns a
  `LazyDetectionArray` that computes the cutout of a cell when it is
  requested, reading only that part of the images; `detect` segments,
  measures and saves the sources cell by cell and releases the
  cutout. The memory in use scales with the number of workers and
  with the largest source, not with the field. The catalogue is
  unchanged.
- `Field(max_abs_value=1e6)`: data pixels with a larger absolute
  value are set to NaN in memory when the field is loaded (the files
  are not modified); the counts are in `Field.masked_pixels`.
- Faster deblending of large sources, without modifying photutils.
  `attila.deblending.deblending.LocalWatershedDeblender` is a
  subclass, defined in ATTILA, of the photutils class that deblends
  one source; it replaces one method, `apply_watershed`.
  - What photutils does: the source is divided among the candidate
    peaks by a watershed; if a child holds less than `contrast` of
    the flux, the faintest child is removed and the watershed is run
    again on the whole source, until every child passes. Large
    sources have many faint candidates, so the whole source is
    flooded 40 to 100 times.
  - What ATTILA does: when a child is removed, the pixels of the
    other children cannot change, so the watershed is run only on
    the box of the removed child. Thresholds, markers and selection
    criteria are those of photutils.
  - Effect on the Hydra S mosaic (26133 sources, 10 processes):
    209 s -> 19 s; the largest source, 191 s -> 17 s. 26131 label
    maps are identical to photutils; the differences are pixels
    with exactly equal values, see `KNOWN_ISSUES.md`.
  - `deblend(..., fast=False)` calls
    `photutils.segmentation.deblend_sources` as before; this is
    also what happens, with a warning, if a future photutils no
    longer provides the class. `tests/test_deblending.py` compares
    the two and should be run after updating photutils.
- `pipelines.deblend` hands the largest sources to the pool first,
  one at a time, and restores the order of the catalogue.
- Measured against 0.1.0 on the Hydra S mosaic (21112 x 14611
  pixels, same machine, the driver's parameters, two deblending
  passes): 2011 s -> 212 s, peak memory 10.3 GB -> 3.5 GB, output
  1612 MB in 246489 files -> 154 MB in 297 files. The catalogues
  have 26127 and 26133 detected sources.
- Streaming deblending for HEALPix tilings (`_deblend_healpix`):
  every packed file of the detection is a task; a worker reads it,
  deblends and measures its sources and writes a packed file of
  the result. No source is sent between processes and the main
  process only collects the tables. Hydra S mosaic: 145 s and
  5.9 GB -> 26 s and 2.0 GB, same table.
- `catalogue.json` (`write_catalogue`, `read_catalogue`) declares
  the packed files of a catalogue, with the cell, the number of
  sources and the largest area of each. The stages hand over this
  file instead of the sources; `Sources.load_light` reads it.
- With HEALPix tiles `detect` no longer returns the sources in
  memory by default (`keep_sources=False`).
- Packed catalogues: the HEALPix detection saves one zstd file per
  cell (`write_pack`, `read_pack`, folder `cells/`) instead of three
  files per source; `Sources.load_light` reads both layouts. Only
  the pixels inside the footprints are stored.
- Terraced detection cutouts (`detect_in_cells(det_step=...)`,
  `terrace_values`): the values stored in the sources are levels
  with a constant relative step (0.1% by default in the pipeline),
  saved exactly as level indices.
- Added `gaussian_smooth`, a separable Gaussian smoothing that
  ignores invalid pixels.

## 0.1.0 (2026-11-18)

First tagged version of ATTILA, the code presented in
Borsato et al. 2026, A&A, 714, A223.

- Documented the whole package: docstrings, `README.md` and
  `KNOWN_ISSUES.md`.
- Added the packaging metadata (`pip install -e .`), the BSD 3-Clause
  licence, `CITATION.cff` and `attila.__version__`.
- Fixed bugs in the computation of the Galactic extinction and in the
  PSF convolution of the 1D profile fits.
- `attila.tiling.sources` replaces `sources_dev`; catalogues stored
  with the older layout are still read.
- General clean-up: unused code removed and several minor fixes.
- Added a profiling harness for the detection pipeline.
