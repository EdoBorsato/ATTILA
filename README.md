# ATTILA

Detection, deblending and fitting of low-surface-brightness galaxies in
wide-field, multi-band imaging.

The package takes a set of co-registered images with their noise maps,
splits the sky into HEALPix tiles, builds a signal-to-noise detection
image, segments it, measures the detected sources and deblends them. Selected
sources can then be modelled in 2D with AstroPhot and analysed with
isophotes, curves of growth and 1D Sersic fits.

This is the README of version 0.2.1. The repository is under active
development; see [Versions](#versions) for the other releases and how
to get each of them.

## Processing flow

1. **Field** (`attila.field`): load the images and noise maps of every
   band; attach distance, redshift and zero points. The images of
   one camera on one pixel grid are a `Dataset`, which also holds the
   recipe of its detection array; a field has one and can be given
   more. The PSF of an
   image (`Image.build_psf`, `attila.field.psf`) and the correction
   that ties its pixel grid to a reference catalogue
   (`attila.field.astrometry`) are described here too.
2. **Tiling** (`attila.tiling.tilingrid`): split the common footprint
   of the bands into tiles, the HEALPix cells of a given order. The
   data of a tile are always cut out on the native pixel grid, as the
   bounding box of the cell plus a margin (`attila.tiling.tiles`).
3. **Combine** (`attila.pipelines.combine`): per tile, compute the
   signal-to-noise ratio of the summed bands of the dataset,
   `(g + r) / sqrt(noise_g^2 + noise_r^2)`, and smooth it with a
   Gaussian kernel. This is done when the tile is detected, so only
   the cutouts being worked on are in memory.
4. **Detect** (`attila.pipelines.detect`,
   `attila.detection.detection`): segment each tile with
   `photutils.segmentation.detect_sources` and store one `Source` per
   segment. A source belongs to the cell that contains its peak;
   nothing is stitched.
5. **Measure** (`attila.properties`): Galactic extinction (SFD map,
   G23 curve, synphot filters), magnitudes, surface brightnesses and
   centroids, written to `properties.csv`.
6. **Deblend** (`attila.pipelines.deblend`): multi-threshold
   deblending of every source with `photutils`, then measure again.
7. **Fit** (`attila.fitting`, `attila.interactive`): AstroPhot Sersic
   models of a target and its neighbours, isophotes on the partial
   residuals, curves of growth and 1D Sersic MCMC.

Across datasets (images of another camera, on another pixel grid)
nothing is resampled: the footprints of the sources are projected
onto the other grid (`Sources.project_to`,
`attila.tiling.projection`) and measured there with `Properties`
(`attila.properties.photometry`).

## Repository layout

| Path | Lines | Content |
| --- | ---: | --- |
| `attila/pipelines.py` | 1004 | Template of the three pipeline stages: `combine`, `detect`, `deblend`. |
| `attila/attila_logger.py` | 26 | Package logger (console and `example.log`). |
| `attila/field/field.py` | 1121 | `Field`, `Dataset`, `Image`, `MultibandImage`. |
| `attila/field/psf.py` | 485 | PSFs of the images: `build_epsf`, FWHM, profile, `match_psfs`, `write_psf`. |
| `attila/field/astrometry.py` | 421 | `AstrometricPatch`, `GridMap`: corrections of a pixel grid and maps between grids. |
| `attila/tiling/tilingrid.py` | 829 | `Tiling` (HEALPix cells), `guess_order`. |
| `attila/tiling/tiles.py` | 745 | `BaseTile`, `ConvolutionTile`, `DetectionTile`: the data of one cell. |
| `attila/tiling/sources.py` | 1852 | `Source`, `Sources`, packed catalogues, flat file layout, zstd compression. |
| `attila/tiling/projection.py` | 1128 | Projection of the footprints onto another pixel grid (`project_sources`). |
| `attila/tiling/sources_dev.py` | 12 | Deprecated alias of `sources.py`, kept for old scripts. |
| `attila/detection/detection.py` | 863 | `segment`, `detect_in_cells`, `LazyDetectionArray`: detection by cell ownership. |
| `attila/deblending/deblending.py` | 302 | `deblend`, `LocalWatershedDeblender` (photutils deblender with a local watershed). |
| `tests/` |  | Checks on synthetic fields and against photutils (`pytest tests`). |
| `attila/properties/extinction.py` | 363 | `Extinction`. |
| `attila/properties/properties.py` | 1080 | `Properties`. |
| `attila/properties/photometry.py` | 528 | Photometry of projected footprints, segment aperture corrections. |
| `attila/utils/image_utils.py` | 279 | Unit conversions and small array helpers. |
| `attila/packing/packing.py` | 457 | `Packing`: rectangle packing of source cutouts. |
| `attila/packing/interactive.py` | 453 | `InteractivePlotter`: visual classification of UDG candidates. |
| `attila/fitting/deblend_2D.py` | 1512 | AstroPhot wrappers, `AP_deblend`, model editing widgets. |
| `attila/fitting/isophote.py` | 867 | `Ellipse_isophote`, `IsophotesAnalysis`. |
| `attila/fitting/COG.py` | 398 | `COG`, `AperturePhotometry`. |
| `attila/fitting/profiles.py` | 730 | 1D Sersic + sky likelihood and emcee fit (`FitProfile`). |
| `attila/interactive/fitprep.py` | 1062 | `PlotTarget`, `PlotApModel`. |
| `attila/interactive/masking_segment.py` | 831 | Interactive mask and segment editors. |
| `attila/interactive/profile_masking.py` | 156 | Interactive masking of 1D profiles. |
| `profiling/` |  | Profiling harness for the detection pipeline. |
| `synphot_filters/` |  | DECam, SDSS and Gaia filter transmission curves. |
| `NOTES_future_features.md` |  | Design notes: HEALPix tiling, model-based deblending. |
| `PLAN_multiwavelength.md` |  | Plan of the work across datasets (0.2.1). |
| `PLAN_0.3.0.md` |  | Proposal for version 0.3.0: scene modelling with scarlet2. |
| `CHANGELOG.md` |  | What changed in each version. |
| `KNOWN_ISSUES.md` |  | Open bugs and inconsistencies, and what was fixed. |

Not tracked: `dustmaps/` (SFD maps, 129 MB, if kept in the
repository), `attila.zip` (old
snapshot), `mtobjects/` (MTObjects comparison, not published yet),
`archive/` (local copies of retired code) and `profiling/results/`.

## Installation

ATTILA needs Python 3.10 or later; it is developed with Python 3.12.
Install it in editable mode from a clone of the repository, so that
the filter curves in `synphot_filters/` are found. The clone below is
that of version 0.2.1:

```bash
git clone --branch v0.2.1 https://github.com/EdoBorsato/ATTILA.git
cd ATTILA

# Optional: a dedicated environment.
conda create -n attila python=3.12
conda activate attila

pip install -e .                         # detection pipeline
pip install -e ".[fitting,compression]"  # everything
```

The plain install covers detection, deblending and the measurements.
The `fitting` extra adds the AstroPhot models, the isophotes, the 1D
fits and the interactive tools; `compression` adds the zstd
compression of the source catalogues.

The SFD dust maps (about 130 MB) are not in the repository. Download
them once into a folder of your choice, here `dustmaps/` at the
repository root:

```bash
python -c "from dustmaps.config import config; \
config['data_dir'] = '$PWD/dustmaps'; \
import dustmaps.sfd; dustmaps.sfd.fetch()"
```

This stores the folder as `data_dir` in `~/.dustmapsrc`, the
configuration of the `dustmaps` package, which ATTILA reads. To use
maps kept elsewhere, for example on an external drive, set `data_dir`
to that folder (the one holding `sfd/`) in the same way, or pass
`extinction_maps_folder` to `Extinction`. If `data_dir` is not set or
has no `sfd/`, ATTILA looks in `dustmaps/` at the repository root.

Check the installation with:

```bash
python -c "import attila; print(attila.__version__)"
```

## Versions

Every release is a tag of the repository, with a page under
[Releases](https://github.com/EdoBorsato/ATTILA/releases) from which
its source can be downloaded as an archive. Each version has its own
README, with the installation and the examples that apply to it.

| Version | Tag | Branch | Content |
| --- | --- | --- | --- |
| 0.2.1 | `v0.2.1` | `dev-0.2` | This version: HEALPix tiling as the one tiling of the package, datasets, PSFs, projection of the footprints between pixel grids. |
| 0.2.0 | `v0.2.0` |  | HEALPix tiling and detection by cell ownership, next to the rectangular tiling of 0.1.0. |
| 0.1.0 | `v0.1.0` | `main` | The code presented in Borsato et al. 2026, A&A, 714, A223. |

To install another version, clone its tag and follow the README of
that clone:

```bash
git clone --branch v0.1.0 https://github.com/EdoBorsato/ATTILA.git ATTILA-0.1.0
cd ATTILA-0.1.0
pip install -e .
```

Two versions cannot be installed in the same environment: use one
environment per version. In an existing clone, `git checkout v0.1.0`
(or `v0.2.1`) switches the code of an editable install to that
version. `CHANGELOG.md` lists what changed between them; scripts
written for 0.2.0 need the new names given there.

## Requirements

The detection pipeline uses `numpy`, `scipy`, `astropy`, `photutils`,
`shapely`, `pandas`, `matplotlib`, `tqdm`, `dustmaps`,
`dust_extinction` and `synphot`.

The fitting and interactive modules also use `astrophot`, `emcee`,
`corner`, `ipywidgets`, `rasterio` and `rpack`; `compress` /
`decompress` and the packed catalogues in `attila/tiling/sources.py`
use `zstandard`; the tiling uses `astropy-healpix`. All of
them are installed by the commands above.

## Running the detection pipeline

```python
from astropy import units as u

from attila import pipelines
from attila.field.field import Field
from attila.tiling.tilingrid import Tiling

field = Field({"g": "path/prefix_g", "r": "path/prefix_r"})
field.zpt = {"g": 30.0, "r": 30.0}

# Order 9 cells are 6.9 arcmin wide, order 10 cells 3.4 arcmin.
tiling = Tiling(
    field.multibandimages.property_dict("header"),
    order=9,
    margin_sky=1 * u.arcmin,
)
tiling.make_tiles()

sources = pipelines.deblend(
    *pipelines.detect(*pipelines.combine(field, tiling))
)
```

The sources do not depend on the order or on the margin: a source
larger than a cell is detected whole and assigned to the cell of its
peak, stored in the column `healpix_cell`. `guess_order` gives the
order for a wanted tile area, and
`Tiling(..., grid_type="sparse", centres=...)` keeps only the cells
that contain given positions.

The stages work cell by cell and keep nothing in memory: `sources`
holds the table (`sources.properties`) and the path of the file that
declares the saved catalogue (`sources.catalogue`). Read the sources
back with:

```python
from attila.tiling.sources import Sources

deblended = Sources.load_light("output/deblend/1_100_10")
```


The pipeline is driven by a script that lives next to the data and
defines the stages with the parameters of that data set. It expects
`<prefix>_<band>_data.fits` and `<prefix>_<band>_noise.fits`, the
`synphot_filters/` folder (by default the one at the repository root)
and the dust maps (see Installation). `attila/pipelines.py` is the
in-package template of such a script; its parameters are keyword
arguments:

```python
combined = pipelines.combine(field, tiling, sigma=2.0)
detected = pipelines.detect(*combined, threshold=1, nconn=100)
sources = pipelines.deblend(*detected, nlevels=10, contrast=1 / 8)
```

Images are in counts with one zero point per band (`field.zpt`).

## Working across datasets

A catalogue detected on one pixel grid is measured on the images of
another camera without resampling them:

```python
from attila.properties.properties import Properties

# The footprints on the grid of the other field, with the fraction
# of every pixel they cover.
projected = deblended.project_to(other_field.multibandimages["H"].header)

props = Properties(projected, other_field)
props.functions = [props.label, props.flux_projected,
                   props.flux_projected_err, props.frac_bad]
table = props.detection_properties().properties
```

The images of the other camera can also be part of the same field,
as a second dataset that is detected on its own pixels and on the
same tiling, so that its sources carry the same cell identifiers:

```python
from attila.field.field import Dataset

field.add_dataset(Dataset(
    "nir", [image_J, image_Ks],              # `Image` objects, one grid
    zero_points={"J": 28.0, "Ks": 27.5},
    filters=["2MASS.J", "2MASS.Ks"],         # curves in synphot_filters/
    detection={"bands": ["J", "Ks"], "sigma": 0.6 * u.arcsec},
))

nir = field.select("nir")                    # the field of that dataset
detected = pipelines.detect(*pipelines.combine(nir, tiling))
# written to ./output/nir/detection/...
```

`attila.field.astrometry.AstrometricPatch` ties a grid to a reference
catalogue before the projection, `attila.field.psf.match_psfs` gives
the kernels for `Properties.aperture_correction`, and
`Image.build_psf` builds the PSF that the fits use.

## Profiling

`profiling/profile_detection_pipeline.py` runs the three stages under
`cProfile` and records their wall time and peak memory. By default
the stages are those of `attila/pipelines.py`; `--pipeline` takes a
driver script that defines its own.

```bash
# Central 6000 x 6000 pixels, a few minutes.
python profiling/profile_detection_pipeline.py --crop 6000 \
    --order 10

# Full mosaic, wall times and memory only.
python profiling/profile_detection_pipeline.py --no-cprofile

# Inspect one stage.
python -m pstats profiling/results/<run>/detect.prof
```

## Documentation style

Comments follow PEP 8 and docstrings follow PEP 257 with numpydoc
sections, wrapped at 72 characters.

## Citing ATTILA

If you use ATTILA, please cite the presentation paper:
Borsato et al. 2026, A&A, 714, A223,
[doi:10.1051/0004-6361/202660975](https://doi.org/10.1051/0004-6361/202660975)
([arXiv:2605.21598](https://arxiv.org/abs/2605.21598)). The full
reference is in `CITATION.cff`.

## Licence

BSD 3-Clause, see `LICENSE`.
