"""
Sky tiling of a multi-band field in HEALPix cells.

A wide-field mosaic is too large to be processed in one go, so the
pipeline splits it into tiles defined on the sky. This module
provides:

- `Tiling`, whose tiles are the cells of the HEALPix tessellation of
  the sky (nested scheme, ICRS) that fall on the images of all the
  bands. It selects the cells (`make_tiles`), extracts the data of a
  tile (`get_tile_data`) or of any pixel box (`get_box_data`) and
  writes the result of a tile into full-size arrays
  (`tile_to_mosaic`);
- `guess_order`, which proposes the HEALPix order whose cells match a
  target tile area.

The cells are defined on the sky and not by the data: a cell
identifier points to the same region for every band, epoch and
survey, the cells have the same area at every declination, and their
identifiers are the index used by HATS / LSDB catalogues.

Only the index of a tile is HEALPix. The data of a tile are cut out
of the images on their own pixel grid, as the bounding box of the
cell plus a margin, so nothing is resampled.

The tiles are processed independently and their results are not
stitched together: a source belongs to the cell that contains its
peak (`attila.detection.detection.detect_in_cells`). In the pipeline
flow the module sits between `Field` (the images) and the detection
step that runs on every tile.
"""
import pickle

from os import path
from threading import Lock
from typing import Callable, Dict, Literal, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
import pandas as pd

import shapely as sh

from astropy import units as u
from astropy.coordinates import ICRS, SkyCoord
from astropy.io import fits
from astropy.units import Quantity
from astropy.wcs import WCS
from astropy_healpix import HEALPix

from attila.tiling.tiles import BaseTile
from attila.utils.image_utils import clip_box

# The supported selections of cells: all those on the common footprint
# of the bands, or only those that contain given positions.
grid_types = ['grid', 'sparse']


class Tiling:
    """
    A tiling of the sky region shared by a set of single-band images.

    The tiles are the HEALPix cells of a given order (nested scheme,
    ICRS) that fall on the images of all the bands. The object is
    built from the FITS headers of the bands. It selects the cells
    with `make_tiles`, returns the data of one tile with
    `get_tile_data` and writes the result of a tile into full-image
    arrays with `tile_to_mosaic`.

    The side of a cell is about 58.6 deg / 2^order: 13.7 arcmin at
    order 8, 6.9 arcmin at order 9 and 3.4 arcmin at order 10 (see
    `guess_order`). A tile is the bounding box of its cell on the
    pixel grid of a band, enlarged by a margin: the cutouts of
    neighbouring tiles overlap by the margin and by the part of the
    boxes outside the cells.

    Attributes
    ----------
    header_dict : dict
        For every band, the FITS header of the full image.
    wcs_dict : dict
        For every band, the `astropy.wcs.WCS` of the full image.
    order : int
        The HEALPix order of the cells.
    margin_sky : float
        The margin added around the cells in the cutouts, in degrees.
    grid_type : str
        Either `"grid"` (all the cells on the common footprint of the
        bands) or `"sparse"` (only the cells that contain the
        positions given to the constructor).
    healpix : astropy_healpix.HEALPix
        The tessellation.
    cell_ids : numpy.ndarray
        The HEALPix identifiers of the tiles (nested), sorted. Set by
        `make_tiles`.
    centres : astropy.coordinates.SkyCoord
        The centres of the cells. Set by `make_tiles`.
    polygons : list of shapely.Polygon
        The footprints of the cells, with vertices in (RA, Dec)
        degrees. Set by `make_tiles`.
    """

    def __init__(
            self,
            header_dict: Dict[str, fits.Header],
            order: int = 9,
            margin_sky: Quantity = 1 * u.arcmin,
            grid_type: Literal['grid', 'sparse'] = "grid",
            centres: Optional[SkyCoord] = None,
        ) -> None:
        """
        Store the headers and define the tessellation.

        Parameters
        ----------
        header_dict
            For every band, the FITS header of the full image.
        order
            The HEALPix order of the cells.
        margin_sky
            The margin added around every cell in the cutouts, as an
            angle. It only affects the speed of the detection: sources
            larger than the margin are handled anyway, but each of
            them costs one more segmentation.
        grid_type
            `"grid"` for all the cells on the common footprint of the
            bands, `"sparse"` for the cells that contain `centres`.
        centres
            The sky positions that select the cells, required if
            `grid_type` is `"sparse"`. After `make_tiles` the
            attribute `centres` holds the centres of the cells.

        Raises
        ------
        ValueError
            If `grid_type` is not one of `grid_types`, or if it is
            `"sparse"` and no centres are given.
        """
        if grid_type not in grid_types:
            raise ValueError(f"grid_type must be one of {grid_types}")

        if grid_type == 'sparse' and centres is None:
            raise ValueError("A 'sparse' tiling needs the centres that select its cells.")

        self.header_dict = dict(header_dict)
        self.order = int(order)
        self.margin_sky = margin_sky.to(u.deg).value
        self.grid_type = grid_type

        # The positions given by the user; `centres` is replaced by
        # the centres of the cells in `make_tiles`.
        self._requested_centres = centres

        self.healpix = HEALPix(nside=2**self.order, order='nested', frame=ICRS())

        self.cell_ids = None
        self.centres = None
        self.polygons = None

        self._boxes = {}
        self._lock = Lock()

    def __getstate__(self):
        """Return the state to pickle, without the lock."""
        state = self.__dict__.copy()
        state.pop('_lock', None)

        return state

    def __setstate__(self, state):
        """Restore the pickled state and create a new lock."""
        self.__dict__.update(state)
        self._lock = Lock()

    @property
    def bands(self):
        """The names of the bands."""
        return list(self.header_dict.keys())

    @property
    def wcs_dict(self):
        """The WCS of every band, built from the headers."""
        if getattr(self, '_wcs_dict', None) is None or set(self._wcs_dict) != set(self.header_dict):
            self._wcs_dict = {band: WCS(header) for band, header in self.header_dict.items()}

        return self._wcs_dict

    @property
    def cell_size_sky(self):
        """The side of a cell (square root of its area) in degrees."""
        return self.healpix.pixel_resolution.to(u.deg).value

    def _image_shape(self, band):
        """Return the shape `(n_y, n_x)` of the image of a band."""
        header = self.header_dict[band]

        return int(header['NAXIS2']), int(header['NAXIS1'])

    def _pixel_scale(self, band):
        """Return the mean pixel scale of a band in degrees."""
        scales = self.wcs_dict[band].proj_plane_pixel_scales()

        return float(np.mean([scale.to_value(u.deg) for scale in scales]))

    def margin_pixels(self, band):
        """
        Return the margin of the cutouts of a band in pixels.

        Parameters
        ----------
        band : str
            The name of the band.

        Returns
        -------
        int
            The margin, rounded up.
        """
        return int(np.ceil(self.margin_sky / self._pixel_scale(band)))

    def cells_of_pixels(self, x, y, band):
        """
        Return the HEALPix cell of pixel positions.

        Parameters
        ----------
        x, y : array_like
            The pixel coordinates (0-based, pixel centres at integers).
        band : str
            The band whose WCS is used.

        Returns
        -------
        numpy.ndarray
            The nested HEALPix identifier of every position.
        """
        # A WCS object is not safe to call from several threads.
        with self._lock:
            lon, lat = self.wcs_dict[band].all_pix2world(np.atleast_1d(x), np.atleast_1d(y), 0)

        return self.healpix.lonlat_to_healpix(lon * u.deg, lat * u.deg)

    def _cells_on_image(self, band):
        """
        Find the cells that fall on the image of a band.

        The image is sampled on a lattice four times finer than the
        cells, which finds every cell that lies inside the image, and
        at every pixel of its border, which finds the cells that are
        only partly on the image, however small the part.

        Parameters
        ----------
        band : str
            The name of the band.

        Returns
        -------
        numpy.ndarray
            The sorted identifiers of the cells.
        """
        n_y, n_x = self._image_shape(band)

        step = max(self.cell_size_sky / self._pixel_scale(band) / 4.0, 1.0)

        xs = np.unique(np.append(np.arange(0, n_x - 1, step), n_x - 1))
        ys = np.unique(np.append(np.arange(0, n_y - 1, step), n_y - 1))

        grid_x, grid_y = np.meshgrid(xs, ys)

        border_x = np.arange(n_x)
        border_y = np.arange(n_y)

        x = np.concatenate([
            grid_x.ravel(), border_x, border_x,
            np.zeros(n_y), np.full(n_y, n_x - 1)
        ])
        y = np.concatenate([
            grid_y.ravel(), np.zeros(n_x), np.full(n_x, n_y - 1),
            border_y, border_y
        ])

        return np.unique(self.cells_of_pixels(x, y, band))

    def _cell_boxes(self, cell_ids, band):
        """
        Return the pixel bounding boxes of cells on the image of a band.

        The border of every cell is sampled with 16 points per side,
        converted to pixels, and enlarged by two pixels, so that the
        box contains all the pixels of the cell.

        Parameters
        ----------
        cell_ids : numpy.ndarray
            The identifiers of the cells.
        band : str
            The name of the band.

        Returns
        -------
        numpy.ndarray
            One row `(y0, y1, x0, x1)` per cell, clipped to the image,
            with exclusive upper limits. A cell outside the image has
            `y1 <= y0` or `x1 <= x0`.
        """
        lon, lat = self.healpix.boundaries_lonlat(cell_ids, step=16)

        x, y = self.wcs_dict[band].all_world2pix(lon.to_value(u.deg), lat.to_value(u.deg), 0)

        n_y, n_x = self._image_shape(band)

        y0 = np.clip(np.floor(y.min(axis=1)).astype(int) - 2, 0, n_y)
        y1 = np.clip(np.ceil(y.max(axis=1)).astype(int) + 3, 0, n_y)
        x0 = np.clip(np.floor(x.min(axis=1)).astype(int) - 2, 0, n_x)
        x1 = np.clip(np.ceil(x.max(axis=1)).astype(int) + 3, 0, n_x)

        return np.stack([y0, y1, x0, x1], axis=1)

    def make_tiles(
            self,
            coverage_mask_dict: Optional[Dict[str, npt.ArrayLike]] = None,
            min_coverage: float = 0.0,
        ) -> None:
        """
        Select the cells of the tiling.

        A cell is kept if it falls on the image of every band. With
        `grid_type="sparse"` it must also contain at least one of the
        positions given to the constructor. If coverage masks are
        given, now or in a previous call, the cell must also have, in
        every band, a fraction of covered pixels in its bounding box
        larger than `min_coverage`.

        The results are stored in `cell_ids`, `centres` and
        `polygons`.

        Parameters
        ----------
        coverage_mask_dict
            For every band, a full-image array that is non-zero where
            the band has valid data. If None, the masks stored by a
            previous call, if any, are used.
        min_coverage
            The minimum covered fraction, between 0 and 1.
        """
        if coverage_mask_dict is not None:
            self.coverage_mask_dict = coverage_mask_dict
            self.min_coverage = min_coverage

        bands = self.bands

        cell_ids = self._cells_on_image(bands[0])

        for band in bands[1:]:
            cell_ids = np.intersect1d(cell_ids, self._cells_on_image(band))

        if self.grid_type == 'sparse':
            wanted = self.healpix.skycoord_to_healpix(self._requested_centres)
            cell_ids = np.intersect1d(cell_ids, np.atleast_1d(wanted))

        boxes = {band: self._cell_boxes(cell_ids, band) for band in bands}

        keep = np.ones(cell_ids.size, dtype=bool)

        for band in bands:
            box = boxes[band]
            keep &= (box[:, 1] > box[:, 0]) & (box[:, 3] > box[:, 2])

        if hasattr(self, 'coverage_mask_dict'):
            for band in bands:
                mask = self.coverage_mask_dict[band]

                for i in np.flatnonzero(keep):
                    y0, y1, x0, x1 = boxes[band][i]
                    covered = np.count_nonzero(mask[y0:y1, x0:x1]) / ((y1 - y0) * (x1 - x0))

                    if covered <= self.min_coverage:
                        keep[i] = False

        if not keep.any():
            raise ValueError("No HEALPix cell of the tiling falls on the images of all the bands.")

        self.cell_ids = cell_ids[keep]
        self._boxes = {band: boxes[band][keep] for band in bands}

        self.centres = self.healpix.healpix_to_skycoord(self.cell_ids)

        lon, lat = self.healpix.boundaries_lonlat(self.cell_ids, step=1)

        self.polygons = [
            sh.Polygon(np.column_stack([lon_i.to_value(u.deg), lat_i.to_value(u.deg)]))
            for lon_i, lat_i in zip(lon, lat)
        ]

    def add_band(self, band: str, header: fits.Header):
        """
        Return a new tiling that also includes an additional band.

        The cells are selected again, so that they fall on the images
        of all the bands including the new one. The coverage masks
        given to `make_tiles`, if any, are applied again; a mask for
        the new band is not required. The current object is not
        modified.

        Parameters
        ----------
        band
            The name of the band to add.
        header
            The FITS header of the full image in that band.

        Returns
        -------
        Tiling
            The new tiling, with `make_tiles` already called.
        """
        new_header_dict = dict(self.header_dict)
        new_header_dict[band] = header

        new_tiling = Tiling(new_header_dict, self.order, self.margin_sky * u.deg, self.grid_type,
                            self._requested_centres)

        if hasattr(self, 'coverage_mask_dict'):
            masks = dict(self.coverage_mask_dict)
            masks.setdefault(band, np.ones(new_tiling._image_shape(band), dtype=bool))

            new_tiling.make_tiles(masks, self.min_coverage)

        else:
            new_tiling.make_tiles()

        return new_tiling

    def cell_box(self, index: int, band: str, margin_pixels: Optional[int] = None):
        """
        Return the pixel box of a tile on the image of a band.

        Parameters
        ----------
        index
            The position of the tile in `cell_ids`.
        band
            The name of the band.
        margin_pixels
            The margin added around the bounding box of the cell, in
            pixels. If None, the margin of the tiling is used.

        Returns
        -------
        inner : tuple of int
            The bounding box `(y0, y1, x0, x1)` of the cell, with
            exclusive upper limits.
        outer : tuple of int
            The same box enlarged by the margin and clipped to the
            image.
        """
        if self.cell_ids is None:
            raise ValueError("The tiles are not defined yet: call 'make_tiles' first.")

        if margin_pixels is None:
            margin_pixels = self.margin_pixels(band)

        y0, y1, x0, x1 = (int(v) for v in self._boxes[band][index])

        outer = clip_box(
            (y0 - margin_pixels, y1 + margin_pixels, x0 - margin_pixels, x1 + margin_pixels),
            self._image_shape(band)
        )

        return (y0, y1, x0, x1), outer

    def _cutout_wcs(self, band, box):
        """
        Return the WCS of a pixel box of the image of a band.

        Parameters
        ----------
        band : str
            The name of the band.
        box : tuple of int
            The box `(y0, y1, x0, x1)`, with exclusive upper limits.

        Returns
        -------
        astropy.wcs.WCS
            The WCS of the cutout.
        """
        y0, y1, x0, x1 = box

        # A WCS object is not safe to use from several threads.
        with self._lock:
            return self.wcs_dict[band][y0:y1, x0:x1]

    def get_tile_data(
            self,
            index: int,
            Tile: BaseTile,
            input_dict: Dict[str, Dict[str, npt.ArrayLike]],
            margin_pixels: Optional[int] = None,
        ) -> BaseTile:
        """
        Extract the data of one tile from full-image arrays.

        A tile object is created with the sky size of a cell and the
        margin of the tiling (both in degrees) and, for every band
        and every named array of `input_dict`, the bounding box of
        the cell plus the margin is cut out of the array, on its own
        pixel grid. The cutouts are views of the input arrays, not
        copies, and are stored in the tile together with the WCS of
        the cutout. An array that is computed on request (a
        `attila.detection.detection.LazyDetectionArray`) is computed
        here, on the cutout only.

        The tile also receives the HEALPix identifier of its cell
        (`cell_id`) and, for every band, the box of the cell and that
        of the cutout in the full image (`inner_box`, `outer_box`), as
        `(y0, y1, x0, x1)`.

        Parameters
        ----------
        index
            The position of the tile in `cell_ids`.
        Tile
            The tile class to instantiate, `BaseTile` or a subclass.
        input_dict
            The full-image arrays as `input_dict[band][name]`. The
            arrays of a band must share the WCS of that band.
        margin_pixels
            The margin of the cutout in pixels. If None, the margin of
            the tiling is used.

        Returns
        -------
        BaseTile
            The tile, with `data2D[band][name]` and `reg[band][name]`
            filled.

        Raises
        ------
        ValueError
            If the tiles have not been made.
        """
        bands = list(input_dict.keys())

        tile = Tile(
            shape=(self.cell_size_sky, self.cell_size_sky),
            overlap=self.margin_sky,
            bands=bands,
            index=index,
            cell_id=int(self.cell_ids[index]) if self.cell_ids is not None else None
        )

        for band in bands:
            inner, outer = self.cell_box(index, band, margin_pixels)

            tile.inner_box[band] = inner
            tile.outer_box[band] = outer

            y0, y1, x0, x1 = outer

            wcs = self._cutout_wcs(band, outer)

            for name, data in input_dict[band].items():
                tile.add_data(band, name, data[y0:y1, x0:x1], wcs)

        return tile

    def get_box_data(
            self,
            box: Tuple[int, int, int, int],
            Tile: BaseTile,
            input_dict: Dict[str, Dict[str, npt.ArrayLike]],
        ) -> BaseTile:
        """
        Extract the data of a pixel box that is not a cell.

        The work of a cell sometimes needs a region that is not its
        own cutout: a source larger than the cutout, which is detected
        again on a box that contains it, or a piece of an array that
        is computed on request. This method returns such a region as
        a tile, so that it is handled like the tile of a cell. The
        same pixel box is cut out of every array, so the bands of
        `input_dict` must share the pixel grid.

        The tile has no cell: its `index` and `cell_id` are None, its
        overlap is 0 and `inner_box` and `outer_box` are both the box,
        clipped to the image.

        Parameters
        ----------
        box
            The box `(y0, y1, x0, x1)` in full-image pixels, with
            exclusive upper limits.
        Tile
            The tile class to instantiate, `BaseTile` or a subclass.
        input_dict
            The full-image arrays as `input_dict[band][name]`.

        Returns
        -------
        BaseTile
            The tile, with `data2D[band][name]` and `reg[band][name]`
            filled.
        """
        bands = list(input_dict.keys())

        box = clip_box(tuple(int(v) for v in box), self._image_shape(bands[0]))

        y0, y1, x0, x1 = box

        scale = self._pixel_scale(bands[0])

        tile = Tile(
            shape=((y1 - y0) * scale, (x1 - x0) * scale),
            overlap=0.0,
            bands=bands,
            index=None
        )

        for band in bands:
            tile.inner_box[band] = box
            tile.outer_box[band] = box

            wcs = self._cutout_wcs(band, box)

            for name, data in input_dict[band].items():
                tile.add_data(band, name, data[y0:y1, x0:x1], wcs)

        return tile

    def tile_to_mosaic(
            self,
            tile: BaseTile,
            band: str,
            output_dict: Dict[str, Dict[str, npt.ArrayLike]],
        ) -> None:
        """
        Write the arrays of a tile into full-image arrays.

        For every key of `output_dict[band]`, the part of the tile
        array that corresponds to the bounding box of the cell is
        copied into the full-image array; the margin is discarded.
        The boxes of neighbouring cells overlap, so some pixels are
        written by more than one tile: this is harmless only if the
        tiles hold the same values there, as is the case for an array
        smoothed with a margin at least as wide as the kernel. The
        results of the tiles are never combined: what cannot be
        written this way (the segments of the sources) is assigned to
        one cell instead, see `detect_in_cells`.

        Parameters
        ----------
        tile
            The tile, as returned by `get_tile_data`.
        band
            The band to write.
        output_dict
            The full-image arrays, as `output_dict[band][key]`. They
            are modified in place.
        """
        iy0, iy1, ix0, ix1 = tile.inner_box[band]
        oy0, _, ox0, _ = tile.outer_box[band]

        for key in output_dict[band].keys():
            small = tile.data2D[band][key]

            output_dict[band][key][iy0:iy1, ix0:ix1] = small[iy0 - oy0:iy1 - oy0, ix0 - ox0:ix1 - ox0]

    def plot_tiles(self, figsize: Tuple[int, int] = (10, 10)):
        """
        Plot the footprints of the bands and of the cells.

        Parameters
        ----------
        figsize
            The size of the figure in inches.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        ax : matplotlib.axes.Axes
            The axes, in (RA, Dec) degrees with RA increasing to the
            left.
        """
        import matplotlib.pyplot as plt
        from shapely.plotting import plot_polygon

        fig, ax = plt.subplots(figsize=figsize)

        for i, band in enumerate(self.bands):
            footprint = sh.Polygon(self.wcs_dict[band].calc_footprint())
            plot_polygon(footprint, ax=ax, add_points=False, facecolor='none', edgecolor=f'C{i}', lw=2, label=band)

        for polygon in self.polygons:
            plot_polygon(polygon, ax=ax, add_points=False, facecolor='none', edgecolor='k', lw=0.5)

        ax.invert_xaxis()
        ax.set_xlabel('RA [deg]')
        ax.set_ylabel('Dec [deg]')
        ax.legend()

        return fig, ax

    def load_tile(
            self,
            tiling_table: pd.DataFrame,
            index: int,
            loader: Callable[[str, Dict[str, Union[str, int, Tuple[int, int]]]], BaseTile]
        ):
        """
        Load a stored tile through a user-provided loader.

        The rows of `tiling_table` whose column `index` equals `index`
        are converted to a dictionary and passed to `loader` together
        with the file name `"<index>.pkl"`.

        Parameters
        ----------
        tiling_table
            The table with the properties of the tiles.
        index
            The index of the tile to load.
        loader
            The function `loader(filename, tile_properties)` that
            returns the tile.

        Returns
        -------
        BaseTile
            The object returned by `loader`.
        """
        tile_properties = tiling_table.loc[tiling_table["index"] == index].to_dict()

        return loader(f"{index}.pkl", tile_properties)

    def save(self, filename: str) -> None:
        """
        Pickle the tiling to `filename + ".pkl"`.

        Parameters
        ----------
        filename
            The output path without the `.pkl` extension.
        """
        with open(path.join(filename + '.pkl'), 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, filename: str):
        """
        Load a tiling pickled with `save`.

        Parameters
        ----------
        filename
            The path of the file without the `.pkl` extension.

        Returns
        -------
        Tiling
            The unpickled object.
        """
        with open(path.join(filename + '.pkl'), 'rb') as f:
            return pickle.load(f)


def guess_order(
        area_target: Quantity,
        wcs: Optional[WCS] = None,
        shape: Optional[Tuple[int, int]] = None,
        max_order: int = 29,
    ) -> Dict[str, Union[int, float, Quantity]]:
    """
    Find the HEALPix order whose cells match a target tile area.

    The cells of order `k` all have the same area,
    `4 pi / (12 * 4^k)` steradians, so the area of a tile cannot be
    tuned continuously: each order divides it by four. The order
    returned is the one whose cell area is closest to `area_target`
    in logarithm, so the area is within a factor of two of the
    target.

    Parameters
    ----------
    area_target
        The desired tile area, as an angular area quantity.
    wcs
        The WCS of the full image. If given together with `shape`,
        the number of cells needed to cover the image is estimated.
    shape
        The shape `(n_y, n_x)` of the full image.
    max_order
        The largest order considered.

    Returns
    -------
    dict
        The chosen layout: `order`, `side` (the square root of the
        cell area, in arcmin), `A` (the cell area in arcmin^2),
        `area_err` (the logarithmic distance of the area from the
        target) and, if `wcs` and `shape` are given, `N` (the area of
        the image over that of a cell, rounded up; the number of
        tiles made by `Tiling.make_tiles` is somewhat larger, since
        the cells cut by the border of the image are tiles too).
    """
    target = area_target.to_value(u.arcmin**2)

    orders = np.arange(0, max_order + 1)
    areas = (4 * np.pi * u.sr).to_value(u.arcmin**2) / (12.0 * 4.0**orders)

    errors = np.abs(np.log(areas / target))
    best_index = int(np.argmin(errors))

    best = {
        'order': int(orders[best_index]),
        'side': np.sqrt(areas[best_index]) * u.arcmin,
        'A': areas[best_index] * u.arcmin**2,
        'area_err': float(errors[best_index]),
    }

    if wcs is not None and shape is not None:
        scales = [scale.to_value(u.arcmin) for scale in wcs.proj_plane_pixel_scales()]
        image_area = shape[0] * shape[1] * scales[0] * scales[1]

        best['N'] = int(np.ceil(image_area / areas[best_index]))

    return best
