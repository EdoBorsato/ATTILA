"""
Projection of source footprints between the pixel grids of datasets.

ATTILA runs the image-level steps (detection, deblending,
measurements) on each dataset, the images of one camera on one pixel
grid, on its own pixels. To compare or combine two datasets, the
footprints of the sources are moved from one grid to the other; the
images themselves are not resampled. This module provides:

- `AstrometricPatch`: a small affine correction of the pixel
  coordinates of a grid, fitted on reference stars, which ties the WCS
  of the grid to a reference catalogue (Gaia) without solving the
  astrometry again;
- `GridMap`: the map between the pixel coordinates of two grids,
  through their WCS and patches, and its local affine approximation;
- `project_segment`: the fraction of every pixel of the target grid
  that a footprint of the source grid covers;
- `project_sources`: the same for every source of a `Sources`
  container, returning a container on the target grid.

Conventions. Pixel coordinates are 0-based with the pixel centres at
integers, as in `astropy.wcs` with `origin=0`: the pixel `(y, x)`
covers `[x - 0.5, x + 0.5] x [y - 0.5, y + 0.5]`. Boxes are
`(y0, y1, x0, x1)` with exclusive upper limits, as in
`attila.tiling.healpix`.

How a footprint is projected. The pixels of the target grid are
sampled with `s x s` points each; every point is mapped to the source
grid and reads the source pixel it falls in. The coverage of a target
pixel is the fraction of its points that fall inside the footprint,
an estimate of the fraction of its area inside the footprint, whose
error decreases as `1 / s`. Over a box of a few hundred pixels the map
between two grids is affine to high accuracy, so it is fitted once
per block from a few points mapped through the full WCS, and all the
points of the block are mapped with one matrix product. A block whose
map departs from the affine fit by more than a tolerance is mapped
through the full WCS instead.
"""
from collections import namedtuple
from threading import Lock
from typing import Optional, Tuple

import numpy as np
import numpy.typing as npt

from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS
from photutils.aperture import BoundingBox

from attila.tiling.sources import Source, Sources


# Side, in target pixels, of the blocks processed with one affine map.
_BLOCK = 256


def _pixel_scale_arcsec(wcs):
    """Return the mean pixel scale of a WCS in arcsec."""
    return float(np.mean([scale.to_value(u.arcsec) for scale in wcs.proj_plane_pixel_scales()]))


class AstrometricPatch:
    """
    An affine correction of the pixel coordinates of a grid.

    The WCS of a dataset may be tied to a different reference
    catalogue than that of another dataset (for example 2MASS instead
    of Gaia), which leaves a small systematic offset between them. The
    patch corrects it without solving the astrometry again: a pixel
    position `(x, y)` of the image is first moved to

        (x', y') = M (x, y) + t

    and then converted to the sky with the WCS of the image. `M` is a
    2 x 2 matrix and `t` a shift, both in pixels. The identity patch
    (`M` the unit matrix, `t` zero) leaves the WCS as it is.

    The patch is fitted on stars whose positions are measured on the
    image and known from the reference catalogue (`fit`).

    Attributes
    ----------
    matrix : numpy.ndarray
        The matrix `M`, shape `(2, 2)`, acting on `(x, y)`.
    offset : numpy.ndarray
        The shift `t = (t_x, t_y)` in pixels.
    model : str
        `'none'`, `'shift'` or `'affine'`: how the patch was obtained.
    n_stars : int
        The number of stars used by the fit, 0 if the patch was not
        fitted.
    rms_arcsec : float or None
        The root mean square of the residuals of the stars used, in
        arcsec, None if the patch was not fitted.
    """

    def __init__(self, matrix: Optional[npt.ArrayLike] = None, offset: Optional[npt.ArrayLike] = None) -> None:
        """
        Store the matrix and the shift of the correction.

        Parameters
        ----------
        matrix
            The matrix `M`, shape `(2, 2)`, acting on `(x, y)`. None
            means the unit matrix.
        offset
            The shift `(t_x, t_y)` in pixels. None means no shift.
        """
        self.matrix = np.eye(2) if matrix is None else np.asarray(matrix, dtype=float).reshape(2, 2)
        self.offset = np.zeros(2) if offset is None else np.asarray(offset, dtype=float).reshape(2)

        self.model = 'none'
        self.n_stars = 0
        self.rms_arcsec = None

    @property
    def is_identity(self) -> bool:
        """`True` if the patch does not change any position."""
        return bool(np.array_equal(self.matrix, np.eye(2)) and not self.offset.any())

    def apply(self, x: npt.ArrayLike, y: npt.ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
        """
        Move image pixel positions to the positions read by the WCS.

        Parameters
        ----------
        x, y
            The pixel positions on the image.

        Returns
        -------
        tuple of numpy.ndarray
            The corrected positions `(x', y')`.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        (m00, m01), (m10, m11) = self.matrix

        return m00 * x + m01 * y + self.offset[0], m10 * x + m11 * y + self.offset[1]

    def invert(self, x: npt.ArrayLike, y: npt.ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
        """
        Move positions read by the WCS back to image pixel positions.

        Parameters
        ----------
        x, y
            The corrected positions `(x', y')`.

        Returns
        -------
        tuple of numpy.ndarray
            The pixel positions on the image.
        """
        dx = np.asarray(x, dtype=float) - self.offset[0]
        dy = np.asarray(y, dtype=float) - self.offset[1]

        (i00, i01), (i10, i11) = np.linalg.inv(self.matrix)

        return i00 * dx + i01 * dy, i10 * dx + i11 * dy

    @classmethod
    def fit(
            cls,
            x: npt.ArrayLike,
            y: npt.ArrayLike,
            ra: npt.ArrayLike,
            dec: npt.ArrayLike,
            wcs: WCS,
            model: str = 'shift',
            clip: float = 3.0,
            max_iter: int = 10,
        ) -> "AstrometricPatch":
        """
        Fit the patch that brings the WCS onto reference positions.

        For every star, the reference position (for example from Gaia,
        propagated to the epoch of the image) is converted to pixels
        with the WCS of the image; the patch is the transformation
        that best moves the measured positions onto those pixels, in
        the least-squares sense. Stars whose residual exceeds `clip`
        times the robust scatter of the residuals are rejected, and
        the fit is repeated until the set of stars no longer changes
        or `max_iter` iterations are done.

        Parameters
        ----------
        x, y
            The positions of the stars measured on the image, in
            pixels.
        ra, dec
            The reference positions of the same stars, in degrees.
        wcs
            The WCS of the image.
        model
            `'shift'` fits `t` only, with `M` the unit matrix (needs 1
            star); `'affine'` fits `M` and `t` (needs 3 stars), which
            also corrects a rotation, a scale and a shear.
        clip
            The rejection threshold, in units of the robust scatter of
            the residuals.
        max_iter
            The largest number of fits.

        Returns
        -------
        AstrometricPatch
            The fitted patch, with `model`, `n_stars` and `rms_arcsec`
            set.

        Raises
        ------
        ValueError
            If `model` is unknown, or if there are fewer valid stars
            than the model needs.
        """
        if model not in ('shift', 'affine'):
            raise ValueError("model must be either 'shift' or 'affine'")

        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()

        x_ref, y_ref = wcs.all_world2pix(np.asarray(ra, dtype=float).ravel(), np.asarray(dec, dtype=float).ravel(), 0)

        use = np.isfinite(x) & np.isfinite(y) & np.isfinite(x_ref) & np.isfinite(y_ref)

        needed = 1 if model == 'shift' else 3

        if use.sum() < needed:
            raise ValueError(f"model '{model}' needs at least {needed} valid stars, got {int(use.sum())}")

        patch = cls()

        for _ in range(max_iter):
            if model == 'shift':
                patch.matrix = np.eye(2)
                patch.offset = np.array([np.mean(x_ref[use] - x[use]), np.mean(y_ref[use] - y[use])])
            else:
                design = np.column_stack([x[use], y[use], np.ones(use.sum())])
                coeff_x = np.linalg.lstsq(design, x_ref[use], rcond=None)[0]
                coeff_y = np.linalg.lstsq(design, y_ref[use], rcond=None)[0]

                patch.matrix = np.array([coeff_x[:2], coeff_y[:2]])
                patch.offset = np.array([coeff_x[2], coeff_y[2]])

            x_fit, y_fit = patch.apply(x, y)
            residual = np.hypot(x_fit - x_ref, y_fit - y_ref)

            # Robust scale of the residuals; the floor keeps a perfect
            # fit from rejecting every star.
            scale = max(1.4826 * np.median(residual[use]), 1e-6)

            new_use = use & (residual <= clip * scale)

            if new_use.sum() < needed or np.array_equal(new_use, use):
                break

            use = new_use

        patch.model = model
        patch.n_stars = int(use.sum())
        patch.rms_arcsec = float(np.sqrt(np.mean(residual[use]**2)) * _pixel_scale_arcsec(wcs))

        return patch


class GridMap:
    """
    The map between the pixel coordinates of two grids.

    A pixel position of the source grid is corrected by the patch of
    that grid, converted to the sky with its WCS, converted to the
    target grid with the target WCS and moved back by the patch of the
    target grid (`forward`); `backward` does the opposite. Both use the
    full WCS, including any distortion terms.

    Attributes
    ----------
    wcs_from, wcs_to : astropy.wcs.WCS
        The WCS of the source and of the target grid.
    patch_from, patch_to : AstrometricPatch
        The corrections of the two grids.
    tolerance : float
        The largest departure, in target pixels for the forward map
        and in source pixels for the backward map, accepted from the
        local affine approximation (`local_affine`).
    """

    def __init__(
            self,
            wcs_from: WCS,
            wcs_to: WCS,
            patch_from: Optional[AstrometricPatch] = None,
            patch_to: Optional[AstrometricPatch] = None,
            tolerance: float = 0.01,
        ) -> None:
        """
        Store the two grids, their patches and the tolerance.

        Parameters
        ----------
        wcs_from
            The WCS of the source grid.
        wcs_to
            The WCS of the target grid.
        patch_from
            The correction of the source grid. None means no
            correction.
        patch_to
            The correction of the target grid. None means no
            correction.
        tolerance
            The largest departure from the local affine approximation,
            in pixels.
        """
        self.wcs_from = wcs_from
        self.wcs_to = wcs_to
        self.patch_from = AstrometricPatch() if patch_from is None else patch_from
        self.patch_to = AstrometricPatch() if patch_to is None else patch_to
        self.tolerance = float(tolerance)

        # A WCS object is not safe to call from several threads.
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

    def forward(self, x: npt.ArrayLike, y: npt.ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
        """
        Map pixel positions of the source grid to the target grid.

        Parameters
        ----------
        x, y
            The positions on the source grid.

        Returns
        -------
        tuple of numpy.ndarray
            The positions `(x, y)` on the target grid, with the shape
            of the input.
        """
        shape = np.shape(x)

        xw, yw = self.patch_from.apply(np.ravel(x), np.ravel(y))

        with self._lock:
            ra, dec = self.wcs_from.all_pix2world(xw, yw, 0)
            xt, yt = self.wcs_to.all_world2pix(ra, dec, 0, quiet=True)

        xt, yt = self.patch_to.invert(xt, yt)

        return xt.reshape(shape), yt.reshape(shape)

    def backward(self, x: npt.ArrayLike, y: npt.ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
        """
        Map pixel positions of the target grid to the source grid.

        Parameters
        ----------
        x, y
            The positions on the target grid.

        Returns
        -------
        tuple of numpy.ndarray
            The positions `(x, y)` on the source grid, with the shape
            of the input.
        """
        shape = np.shape(x)

        xw, yw = self.patch_to.apply(np.ravel(x), np.ravel(y))

        with self._lock:
            ra, dec = self.wcs_to.all_pix2world(xw, yw, 0)
            xs, ys = self.wcs_from.all_world2pix(ra, dec, 0, quiet=True)

        xs, ys = self.patch_from.invert(xs, ys)

        return xs.reshape(shape), ys.reshape(shape)

    def local_affine(self, box: Tuple[int, int, int, int], direction: str = 'backward', n: int = 3):
        """
        Fit an affine approximation of the map over a pixel box.

        The map is evaluated with the full WCS on an `n x n` lattice
        that spans the box from edge to edge, and the affine map
        `(x, y) -> A (x, y, 1)` is fitted to it by least squares.

        Parameters
        ----------
        box
            The box `(y0, y1, x0, x1)` on the grid the map starts
            from: the source grid for `'forward'`, the target grid for
            `'backward'`.
        direction
            `'forward'` (source to target) or `'backward'` (target to
            source).
        n
            The number of lattice points per side, at least 2.

        Returns
        -------
        affine : numpy.ndarray
            The matrix `A`, shape `(2, 3)`: the first row gives `x`,
            the second `y`.
        residual : float
            The largest distance, in pixels of the arrival grid,
            between the affine map and the full map on the lattice.
        """
        y0, y1, x0, x1 = box

        xs = np.linspace(x0 - 0.5, x1 - 0.5, n)
        ys = np.linspace(y0 - 0.5, y1 - 0.5, n)

        grid_x, grid_y = np.meshgrid(xs, ys)
        grid_x, grid_y = grid_x.ravel(), grid_y.ravel()

        mapping = self.forward if direction == 'forward' else self.backward
        map_x, map_y = mapping(grid_x, grid_y)

        design = np.column_stack([grid_x, grid_y, np.ones(grid_x.size)])

        affine = np.vstack([
            np.linalg.lstsq(design, map_x, rcond=None)[0],
            np.linalg.lstsq(design, map_y, rcond=None)[0],
        ])

        fit_x, fit_y = affine @ design.T

        residual = float(np.max(np.hypot(fit_x - map_x, fit_y - map_y)))

        return affine, residual


ProjectedSegment = namedtuple('ProjectedSegment', ['coverage', 'footprint', 'box', 'oversampling', 'exact_blocks'])
ProjectedSegment.__doc__ = """
The projection of a footprint onto a target grid.

Attributes
----------
coverage : numpy.ndarray
    The fraction of every target pixel covered by the footprint,
    float32, on `box`.
footprint : numpy.ndarray
    The binary footprint on `box`: `coverage >= threshold`, or
    `coverage > 0` if the threshold is 0.
box : tuple of int
    The box `(y0, y1, x0, x1)` on the target grid, trimmed to the
    pixels with a non-zero coverage. An empty projection has an empty
    box.
oversampling : int
    The number `s` of samples per side of a target pixel.
exact_blocks : int
    The number of blocks mapped through the full WCS because the
    affine approximation was not accurate enough.
"""


def _target_box(box, grid_map, shape=None):
    """
    Return the box of the target grid that a source box falls on.

    The border of the source box is sampled with 9 points per side,
    mapped to the target grid, and the box of the target pixels it
    touches is enlarged by one pixel, which covers the curvature of
    the map between the samples.

    Parameters
    ----------
    box : tuple of int
        The box `(y0, y1, x0, x1)` on the source grid.
    grid_map : GridMap
        The map between the grids.
    shape : tuple of int, optional
        The shape `(n_y, n_x)` of the target image, to clip the box.

    Returns
    -------
    tuple of int
        The box on the target grid.
    """
    y0, y1, x0, x1 = box

    edge_x = np.linspace(x0 - 0.5, x1 - 0.5, 9)
    edge_y = np.linspace(y0 - 0.5, y1 - 0.5, 9)

    xs = np.concatenate([edge_x, edge_x, np.full(9, x0 - 0.5), np.full(9, x1 - 0.5)])
    ys = np.concatenate([np.full(9, y0 - 0.5), np.full(9, y1 - 0.5), edge_y, edge_y])

    tx, ty = grid_map.forward(xs, ys)

    tx0 = int(np.floor(np.min(tx) + 0.5)) - 1
    tx1 = int(np.ceil(np.max(tx) - 0.5)) + 2
    ty0 = int(np.floor(np.min(ty) + 0.5)) - 1
    ty1 = int(np.ceil(np.max(ty) - 0.5)) + 2

    if shape is not None:
        ty0, ty1 = max(ty0, 0), min(ty1, shape[0])
        tx0, tx1 = max(tx0, 0), min(tx1, shape[1])

    return ty0, ty1, tx0, tx1


def project_segment(
        segment: npt.ArrayLike,
        box: Tuple[int, int, int, int],
        grid_map: GridMap,
        threshold: float = 0.5,
        oversampling: float = 2.0,
        target_shape: Optional[Tuple[int, int]] = None,
    ) -> ProjectedSegment:
    """
    Project a footprint of the source grid onto the target grid.

    Every target pixel of the box the footprint falls on is sampled
    with `s x s` points, `s = ceil(oversampling * p_t / p_s)`, where
    `p_t / p_s` is the ratio of the pixel sides of the target and
    source grids measured from the local map; a sample is then at most
    `1 / oversampling` of a source pixel. Every sample is mapped to
    the source grid and reads the source pixel it falls in. The
    coverage of a target pixel is the fraction of its samples that
    fall inside the footprint.

    The work is done in blocks of 256 x 256 target pixels. In each
    block the map is approximated by an affine map fitted on a 3 x 3
    lattice (`GridMap.local_affine`); if the approximation departs
    from the full map by more than `grid_map.tolerance`, the samples
    of the block are mapped through the full WCS.

    Parameters
    ----------
    segment
        The footprint on the source grid, a 2D array on `box`;
        non-zero values belong to the footprint.
    box
        The box `(y0, y1, x0, x1)` of `segment` on the source grid.
    grid_map
        The map from the source to the target grid.
    threshold
        The coverage from which a target pixel belongs to the binary
        footprint: 0.5 means at least half of its area. With 0, any
        overlap is enough.
    oversampling
        The number of samples per source pixel side, at least 1.
        Larger values reduce the error of the coverage, which is of
        order `1 / s`, at a cost proportional to `s^2`.
    target_shape
        The shape `(n_y, n_x)` of the target image. If given, the
        result is clipped to the image.

    Returns
    -------
    ProjectedSegment
        The coverage, the binary footprint and the box on the target
        grid, the number of samples per side and the number of blocks
        mapped through the full WCS.

    Raises
    ------
    ValueError
        If the shape of `segment` does not match `box`.
    """
    segment = np.asarray(segment) != 0

    y0, y1, x0, x1 = (int(v) for v in box)

    if segment.shape != (y1 - y0, x1 - x0):
        raise ValueError(f"segment has shape {segment.shape}, box {box} needs {(y1 - y0, x1 - x0)}")

    ty0, ty1, tx0, tx1 = _target_box((y0, y1, x0, x1), grid_map, target_shape)

    if ty1 <= ty0 or tx1 <= tx0:
        empty = np.zeros((0, 0), dtype=np.float32)
        return ProjectedSegment(empty, empty.astype(bool), (ty0, ty0, tx0, tx0), 1, 0)

    # Samples per side, from the area ratio of the pixels of the two
    # grids at the centre of the box.
    affine, _ = grid_map.local_affine((ty0, ty1, tx0, tx1), 'backward')
    ratio = np.sqrt(abs(np.linalg.det(affine[:, :2])))
    s = max(1, int(np.ceil(max(float(oversampling), 1.0) * ratio)))

    offsets = (np.arange(s) + 0.5) / s - 0.5

    coverage = np.zeros((ty1 - ty0, tx1 - tx0), dtype=np.float32)
    exact_blocks = 0

    for by0 in range(ty0, ty1, _BLOCK):
        by1 = min(by0 + _BLOCK, ty1)

        for bx0 in range(tx0, tx1, _BLOCK):
            bx1 = min(bx0 + _BLOCK, tx1)

            sample_x = (np.arange(bx0, bx1)[:, None] + offsets[None, :]).ravel()
            sample_y = (np.arange(by0, by1)[:, None] + offsets[None, :]).ravel()

            grid_x, grid_y = np.meshgrid(sample_x, sample_y)

            affine, residual = grid_map.local_affine((by0, by1, bx0, bx1), 'backward')

            if residual <= grid_map.tolerance:
                source_x = affine[0, 0] * grid_x + affine[0, 1] * grid_y + affine[0, 2]
                source_y = affine[1, 0] * grid_x + affine[1, 1] * grid_y + affine[1, 2]
            else:
                source_x, source_y = grid_map.backward(grid_x, grid_y)
                exact_blocks += 1

            # Source pixel of every sample, relative to the box.
            column = np.floor(source_x + 0.5).astype(np.int64) - x0
            row = np.floor(source_y + 0.5).astype(np.int64) - y0

            inside = (column >= 0) & (column < x1 - x0) & (row >= 0) & (row < y1 - y0)

            hit = np.zeros(grid_x.shape, dtype=bool)
            hit[inside] = segment[row[inside], column[inside]]

            block = hit.reshape(by1 - by0, s, bx1 - bx0, s).mean(axis=(1, 3))

            coverage[by0 - ty0:by1 - ty0, bx0 - tx0:bx1 - tx0] = block

    # Trim to the pixels the footprint reaches.
    rows = np.flatnonzero(coverage.any(axis=1))
    columns = np.flatnonzero(coverage.any(axis=0))

    if rows.size == 0:
        empty = np.zeros((0, 0), dtype=np.float32)
        return ProjectedSegment(empty, empty.astype(bool), (ty0, ty0, tx0, tx0), s, exact_blocks)

    coverage = coverage[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    box_out = (ty0 + int(rows[0]), ty0 + int(rows[-1]) + 1, tx0 + int(columns[0]), tx0 + int(columns[-1]) + 1)

    footprint = coverage > 0 if threshold <= 0 else coverage >= threshold

    return ProjectedSegment(coverage, footprint, box_out, s, exact_blocks)


def project_sources(
        sources: Sources,
        header_to: fits.Header,
        patch_from: Optional[AstrometricPatch] = None,
        patch_to: Optional[AstrometricPatch] = None,
        threshold: float = 0.5,
        oversampling: float = 2.0,
        tolerance: float = 0.01,
        keep_coverage: bool = True,
    ) -> Sources:
    """
    Project the footprints of a catalogue onto another grid.

    Every source is projected with `project_segment` from the grid of
    `sources` (its `header`) onto the grid of `header_to`, and a new
    `Source` is made on the target grid:

    - `segment`: the binary footprint;
    - `bbox`: the box of the projection on the target grid;
    - `area`: the number of pixels of the binary footprint, which is
      0 when no target pixel reaches the threshold (a source smaller
      than about half a target pixel); such sources are kept, with
      their coverage, so that the two catalogues stay aligned;
    - `label` and `previous_label`: those of the original source;
    - `det_arr`: None, since the detection array belongs to the
      source grid.

    The new sources also carry `coverage` (if `keep_coverage`),
    `coverage_area`, the sum of the coverage in target pixels, and
    `coverage_lost`, the fraction of it that falls outside the target
    image and is cut away. The attributes `cell_id` and `peak` are
    carried over when present, the peak being mapped to the target
    grid.

    Parameters
    ----------
    sources
        The catalogue to project. Its `header` gives the source grid.
    header_to
        The FITS header of the target grid. If it has `NAXIS1` and
        `NAXIS2`, the projections are clipped to the image.
    patch_from
        The astrometric correction of the source grid.
    patch_to
        The astrometric correction of the target grid.
    threshold
        The coverage from which a target pixel belongs to the binary
        footprint, see `project_segment`.
    oversampling
        The number of samples per source pixel side, see
        `project_segment`.
    tolerance
        The largest departure from the local affine map, in pixels,
        see `GridMap`.
    keep_coverage
        If `True` the coverage map is stored in every new source.

    Returns
    -------
    Sources
        The projected catalogue, with `header` set to `header_to` and
        the attribute `projected_from` set to the header of the source
        grid.
    """
    wcs_to = WCS(header_to)

    grid_map = GridMap(sources.wcs, wcs_to, patch_from, patch_to, tolerance)

    full_shape = None
    if header_to is not None and 'NAXIS1' in header_to and 'NAXIS2' in header_to:
        full_shape = (int(header_to['NAXIS2']), int(header_to['NAXIS1']))

    projected = []

    for source in sources:
        box = (source.bbox.iymin, source.bbox.iymax, source.bbox.ixmin, source.bbox.ixmax)

        result = project_segment(source.segment, box, grid_map, threshold, oversampling)

        coverage_area = float(result.coverage.sum())
        coverage, footprint, (ty0, ty1, tx0, tx1) = result.coverage, result.footprint, result.box

        coverage_lost = 0.0

        if full_shape is not None and coverage.size:
            # Clip to the image; a projection that misses the image
            # entirely ends with an empty box on its border.
            cy0 = min(max(ty0, 0), full_shape[0])
            cx0 = min(max(tx0, 0), full_shape[1])
            cy1 = max(min(ty1, full_shape[0]), cy0)
            cx1 = max(min(tx1, full_shape[1]), cx0)

            if cy1 == cy0 or cx1 == cx0:
                cy1, cx1 = cy0, cx0

            coverage = coverage[cy0 - ty0:cy1 - ty0, cx0 - tx0:cx1 - tx0]
            footprint = footprint[cy0 - ty0:cy1 - ty0, cx0 - tx0:cx1 - tx0]

            if coverage_area > 0:
                coverage_lost = 1.0 - float(coverage.sum()) / coverage_area

            ty0, ty1, tx0, tx1 = cy0, cy1, cx0, cx1

        new = Source(
            segment=footprint,
            det_arr=None,
            label=source.label,
            area=int(np.count_nonzero(footprint)),
            bbox=BoundingBox(ixmin=tx0, ixmax=tx1, iymin=ty0, iymax=ty1),
            previous_label=source.previous_label,
        )

        if keep_coverage:
            new.coverage = coverage

        new.coverage_area = coverage_area
        new.coverage_lost = coverage_lost

        if hasattr(source, 'cell_id'):
            new.cell_id = source.cell_id

        if hasattr(source, 'peak'):
            peak_x, peak_y = grid_map.forward(source.peak[1], source.peak[0])
            new.peak = (int(np.floor(float(peak_y) + 0.5)), int(np.floor(float(peak_x) + 0.5)))

        projected.append(new)

    result = Sources(projected, header_to)
    result.projected_from = sources.header

    return result
