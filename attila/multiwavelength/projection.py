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
  container, returning a container on the target grid;
- `compute_sky_frames` and `compute_edge_distances`: the parts of
  the work that depend only on the source, computed once, stored in
  the source and reused by every later projection.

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
from scipy import ndimage

from attila.tiling.sources import Source, Sources


# Side, in target pixels, of the blocks processed with one affine map.
_BLOCK = 256

# Margin, in source pixels, around the box of a source in its map of
# edge distances (`compute_edge_distances`).
_EDGE_PAD = 8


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


SkyFrame = namedtuple('SkyFrame', ['ra', 'dec', 'affine', 'residual'])
SkyFrame.__doc__ = """
The local map from the pixels of a source to the sky.

It depends only on the source and on the grid it was detected on, so
it is computed once (`compute_sky_frames`), stored in the attribute
`sky_frame` of the source, and reused by every projection.

Attributes
----------
ra, dec : float
    The anchor: the sky position of the centre of the bounding box,
    in degrees. The tangent plane is taken there.
affine : numpy.ndarray
    The matrix, shape `(2, 3)`, that maps the pixel `(x, y, 1)` of
    the source grid, before any `AstrometricPatch`, to the gnomonic
    coordinates `(xi, eta)` about the anchor, in arcsec.
residual : float
    The largest departure of the affine map from the WCS over the
    bounding box, in pixels of the source grid.
"""


def _gnomonic(ra, dec, ra0, dec0):
    """
    Project sky positions onto the tangent plane at an anchor.

    Parameters
    ----------
    ra, dec : numpy.ndarray
        The positions, in degrees.
    ra0, dec0 : numpy.ndarray
        The anchors, in degrees, broadcast against `ra` and `dec`.

    Returns
    -------
    tuple of numpy.ndarray
        The gnomonic coordinates `(xi, eta)` in arcsec, `xi` towards
        increasing right ascension.
    """
    ra, dec, ra0, dec0 = (np.deg2rad(np.asarray(v, dtype=float)) for v in (ra, dec, ra0, dec0))

    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)

    xi = np.cos(dec) * np.sin(ra - ra0) / cos_c
    eta = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cos_c

    return np.rad2deg(xi) * 3600.0, np.rad2deg(eta) * 3600.0


def _gnomonic_inverse(xi, eta, ra0, dec0):
    """
    Return the sky positions of points of the tangent plane.

    Parameters
    ----------
    xi, eta : numpy.ndarray
        The gnomonic coordinates in arcsec.
    ra0, dec0 : numpy.ndarray
        The anchors, in degrees, broadcast against `xi` and `eta`.

    Returns
    -------
    tuple of numpy.ndarray
        The positions `(ra, dec)` in degrees.
    """
    xi = np.deg2rad(np.asarray(xi, dtype=float) / 3600.0)
    eta = np.deg2rad(np.asarray(eta, dtype=float) / 3600.0)
    ra0 = np.deg2rad(np.asarray(ra0, dtype=float))
    dec0 = np.deg2rad(np.asarray(dec0, dtype=float))

    denominator = np.cos(dec0) - eta * np.sin(dec0)

    ra = ra0 + np.arctan2(xi, denominator)
    dec = np.arctan2(np.sin(dec0) + eta * np.cos(dec0), np.hypot(xi, denominator))

    return np.rad2deg(ra) % 360.0, np.rad2deg(dec)


def _lattice(boxes, n=3):
    """
    Return an `n x n` lattice spanning every box from edge to edge.

    Parameters
    ----------
    boxes : numpy.ndarray
        The boxes `(y0, y1, x0, x1)`, shape `(N, 4)`.
    n : int
        The number of points per side.

    Returns
    -------
    tuple of numpy.ndarray
        The coordinates `(x, y)` of the points, shape `(N, n * n)`.
    """
    t = np.linspace(0.0, 1.0, n)

    x = boxes[:, 2:3] - 0.5 + (boxes[:, 3:4] - boxes[:, 2:3]) * t[None, :]
    y = boxes[:, 0:1] - 0.5 + (boxes[:, 1:2] - boxes[:, 0:1]) * t[None, :]

    grid_x = np.repeat(x[:, None, :], n, axis=1).reshape(len(boxes), n * n)
    grid_y = np.repeat(y[:, :, None], n, axis=2).reshape(len(boxes), n * n)

    return grid_x, grid_y


def _batched_affine(x, y, u, v):
    """
    Fit one affine map per row, `(u, v) = A (x, y, 1)`.

    The coordinates are centred on the mean of every row before the
    fit, for a well-conditioned system.

    Parameters
    ----------
    x, y : numpy.ndarray
        The starting points, shape `(N, P)` with `P >= 3`.
    u, v : numpy.ndarray
        The arrival points, shape `(N, P)`.

    Returns
    -------
    affine : numpy.ndarray
        The maps, shape `(N, 2, 3)`.
    residual : numpy.ndarray
        For every row, the largest distance between the fitted and the
        given arrival points, in their units, shape `(N,)`.
    """
    x_mean = x.mean(axis=1, keepdims=True)
    y_mean = y.mean(axis=1, keepdims=True)

    design = np.stack([x - x_mean, y - y_mean, np.ones_like(x)], axis=2)

    normal = np.einsum('npi,npj->nij', design, design)
    coeff_u = np.linalg.solve(normal, np.einsum('npi,np->ni', design, u)[..., None])[..., 0]
    coeff_v = np.linalg.solve(normal, np.einsum('npi,np->ni', design, v)[..., None])[..., 0]

    fit_u = np.einsum('ni,npi->np', coeff_u, design)
    fit_v = np.einsum('ni,npi->np', coeff_v, design)

    residual = np.max(np.hypot(fit_u - u, fit_v - v), axis=1)

    # Back to uncentred coordinates.
    affine = np.stack([coeff_u, coeff_v], axis=1)
    affine[:, :, 2] -= affine[:, :, 0] * x_mean[:, 0, None] + affine[:, :, 1] * y_mean[:, 0, None]

    return affine, residual


def _homogeneous(affine):
    """Return the 3 x 3 matrices of 2 x 3 affine maps (last axes)."""
    bottom = np.zeros(affine.shape[:-2] + (1, 3))
    bottom[..., 0, 2] = 1.0

    return np.concatenate([affine, bottom], axis=-2)


def _source_boxes(sources):
    """Return the boxes `(y0, y1, x0, x1)` of the sources, shape `(N, 4)`."""
    return np.array([(s.bbox.iymin, s.bbox.iymax, s.bbox.ixmin, s.bbox.ixmax) for s in sources],
                    dtype=float).reshape(len(sources), 4)


def compute_sky_frames(sources: Sources, force: bool = False) -> int:
    """
    Compute the sky frame of every source that does not have one.

    The sky frame (`SkyFrame`) is the local affine map from the pixels
    of a source to the tangent plane at the centre of its box, fitted
    on a 3 x 3 lattice that spans the box. It does not depend on the
    grid the source is later projected onto, so it is computed once
    and stored in the attribute `sky_frame` of the source; the
    attribute is kept by slices of the container and by pickling.
    `project_sources` calls this function itself; calling it right
    after the detection moves the cost there.

    All the sources are done together, with one call to the WCS.

    Parameters
    ----------
    sources
        The catalogue. Its `wcs` describes the grid of the boxes.
    force
        If `True` the frames are computed again for every source.

    Returns
    -------
    int
        The number of frames computed.
    """
    todo = [source for source in sources.sources
            if force or getattr(source, 'sky_frame', None) is None]

    # A box without pixels has no frame; its projection is empty.
    todo = [source for source in todo
            if source.bbox.iymax > source.bbox.iymin and source.bbox.ixmax > source.bbox.ixmin]

    if not todo:
        return 0

    boxes = _source_boxes(todo)

    grid_x, grid_y = _lattice(boxes)
    centre_x = (boxes[:, 2] + boxes[:, 3] - 1) / 2.0
    centre_y = (boxes[:, 0] + boxes[:, 1] - 1) / 2.0

    n, p = grid_x.shape

    ra, dec = sources.wcs.all_pix2world(
        np.concatenate([centre_x, grid_x.ravel()]),
        np.concatenate([centre_y, grid_y.ravel()]),
        0
    )

    ra0, dec0 = ra[:n], dec[:n]
    xi, eta = _gnomonic(ra[n:].reshape(n, p), dec[n:].reshape(n, p), ra0[:, None], dec0[:, None])

    affine, residual = _batched_affine(grid_x, grid_y, xi, eta)

    # Residual in pixels of the source grid.
    scale = np.sqrt(np.abs(np.linalg.det(affine[:, :, :2])))
    residual = residual / scale

    for k, source in enumerate(todo):
        source.sky_frame = SkyFrame(float(ra0[k]), float(dec0[k]), affine[k], float(residual[k]))

    return len(todo)


def edge_distance_map(segment: npt.ArrayLike, pad: int = _EDGE_PAD) -> np.ndarray:
    """
    Return the distance of every pixel to the edge of a footprint.

    The footprint is padded with `pad` empty pixels on every side.
    Every pixel of the padded box receives the distance, in pixels,
    from its centre to the centre of the nearest pixel of the other
    kind: for a pixel of the footprint, the nearest pixel outside it;
    for a pixel outside, the nearest pixel of the footprint. The
    distances are rounded down and clipped at 255, so they fit in one
    byte per pixel, and are therefore never larger than the true ones.

    Parameters
    ----------
    segment
        The footprint, a 2D array; non-zero values belong to it.
    pad
        The number of empty pixels added on every side.

    Returns
    -------
    numpy.ndarray
        The distances, uint8, shape `segment.shape + 2 * pad`. A
        footprint without pixels gives 255 everywhere.
    """
    padded = np.pad(np.asarray(segment) != 0, pad)

    if not padded.any():
        return np.full(padded.shape, 255, dtype=np.uint8)

    inside = ndimage.distance_transform_edt(padded)
    outside = ndimage.distance_transform_edt(~padded)

    distance = np.where(padded, inside, outside)

    return np.minimum(np.floor(distance), 255).astype(np.uint8)


def compute_edge_distances(sources: Sources, pad: int = _EDGE_PAD, force: bool = False,
                           method: str = 'image', tile: int = 4096) -> int:
    """
    Compute the edge-distance map of every source that has none.

    The map depends only on the footprint, so it is computed once and
    stored in the attributes `edge_distance` and `edge_pad` of the
    source, and reused by every projection: it lets a projection
    sample only the target pixels near the edge of the footprint (see
    `project_segment`). It takes one byte per pixel of the padded box,
    as much as the footprint.

    A projection only needs the map never to exceed the true distance
    to the edge: a pixel is spared the sampling when its distance is
    larger than a margin, so a smaller value only means one more
    pixel sampled, and the coverage is the same. Two methods:

    - `'segment'`: `edge_distance_map` of every footprint, the
      Euclidean distance to the nearest pixel of the other kind.
    - `'image'` (default): all the footprints are painted on one
      label map of the catalogue and one distance transform is taken,
      by tiles: every pixel gets the chessboard distance to the
      nearest pixel that has a 4-neighbour of another label, and each
      source cuts its box from it. That is never larger than its
      distance to the nearest pixel of the other kind, and at most
      about 1.4 times smaller, so a few more pixels along the edges
      are sampled; for many sources it is several times faster than
      one transform per footprint. A footprint that overlaps one
      painted before it gets its own `edge_distance_map`.

    Parameters
    ----------
    sources
        The catalogue.
    pad
        The margin of the maps, in source pixels.
    force
        If `True` the maps are computed again for every source.
    method
        `'image'` or `'segment'`.
    tile
        Side of the tiles of the `'image'` method.

    Returns
    -------
    int
        The number of maps computed.
    """
    todo = [source for source in sources.sources
            if force or getattr(source, 'edge_distance', None) is None]

    if method == 'segment':
        for source in todo:
            source.edge_distance = edge_distance_map(source.segment, pad)
            source.edge_pad = int(pad)
        return len(todo)

    if method != 'image':
        raise ValueError(f"method must be 'image' or 'segment', not {method!r}")

    empty = [source for source in todo if source.segment is None or not np.any(source.segment)]
    for source in empty:
        source.edge_distance = edge_distance_map(np.zeros((0, 0)) if source.segment is None else source.segment, pad)
        source.edge_pad = int(pad)
    todo = [source for source in todo if source.segment is not None and np.any(source.segment)]
    if not todo:
        return len(empty)

    # The label map over the padded boxes, plus a margin so that every
    # cut lies inside it.
    y0 = min(source.bbox.iymin for source in todo) - pad - 1
    y1 = max(source.bbox.iymax for source in todo) + pad + 1
    x0 = min(source.bbox.ixmin for source in todo) - pad - 1
    x1 = max(source.bbox.ixmax for source in todo) + pad + 1

    labels = np.zeros((y1 - y0, x1 - x0), dtype=np.int32)
    painted, overlapping = [], []
    for source in todo:
        b = source.bbox
        view = labels[b.iymin - y0:b.iymax - y0, b.ixmin - x0:b.ixmax - x0]
        segment = np.asarray(source.segment, dtype=bool)
        if np.any(view[segment]):
            overlapping.append(source)
            continue
        painted.append(source)
        view[segment] = len(painted)

    # Pixels next to a pixel of another label, on both sides.
    border = np.zeros(labels.shape, dtype=bool)
    step = labels[1:] != labels[:-1]
    border[1:] |= step
    border[:-1] |= step
    step = labels[:, 1:] != labels[:, :-1]
    border[:, 1:] |= step
    border[:, :-1] |= step
    del labels, step

    # Chessboard distance to the border, clipped at 255, by tiles with
    # a margin of 255 (a farther border pixel cannot change the
    # clipped value).
    distance = np.empty(border.shape, dtype=np.uint8)
    margin = 255
    ny, nx = border.shape
    for ty in range(0, ny, tile):
        for tx in range(0, nx, tile):
            ey, ex = min(ty + tile, ny), min(tx + tile, nx)
            my0, mx0 = max(ty - margin, 0), max(tx - margin, 0)
            my1, mx1 = min(ey + margin, ny), min(ex + margin, nx)
            region = ~border[my0:my1, mx0:mx1]
            if region.all():
                distance[ty:ey, tx:ex] = 255
                continue
            d = ndimage.distance_transform_cdt(region, metric='chessboard')
            distance[ty:ey, tx:ex] = np.minimum(d[ty - my0:ey - my0, tx - mx0:ex - mx0], 255)
    del border

    for source in painted:
        b = source.bbox
        source.edge_distance = distance[b.iymin - pad - y0:b.iymax + pad - y0,
                                        b.ixmin - pad - x0:b.ixmax + pad - x0].copy()
        source.edge_pad = int(pad)
    for source in overlapping:
        source.edge_distance = edge_distance_map(source.segment, pad)
        source.edge_pad = int(pad)

    return len(todo) + len(empty)


def _sample_coverage(segment, box, target_box, s, block_map, edge=None):
    """
    Sample the coverage of a footprint on a box of the target grid.

    Without `edge`, every target pixel is sampled with `s x s` points.
    With `edge`, the centre of every target pixel is mapped first. A
    pixel whose centre lies, on the source grid, farther from the edge
    of the footprint than the reach of its samples plus the rounding
    to source pixels has all its samples on the same side: its
    coverage is 1 (inside) or 0 (outside) and it is not sampled. Only
    the other pixels, along the edge, are sampled. The result is the
    same as without `edge`.

    Parameters
    ----------
    segment : numpy.ndarray
        The boolean footprint on `box`.
    box : tuple of int
        The box `(y0, y1, x0, x1)` of the footprint on the source grid.
    target_box : tuple of int
        The box of the target grid to sample.
    s : int
        The number of samples per side of a target pixel.
    block_map : callable
        `block_map(block, x, y)` returns the source coordinates of the
        points `(x, y)` of a block `(y0, y1, x0, x1)` of target pixels,
        and `True` if the full WCS was used.
    edge : tuple, optional
        `(distance, pad, reach)`: the map of `edge_distance_map` with
        its margin, and the largest distance, in source pixels,
        between the centre of a target pixel and one of its samples.

    Returns
    -------
    coverage : numpy.ndarray
        The coverage on `target_box`.
    exact_blocks : int
        The number of blocks mapped through the full WCS.
    """
    y0, y1, x0, x1 = box
    ty0, ty1, tx0, tx1 = target_box

    offsets = (np.arange(s) + 0.5) / s - 0.5

    coverage = np.zeros((ty1 - ty0, tx1 - tx0), dtype=np.float32)
    exact_blocks = 0

    def hits(source_x, source_y):
        """Tell which points fall on a pixel of the footprint."""
        column = np.floor(source_x + 0.5).astype(np.int64) - x0
        row = np.floor(source_y + 0.5).astype(np.int64) - y0

        inside = (column >= 0) & (column < x1 - x0) & (row >= 0) & (row < y1 - y0)

        result = np.zeros(np.shape(source_x), dtype=bool)
        result[inside] = segment[row[inside], column[inside]]

        return result

    if edge is not None:
        distance, pad, reach = edge

        # A sample is within `reach` of the centre of its pixel, and
        # both are rounded to the nearest source pixel, which moves
        # each by at most sqrt(2) / 2: beyond this distance from the
        # edge the samples cannot change side.
        safe = reach + np.sqrt(2.0)

    for by0 in range(ty0, ty1, _BLOCK):
        by1 = min(by0 + _BLOCK, ty1)

        for bx0 in range(tx0, tx1, _BLOCK):
            bx1 = min(bx0 + _BLOCK, tx1)
            block = (by0, by1, bx0, bx1)

            if edge is None:
                sample_x = (np.arange(bx0, bx1)[:, None] + offsets[None, :]).ravel()
                sample_y = (np.arange(by0, by1)[:, None] + offsets[None, :]).ravel()

                grid_x, grid_y = np.meshgrid(sample_x, sample_y)

                source_x, source_y, exact = block_map(block, grid_x, grid_y)
                exact_blocks += int(exact)

                values = hits(source_x, source_y).reshape(by1 - by0, s, bx1 - bx0, s).mean(axis=(1, 3))

            else:
                centre_x, centre_y = np.meshgrid(np.arange(bx0, bx1, dtype=float), np.arange(by0, by1, dtype=float))

                source_x, source_y, exact = block_map(block, centre_x, centre_y)
                exact_blocks += int(exact)

                column = np.floor(source_x + 0.5).astype(np.int64) - x0 + pad
                row = np.floor(source_y + 0.5).astype(np.int64) - y0 + pad

                on_map = (column >= 0) & (column < distance.shape[1]) & (row >= 0) & (row < distance.shape[0])

                # Off the map the centre is at least `pad` pixels from
                # the footprint.
                far = np.full(centre_x.shape, float(pad))
                far[on_map] = distance[row[on_map], column[on_map]]

                centre_in = hits(source_x, source_y)

                values = np.where(centre_in, 1.0, 0.0).astype(np.float32)

                todo = far <= safe

                if todo.any():
                    iy, ix = np.nonzero(todo)

                    point_x = (bx0 + ix)[:, None, None] + offsets[None, None, :]
                    point_y = (by0 + iy)[:, None, None] + offsets[None, :, None]
                    point_x, point_y = np.broadcast_arrays(point_x, point_y)

                    sx, sy, exact = block_map(block, point_x, point_y)
                    exact_blocks += int(exact)

                    values[iy, ix] = hits(sx, sy).reshape(iy.size, s * s).mean(axis=1)

            coverage[by0 - ty0:by1 - ty0, bx0 - tx0:bx1 - tx0] = values

    return coverage, exact_blocks


def _reach(backward_linear):
    """
    Return how far, in source pixels, a sample is from its pixel centre.

    It is the largest image of the half-diagonals of a target pixel
    under the linear part of the target-to-source map.
    """
    corners = np.array([[0.5, 0.5], [0.5, -0.5]])

    return float(np.max(np.hypot(*(backward_linear @ corners.T))))


def _finish(coverage, target_box, threshold, s, exact_blocks):
    """
    Trim the coverage to its non-zero pixels and make the footprint.

    Parameters
    ----------
    coverage : numpy.ndarray
        The coverage on `target_box`.
    target_box : tuple of int
        The box `(y0, y1, x0, x1)` of `coverage`.
    threshold : float
        The threshold of the binary footprint.
    s : int
        The number of samples per side.
    exact_blocks : int
        The number of blocks mapped through the full WCS.

    Returns
    -------
    ProjectedSegment
        The result.
    """
    ty0, _, tx0, _ = target_box

    rows = np.flatnonzero(coverage.any(axis=1)) if coverage.size else np.zeros(0, dtype=int)
    columns = np.flatnonzero(coverage.any(axis=0)) if coverage.size else np.zeros(0, dtype=int)

    if rows.size == 0:
        empty = np.zeros((0, 0), dtype=np.float32)
        return ProjectedSegment(empty, empty.astype(bool), (ty0, ty0, tx0, tx0), s, exact_blocks)

    coverage = coverage[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    box_out = (ty0 + int(rows[0]), ty0 + int(rows[-1]) + 1, tx0 + int(columns[0]), tx0 + int(columns[-1]) + 1)

    footprint = coverage > 0 if threshold <= 0 else coverage >= threshold

    return ProjectedSegment(coverage, footprint, box_out, s, exact_blocks)


def _samples_per_side(backward_linear, oversampling):
    """Return `s` from the linear part of the target-to-source map."""
    ratio = np.sqrt(abs(np.linalg.det(backward_linear)))

    return max(1, int(np.ceil(max(float(oversampling), 1.0) * ratio)))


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

    return _box_of_points(tx, ty, 1, shape)


def _box_of_points(tx, ty, margin, shape=None):
    """
    Return the box of the target pixels that a set of points spans.

    Parameters
    ----------
    tx, ty : numpy.ndarray
        The points on the target grid.
    margin : int
        The number of pixels added on every side.
    shape : tuple of int, optional
        The shape `(n_y, n_x)` of the target image, to clip the box.

    Returns
    -------
    tuple of int
        The box `(y0, y1, x0, x1)`.
    """
    tx0 = int(np.floor(np.min(tx) + 0.5)) - margin
    tx1 = int(np.ceil(np.max(tx) - 0.5)) + 1 + margin
    ty0 = int(np.floor(np.min(ty) + 0.5)) - margin
    ty1 = int(np.ceil(np.max(ty) - 0.5)) + 1 + margin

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
        edge_distance: Optional[npt.ArrayLike] = None,
        edge_pad: int = _EDGE_PAD,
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
    of the block are mapped through the full WCS. The fit made on the
    whole box to choose `s` is reused when the box is a single block.

    Only the target pixels near the edge of the footprint are
    sampled: the others are wholly inside or outside it, which the
    map of distances to the edge (`edge_distance_map`) tells from
    their centre alone. The result is the same as sampling them all.

    For many sources at once, `project_sources` is faster: it fits
    the maps of all the sources together.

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
    edge_distance
        The map of `edge_distance_map` for `segment`, if already
        computed; otherwise it is computed here.
    edge_pad
        The margin of `edge_distance`, in source pixels.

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

    target_box = _target_box((y0, y1, x0, x1), grid_map, target_shape)
    ty0, ty1, tx0, tx1 = target_box

    if ty1 <= ty0 or tx1 <= tx0:
        return _finish(np.zeros((0, 0), dtype=np.float32), target_box, threshold, 1, 0)

    whole_affine, whole_residual = grid_map.local_affine(target_box, 'backward')

    s = _samples_per_side(whole_affine[:, :2], oversampling)

    def block_map(block, grid_x, grid_y):
        """Map the samples of a block to the source grid."""
        if block == target_box:
            affine, residual = whole_affine, whole_residual
        else:
            affine, residual = grid_map.local_affine(block, 'backward')

        if residual <= grid_map.tolerance:
            return (affine[0, 0] * grid_x + affine[0, 1] * grid_y + affine[0, 2],
                    affine[1, 0] * grid_x + affine[1, 1] * grid_y + affine[1, 2], False)

        source_x, source_y = grid_map.backward(grid_x, grid_y)

        return source_x, source_y, True

    if edge_distance is None:
        edge_distance = edge_distance_map(segment, edge_pad)

    edge = (np.asarray(edge_distance), int(edge_pad), _reach(whole_affine[:, :2]))

    coverage, exact_blocks = _sample_coverage(segment, (y0, y1, x0, x1), target_box, s, block_map, edge)

    return _finish(coverage, target_box, threshold, s, exact_blocks)


def _project_affine(segment, box, forward, threshold, oversampling, target_shape, edge_distance, edge_pad):
    """
    Project a footprint with a map known to be affine over its box.

    Parameters
    ----------
    segment : numpy.ndarray
        The boolean footprint on `box`.
    box : tuple of int
        The box `(y0, y1, x0, x1)` of the footprint on the source grid.
    forward : numpy.ndarray
        The affine map, shape `(2, 3)`, from source to target pixels.
    threshold, oversampling, target_shape, edge_distance, edge_pad
        As in `project_segment`; `edge_distance` is required.

    Returns
    -------
    ProjectedSegment
        The result, with no block mapped through the full WCS.
    """
    y0, y1, x0, x1 = box

    corners_x = np.array([x0 - 0.5, x1 - 0.5, x1 - 0.5, x0 - 0.5])
    corners_y = np.array([y0 - 0.5, y0 - 0.5, y1 - 0.5, y1 - 0.5])

    tx = forward[0, 0] * corners_x + forward[0, 1] * corners_y + forward[0, 2]
    ty = forward[1, 0] * corners_x + forward[1, 1] * corners_y + forward[1, 2]

    target_box = _box_of_points(tx, ty, 0, target_shape)
    ty0, ty1, tx0, tx1 = target_box

    if ty1 <= ty0 or tx1 <= tx0:
        return _finish(np.zeros((0, 0), dtype=np.float32), target_box, threshold, 1, 0)

    backward = np.linalg.inv(_homogeneous(forward))[:2]

    s = _samples_per_side(backward[:, :2], oversampling)

    def block_map(block, grid_x, grid_y):
        """Map the samples of a block with the affine map."""
        return (backward[0, 0] * grid_x + backward[0, 1] * grid_y + backward[0, 2],
                backward[1, 0] * grid_x + backward[1, 1] * grid_y + backward[1, 2], False)

    edge = (edge_distance, int(edge_pad), _reach(backward[:, :2]))

    coverage, _ = _sample_coverage(segment, box, target_box, s, block_map, edge)

    return _finish(coverage, target_box, threshold, s, 0)


def _forward_maps(sources, wcs_to, patch_from, patch_to):
    """
    Fit the source-to-target affine map of every source at once.

    The map of a source is the composition of its sky frame (source
    pixels to tangent plane, corrected by `patch_from`) and of an
    affine map from the tangent plane to the target pixels, fitted
    here on the same 3 x 3 lattice with one call to the target WCS
    for all the sources.

    Parameters
    ----------
    sources : list of Source
        The sources, all with a sky frame.
    wcs_to : astropy.wcs.WCS
        The WCS of the target grid.
    patch_from, patch_to : AstrometricPatch
        The corrections of the two grids.

    Returns
    -------
    forward : numpy.ndarray
        The maps from source to target pixels, shape `(N, 2, 3)`.
    residual : numpy.ndarray
        For every source, the larger of the residual of its sky frame
        and that of the tangent-plane-to-target fit, in pixels.
    """
    boxes = _source_boxes(sources)

    grid_x, grid_y = _lattice(boxes)
    n, p = grid_x.shape

    frames = np.stack([source.sky_frame.affine for source in sources])
    ra0 = np.array([source.sky_frame.ra for source in sources])
    dec0 = np.array([source.sky_frame.dec for source in sources])
    frame_residual = np.array([source.sky_frame.residual for source in sources])

    # Source pixels, corrected, to the tangent plane of every anchor.
    patched_x, patched_y = patch_from.apply(grid_x, grid_y)

    xi = frames[:, 0, 0, None] * patched_x + frames[:, 0, 1, None] * patched_y + frames[:, 0, 2, None]
    eta = frames[:, 1, 0, None] * patched_x + frames[:, 1, 1, None] * patched_y + frames[:, 1, 2, None]

    ra, dec = _gnomonic_inverse(xi, eta, ra0[:, None], dec0[:, None])

    target_x, target_y = wcs_to.all_world2pix(ra.ravel(), dec.ravel(), 0, quiet=True)
    target_x, target_y = patch_to.invert(target_x, target_y)

    tangent_to_target, residual = _batched_affine(xi, eta, target_x.reshape(n, p), target_y.reshape(n, p))

    # Source pixels to tangent plane: the frame after the patch.
    patch = _homogeneous(np.hstack([patch_from.matrix, patch_from.offset[:, None]]))
    pixel_to_tangent = _homogeneous(frames) @ patch

    forward = (_homogeneous(tangent_to_target) @ pixel_to_tangent)[:, :2]

    return forward, np.maximum(residual, frame_residual)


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

    Every source is projected from the grid of `sources` (its
    `header`) onto the grid of `header_to`, as `project_segment`
    does, and a new `Source` is made on the target grid:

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

    How it is computed. The sky frame of every source
    (`compute_sky_frames`) and its map of distances to the edge of
    the footprint (`compute_edge_distances`) are computed on the
    first call and kept in the source, so that later projections,
    onto any grid, reuse them; `Source.drop_det_array` does not
    remove them.
    The map from the tangent plane to the target grid is then fitted
    for all the sources together, with one call to the target WCS,
    and the footprints are sampled with numpy only. A source whose
    map is not affine within `tolerance` over its box (very large
    sources, strong distortion) is projected block by block through
    the full WCS, as by `project_segment`.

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

    patch_from = AstrometricPatch() if patch_from is None else patch_from
    patch_to = AstrometricPatch() if patch_to is None else patch_to

    grid_map = GridMap(sources.wcs, wcs_to, patch_from, patch_to, tolerance)

    full_shape = None
    if header_to is not None and 'NAXIS1' in header_to and 'NAXIS2' in header_to:
        full_shape = (int(header_to['NAXIS2']), int(header_to['NAXIS1']))

    compute_sky_frames(sources)
    compute_edge_distances(sources)

    framed = [k for k, source in enumerate(sources.sources) if getattr(source, 'sky_frame', None) is not None]

    forward = {}

    if framed:
        maps, residual = _forward_maps([sources.sources[k] for k in framed], wcs_to, patch_from, patch_to)

        for k, affine, res in zip(framed, maps, residual):
            if res <= tolerance:
                forward[k] = affine

    projected = []

    for k, source in enumerate(sources.sources):
        box = (source.bbox.iymin, source.bbox.iymax, source.bbox.ixmin, source.bbox.ixmax)
        segment = np.asarray(source.segment) != 0

        if k in forward:
            result = _project_affine(segment, box, forward[k], threshold, oversampling, None,
                                     source.edge_distance, source.edge_pad)
        else:
            result = project_segment(segment, box, grid_map, threshold, oversampling,
                                     edge_distance=source.edge_distance, edge_pad=source.edge_pad)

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
            if k in forward:
                affine = forward[k]
                peak_x = affine[0, 0] * source.peak[1] + affine[0, 1] * source.peak[0] + affine[0, 2]
                peak_y = affine[1, 0] * source.peak[1] + affine[1, 1] * source.peak[0] + affine[1, 2]
            else:
                peak_x, peak_y = grid_map.forward(source.peak[1], source.peak[0])

            new.peak = (int(np.floor(float(peak_y) + 0.5)), int(np.floor(float(peak_x) + 0.5)))

        projected.append(new)

    result = Sources(projected, header_to)
    result.projected_from = sources.header

    return result
