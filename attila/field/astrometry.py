"""
Astrometry of pixel grids: corrections of a grid and maps between grids.

The images of a field are placed on the sky by their WCS. To work
across datasets (the images of two cameras, on two pixel grids) the
grids must agree on the sky, and positions must be moved from one
grid to the other. This module provides:

- `AstrometricPatch`: a small affine correction of the pixel
  coordinates of a grid, fitted on reference stars, which ties the WCS
  of the grid to a reference catalogue (Gaia) without solving the
  astrometry again;
- `GridMap`: the map between the pixel coordinates of two grids,
  through their WCS and patches, and its local affine approximation.

They are used by `attila.tiling.projection`, which moves the
footprints of the sources between grids.

Conventions. Pixel coordinates are 0-based with the pixel centres at
integers, as in `astropy.wcs` with `origin=0`: the pixel `(y, x)`
covers `[x - 0.5, x + 0.5] x [y - 0.5, y + 0.5]`. Boxes are
`(y0, y1, x0, x1)` with exclusive upper limits, as in
`attila.tiling.tilingrid`.
"""
from threading import Lock
from typing import Optional, Tuple

import numpy as np
import numpy.typing as npt

from astropy import units as u
from astropy.wcs import WCS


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
