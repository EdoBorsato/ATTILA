"""
Point spread functions of the images, and the kernels that match them.

The PSF of a dataset is built empirically from stars, as for the VST
core of Hydra I: postage stamps of point sources, combined by the
iterative effective-PSF algorithm of Anderson & King (2000) as
implemented by `photutils.psf.EPSFBuilder`. To compare datasets the
PSFs are then brought to a common pixel scale and matched: the kernel
`K` that turns a narrow PSF `P_s` into a broader one `P_t`,
`P_s * K = P_t`, is computed in Fourier space with a window that
damps the noisy high frequencies (`photutils.psf.matching`).

`Image.build_psf` (`attila.field.field`) builds the PSF of an image
with `build_epsf` and keeps it in the image, from where it reaches the
cutouts of the sources and the fits; the matching kernels feed the
aperture corrections of `attila.properties.photometry`.

Functions
---------
- `build_epsf`: the effective PSF from star positions in an image.
- `curve_of_growth`: enclosed flux of a PSF or a star, versus radius.
- `psf_fwhm`: the FWHM of a PSF, from a 2D Gaussian fit.
- `psf_profile`: the 1D cut of a PSF used by
  `attila.fitting.profiles` to convolve the Sersic models.
- `resample_psf`: a PSF at another pixel scale, flux conserved.
- `matching_kernel`: the kernel from one PSF to another, same grid.
- `match_psfs`: the kernels from every PSF of a set to the broadest
  one, on a common pixel scale.
- `write_psf`: write a PSF and its profile with the names that
  `attila.fitting.deblend_2D.AP_initialize` reads.

Conventions
-----------
Positions are 0-based `(x, y)` pixel coordinates, pixel centres on
integers. PSFs are 2D arrays with an odd number of pixels per side,
the peak on the central pixel, normalised to a unit sum.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import numpy.typing as npt
from astropy.convolution import convolve_fft
from astropy.io import fits
from astropy.nddata import NDData
from astropy.stats import sigma_clipped_stats
from astropy.table import Table
from photutils.centroids import centroid_2dg, centroid_sources
from photutils.psf import EPSFBuilder, extract_stars
from photutils.psf.matching import SplitCosineBellWindow, create_matching_kernel


def _centre(shape):
    """The central pixel `(x, y)` of an array with odd sides."""
    return (shape[1] - 1) / 2, (shape[0] - 1) / 2


def _odd(n):
    return n if n % 2 else n + 1


def _pad_to(psf, shape):
    """Pad an odd-sided PSF with zeros to a larger odd shape, centred."""
    py = (shape[0] - psf.shape[0]) // 2
    px = (shape[1] - psf.shape[1]) // 2
    return np.pad(psf, ((py, py), (px, px)))


def build_epsf(
        image: npt.ArrayLike,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        size: int = 21,
        oversampling: int = 1,
        maxiters: int = 15,
        recentre: bool = True,
        subtract_background: bool = False,
        smoothing_kernel=None,
        crop: bool = True,
    ) -> Tuple[np.ndarray, Table]:
    """
    Build the effective PSF of an image from the positions of stars.

    Every star is cut out in a stamp of `size x size` pixels. The
    stamps are combined by `photutils.psf.EPSFBuilder`, which fits
    the current PSF to every star, shifts it to a common centre and
    takes the sigma-clipped mean, `maxiters` times.

    The defaults (`size=21`, `oversampling=1`, `maxiters=15`) are
    those used for the PSFs of the VST cutouts of Hydra I
    (`sunrise_core_testing/Hydra/psf_check.ipynb`), except the
    smoothing: that notebook kept the photutils default, `'quartic'`,
    which is meant for oversampled PSFs; at `oversampling=1` it
    broadens the PSF (on Moffat stars of 3 px FWHM: +2.5% FWHM, 6% of
    the peak at worst), so it is off here by default. Photutils
    builds the PSF one pixel larger on every side than the stamps;
    that border is poorly constrained and is cropped by default.

    Parameters
    ----------
    image
        The image, background-subtracted unless `subtract_background`.
    x, y
        The positions of the stars, 0-based pixels of `image`.
    size
        The side of the stamps and of the PSF, in image pixels; odd.
    oversampling
        The oversampling of the PSF with respect to the image.
    maxiters
        The iterations of the builder.
    recentre
        If `True` every position is first refined by a 2D Gaussian
        centroid in a box of `size` pixels; stars whose centroid moves
        by more than 2 pixels (a neighbour, a wrong position) are
        dropped.
    subtract_background
        If `True` the sigma-clipped median of the 2-pixel border of
        every stamp is subtracted from it, for images whose sky is not
        at zero.
    smoothing_kernel
        The smoothing of the PSF at every iteration, passed to
        `EPSFBuilder`: `None`, `'quartic'`, `'quadratic'` or an array.
    crop
        If `True` the PSF is cropped to `size * oversampling` (odd)
        pixels per side; otherwise it keeps the border that photutils
        adds (the notebook's PSFs are 23 pixels for `size=21`).

    Returns
    -------
    psf : numpy.ndarray
        The PSF, `size * oversampling` pixels per side (made odd) with
        `crop`, normalised to a unit sum.
    stars : astropy.table.Table
        One row per input star: `x`, `y` (refined), `used` (whether
        it entered the PSF) and `flux` (fitted by the builder, NaN if
        unused).

    Raises
    ------
    ValueError
        If `size` is even or fewer than 3 stars are usable.
    """
    if size % 2 == 0:
        raise ValueError('size must be odd')

    image = np.asarray(image, dtype=float)
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_1d(np.asarray(y, dtype=float))

    half = size // 2
    usable = (x >= half) & (x < image.shape[1] - half - 1) & (y >= half) & (y < image.shape[0] - half - 1)

    xr, yr = x.copy(), y.copy()
    if recentre and usable.any():
        cx, cy = centroid_sources(np.nan_to_num(image), x[usable], y[usable], box_size=size,
                                  centroid_func=centroid_2dg)
        moved = ~np.isfinite(cx) | ~np.isfinite(cy) | (np.hypot(cx - x[usable], cy - y[usable]) > 2)
        xr[usable], yr[usable] = cx, cy
        usable[np.flatnonzero(usable)[moved]] = False

    data = np.nan_to_num(image)
    if subtract_background:
        data = data.copy()
        border = np.zeros((size, size), bool)
        border[:2], border[-2:], border[:, :2], border[:, -2:] = True, True, True, True
        for i in np.flatnonzero(usable):
            ix, iy = int(round(xr[i])), int(round(yr[i]))
            stamp = data[iy - half:iy + half + 1, ix - half:ix + half + 1]
            _, median, _ = sigma_clipped_stats(stamp[border])
            # Only the stamp is used by the builder: subtracting there
            # is enough (stamps of close stars may overlap; the last
            # one wins, which is harmless for isolated stars).
            data[iy - half:iy + half + 1, ix - half:ix + half + 1] = stamp - median

    if usable.sum() < 3:
        raise ValueError(f'only {usable.sum()} usable stars')

    kept = np.flatnonzero(usable)
    table = Table({'x': xr[kept], 'y': yr[kept], 'id': kept + 1})
    stars = extract_stars(NDData(data), table, size=(size, size))

    builder = EPSFBuilder(oversampling=oversampling, maxiters=maxiters, progress_bar=False,
                          smoothing_kernel=smoothing_kernel)
    epsf, fitted = builder(stars)

    psf = np.asarray(epsf.data, dtype=float)
    if crop:
        side = _odd(size * oversampling)
        dy, dx = (psf.shape[0] - side) // 2, (psf.shape[1] - side) // 2
        if dy > 0 or dx > 0:
            psf = psf[dy:dy + side, dx:dx + side]
    psf = psf / psf.sum()

    flux = np.full(len(x), np.nan)
    used = np.zeros(len(x), bool)
    for star in fitted.all_good_stars:
        used[star.id_label - 1] = True
        flux[star.id_label - 1] = star.flux

    return psf, Table({'x': xr, 'y': yr, 'used': used, 'flux': flux})


def curve_of_growth(
        psf: npt.ArrayLike,
        radii: npt.ArrayLike,
        centre: Optional[Tuple[float, float]] = None,
        normalise: bool = True,
    ) -> np.ndarray:
    """
    Return the flux enclosed within circles of given radii.

    Parameters
    ----------
    psf
        A PSF or the stamp of a star.
    radii
        The radii, in pixels.
    centre
        The centre `(x, y)`; the central pixel by default.
    normalise
        If `True` the result is divided by the flux of the whole array.

    Returns
    -------
    numpy.ndarray
        The enclosed flux at every radius (pixels whose centre is
        within the radius).
    """
    psf = np.asarray(psf, dtype=float)
    cx, cy = _centre(psf.shape) if centre is None else centre

    yy, xx = np.indices(psf.shape)
    r = np.hypot(xx - cx, yy - cy)

    flux = np.array([np.nansum(psf[r <= radius]) for radius in np.atleast_1d(radii)])

    return flux / np.nansum(psf) if normalise else flux


def psf_fwhm(psf: npt.ArrayLike, upsampling: int = 10) -> float:
    """
    Return the FWHM of a PSF, in its pixels, from its area above half maximum.

    The PSF is upsampled by cubic splines, and the area `A` of the
    region above half of its peak gives the FWHM of a circle of the
    same area, `2 sqrt(A / pi)`. Unlike a Gaussian fit, this does not
    depend on the shape of the wings (a Gaussian fit reads a Moffat
    PSF with beta = 3 about 10% broader).

    Parameters
    ----------
    psf
        The PSF.
    upsampling
        The upsampling factor.
    """
    from scipy import ndimage

    psf = np.asarray(psf, dtype=float)
    fine = ndimage.zoom(psf, upsampling, order=3, grid_mode=True, mode='grid-constant')
    area = np.sum(fine >= 0.5 * fine.max()) / upsampling ** 2

    return float(2 * np.sqrt(area / np.pi))


def psf_profile(psf: npt.ArrayLike, n: int = 15) -> np.ndarray:
    """
    Return the 1D cut of a PSF used to convolve the Sersic models.

    The isophotes of the PSF are fitted with `photutils.isophote` at
    fixed centre, with semi-major axes of 0, 1, 2, ... pixels and median
    intensities, as for the VST PSFs. The profile is mirrored about
    the centre: `2 n - 1` samples, odd, with the peak in the middle,
    one pixel apart (`kernel_step=1` in `FitProfile`).

    Parameters
    ----------
    psf
        The PSF, at least `2 n + 1` pixels per side.
    n
        The number of samples from the centre outwards.

    Returns
    -------
    numpy.ndarray
        The profile, not normalised (`FitProfile` normalises it).
    """
    from photutils.isophote import Ellipse, EllipseGeometry

    psf = np.asarray(psf, dtype=float)
    cx, cy = _centre(psf.shape)

    ellipse = Ellipse(image=psf, geometry=EllipseGeometry(cx, cy, 1, 0, 2))
    isophotes = ellipse.fit_image(sma0=min(5, n - 1), minsma=0, maxsma=psf.shape[0] // 2, step=1, linear=True,
                                  fix_center=True, integrmode='median')

    intens = np.asarray(isophotes.intens)[:n]
    if len(intens) < n:
        intens = np.concatenate([intens, np.zeros(n - len(intens))])

    return np.concatenate([intens[::-1], intens[1:]])


def resample_psf(psf: npt.ArrayLike, from_scale: float, to_scale: float, order: int = 3) -> np.ndarray:
    """
    Return a PSF at another pixel scale, flux and centre conserved.

    Parameters
    ----------
    psf
        The PSF, odd-sided, centred.
    from_scale, to_scale
        The pixel scales, in the same units (e.g. arcsec per pixel).
    order
        The order of the spline interpolation.

    Returns
    -------
    numpy.ndarray
        The PSF on the new pixels, odd-sided, centred, unit sum.
    """
    psf = np.asarray(psf, dtype=float)
    if np.isclose(from_scale, to_scale):
        return psf / psf.sum()

    from scipy import ndimage

    side_arcsec = psf.shape[0] * from_scale
    n = _odd(int(np.floor(side_arcsec / to_scale)))

    # Coordinates of the new pixel centres on the old grid.
    c_new = (n - 1) / 2
    c_old = (psf.shape[0] - 1) / 2
    coords = (np.arange(n) - c_new) * to_scale / from_scale + c_old
    yy, xx = np.meshgrid(coords, coords, indexing='ij')

    out = ndimage.map_coordinates(psf, [yy, xx], order=order, mode='constant', cval=0.0)

    return out / out.sum()


def matching_kernel(
        source_psf: npt.ArrayLike,
        target_psf: npt.ArrayLike,
        window=None,
    ) -> np.ndarray:
    """
    Return the kernel that turns `source_psf` into `target_psf`.

    Both PSFs must be on the same pixel grid; they are padded to a
    common odd shape. `source_psf * kernel ~ target_psf`, which holds
    only if the target is broader than the source.

    Parameters
    ----------
    source_psf, target_psf
        The PSFs, odd-sided, centred, same pixel scale.
    window
        A `photutils.psf.matching` window that damps the high
        frequencies; `SplitCosineBellWindow(alpha=0.4, beta=0.5)` by
        default (Gaussians of 3 and 4.5 px FWHM matched to 0.1% of
        the peak).

    Returns
    -------
    numpy.ndarray
        The kernel, unit sum, same shape as the padded PSFs.
    """
    source_psf = np.asarray(source_psf, dtype=float)
    target_psf = np.asarray(target_psf, dtype=float)

    side = _odd(max(source_psf.shape[0], target_psf.shape[0]))
    source_psf = _pad_to(source_psf / source_psf.sum(), (side, side))
    target_psf = _pad_to(target_psf / target_psf.sum(), (side, side))

    if window is None:
        window = SplitCosineBellWindow(alpha=0.4, beta=0.5)

    kernel = create_matching_kernel(source_psf, target_psf, window=window)

    return kernel / kernel.sum()


def match_psfs(
        psfs: Dict[str, Tuple[npt.ArrayLike, float]],
        pixel_scale: float,
        target: Optional[str] = None,
        window=None,
        radius: Optional[float] = None,
    ) -> Dict[str, dict]:
    """
    Match a set of PSFs to the broadest of them, on a common pixel scale.

    Parameters
    ----------
    psfs
        `{band: (psf, pixel_scale)}`, the scales in arcsec per pixel.
    pixel_scale
        The common pixel scale, arcsec per pixel: that of the grid on
        which the images will be compared (e.g. the reference grid of
        a stack).
    target
        The band to match to; by default the one with the largest
        FWHM.
    window
        The window of `matching_kernel`.
    radius
        Every PSF is set to zero beyond this radius, in arcsec, and
        normalised again, so that all of them extend equally far: a
        PSF cut by its square box would otherwise lack wings that
        another one has, which the kernel cannot create. By default,
        the half-side of the smallest PSF.

    Returns
    -------
    dict
        `{band: {'psf', 'kernel', 'matched', 'fwhm_arcsec',
        'residual'}}`: the PSF on the common grid, the kernel to the
        target (a delta function for the target itself), the PSF
        convolved with it, its FWHM, and the largest absolute
        difference between the matched PSF and the target, relative
        to the peak of the target.
    """
    common = {band: resample_psf(psf, scale, pixel_scale) for band, (psf, scale) in psfs.items()}

    if radius is None:
        radius = min((p.shape[0] - 1) / 2 for p in common.values()) * pixel_scale
    for band, psf in common.items():
        yy, xx = np.indices(psf.shape)
        cx, cy = _centre(psf.shape)
        psf = np.where(np.hypot(xx - cx, yy - cy) * pixel_scale <= radius, psf, 0.0)
        common[band] = psf / psf.sum()

    fwhm = {band: psf_fwhm(psf) * pixel_scale for band, psf in common.items()}

    if target is None:
        target = max(fwhm, key=fwhm.get)

    side = _odd(max(p.shape[0] for p in common.values()))
    common = {band: _pad_to(psf, (side, side)) for band, psf in common.items()}
    target_psf = common[target]

    result = {}
    for band, psf in common.items():
        if band == target:
            kernel = np.zeros_like(psf)
            kernel[side // 2, side // 2] = 1.0
        else:
            kernel = matching_kernel(psf, target_psf, window)

        matched = convolve_fft(psf, kernel, normalize_kernel=False, boundary='fill')
        result[band] = {
            'psf': psf,
            'kernel': kernel,
            'matched': matched,
            'fwhm_arcsec': fwhm[band],
            'residual': float(np.max(np.abs(matched - target_psf)) / target_psf.max()),
            'target': target,
        }

    return result


def write_psf(folder, band: str, psf: npt.ArrayLike, oversampling: int = 1, header: Optional[fits.Header] = None) -> Path:
    """
    Write a PSF and its 1D profile as `epsf_<oversampling>_<band>.fits`
    and `epsf_<oversampling>_<band>_profile.npy` in `folder`.

    These are the names that `AP_initialize` (`psf_path=<folder>/epsf_<oversampling>`)
    and the profile fits read.

    Returns
    -------
    pathlib.Path
        The path of the FITS file.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / f'epsf_{oversampling}_{band}.fits'
    fits.writeto(path, np.asarray(psf, dtype=np.float32), header=header, overwrite=True)
    np.save(folder / f'epsf_{oversampling}_{band}_profile.npy', psf_profile(psf))

    return path
