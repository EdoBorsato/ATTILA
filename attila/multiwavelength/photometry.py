"""
Photometry of a footprint across datasets.

A source detected in one dataset (its footprint `S`, a segment) is
measured in another dataset inside the same footprint, projected on
the other grid (`attila.multiwavelength.projection`). Two effects
make the fluxes in `S` not directly comparable:

- **The PSFs differ.** Light of the source falls outside `S` in
  proportion to the PSF of each dataset. The **segment aperture
  correction** of a band `b` towards a reference PSF is

      C_b(S) = F_S(image_b * K_b) / F_S(image_b),

  the flux in `S` of the image convolved with the kernel `K_b` that
  matches its PSF to the reference one (`attila.multiwavelength.psf`),
  over the flux in `S` of the image. `C_b F_b(S)` is the flux that
  band `b` would have in `S` with the reference PSF. It needs only a
  cutout of the image around `S`, padded by the half-size of the
  kernel, and no model of the source; noise largely cancels in the
  ratio. For an unresolved source the same ratio follows from the
  PSFs alone (`psf_aperture_correction`).
- **The pixels differ.** On the target grid the projected footprint
  covers some pixels only in part. `projected_fluxes` weights every
  pixel by its coverage (the fraction of it inside `S`), which
  conserves the area of `S`, rather than summing inside the binary
  footprint.

Functions
---------
- `segment_aperture_correction`, `aperture_corrections`: the
  correction of one source, of a catalogue.
- `psf_aperture_correction`: the same for a point source, from PSFs.
- `projected_fluxes`: coverage-weighted fluxes, errors and flags of
  projected sources on a target image.
- `noise_correlation`: how much the noise of summed pixels exceeds
  the uncorrelated value (resampled images).
"""

from typing import Optional, Tuple

import numpy as np
import numpy.typing as npt
from astropy.convolution import convolve_fft
from astropy.stats import sigma_clipped_stats
from astropy.table import Table


def _cut(image, y0, y1, x0, x1, fill=np.nan):
    """Return `image[y0:y1, x0:x1]`, filled with `fill` outside the image."""
    ny, nx = image.shape
    out = np.full((y1 - y0, x1 - x0), fill, dtype=float)

    sy0, sy1 = max(y0, 0), min(y1, ny)
    sx0, sx1 = max(x0, 0), min(x1, nx)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image[sy0:sy1, sx0:sx1]

    return out


def segment_aperture_correction(
        image: npt.ArrayLike,
        segment: npt.ArrayLike,
        box: Tuple[int, int, int, int],
        kernel: npt.ArrayLike,
        offset: Tuple[int, int] = (0, 0),
    ) -> float:
    """
    Return the segment aperture correction of one source.

    Parameters
    ----------
    image
        The image of the band, on the grid of the segment up to an
        integer shift (`offset`); may be a memory map. It must be
        background-subtracted.
    segment
        The boolean footprint on `box`.
    box
        `(y0, y1, x0, x1)`, upper limits excluded, on the grid of the
        segment.
    kernel
        The matching kernel from the PSF of `image` to the reference
        PSF, on the pixel scale of `image`, odd-sided, unit sum.
    offset
        `(dy, dx)`: the pixel `(y, x)` of the segment grid is the pixel
        `(y + dy, x + dx)` of `image`.

    Returns
    -------
    float
        `F_S(image * kernel) / F_S(image)`; NaN if the flux in the
        segment is not positive or the padded cutout leaves the image
        (`NaN` pixels).
    """
    segment = np.asarray(segment, dtype=bool)
    kernel = np.asarray(kernel, dtype=float)

    y0, y1, x0, x1 = box
    dy, dx = offset
    pad = kernel.shape[0] // 2

    cut = _cut(image, y0 + dy - pad, y1 + dy + pad, x0 + dx - pad, x1 + dx + pad)
    if not np.all(np.isfinite(cut)):
        return np.nan

    inner = (slice(pad, pad + segment.shape[0]), slice(pad, pad + segment.shape[1]))
    before = cut[inner][segment].sum()
    if before <= 0:
        return np.nan

    convolved = convolve_fft(cut, kernel, normalize_kernel=False, boundary='fill', fill_value=0.0)
    after = convolved[inner][segment].sum()

    return float(after / before)


def aperture_corrections(sources, image: npt.ArrayLike, kernel: npt.ArrayLike,
                         offset: Tuple[int, int] = (0, 0)) -> np.ndarray:
    """
    Return the segment aperture correction of every source of a catalogue.

    Parameters
    ----------
    sources : attila.tiling.sources.Sources
        The catalogue, on the grid of `image` up to `offset`.
    image, kernel, offset
        As in `segment_aperture_correction`.

    Returns
    -------
    numpy.ndarray
        One correction per source (NaN where it cannot be computed).
    """
    result = np.full(len(sources), np.nan)

    for i, source in enumerate(sources.sources):
        if source.segment is None or source.segment.size == 0:
            continue
        b = source.bbox
        result[i] = segment_aperture_correction(image, source.segment, (b.iymin, b.iymax, b.ixmin, b.ixmax),
                                                kernel, offset)

    return result


def psf_aperture_correction(
        segment: npt.ArrayLike,
        centre: Tuple[float, float],
        psf: npt.ArrayLike,
        reference_psf: npt.ArrayLike,
    ) -> float:
    """
    Return the segment aperture correction of a point source, from its PSFs.

    It is the fraction of the reference PSF inside the segment over
    that of the PSF of the band, both centred on the source. For an
    unresolved source it equals `segment_aperture_correction`, and
    serves to check it.

    Parameters
    ----------
    segment
        The boolean footprint, on its box.
    centre
        `(x, y)` of the source, in the pixels of the box.
    psf, reference_psf
        The PSF of the band and the reference PSF, on the pixel scale
        of the segment, odd-sided, unit sum.

    Returns
    -------
    float
        The correction.
    """
    from scipy import ndimage

    segment = np.asarray(segment, dtype=bool)

    def inside(p):
        p = np.asarray(p, dtype=float)
        p = p / p.sum()
        half = p.shape[0] // 2

        # Place the PSF on a canvas holding the box, with its centre
        # on the source (sub-pixel shift by spline interpolation).
        canvas = np.zeros((segment.shape[0] + 2 * half + 2, segment.shape[1] + 2 * half + 2))
        cx, cy = centre
        ix, iy = int(np.floor(cx)), int(np.floor(cy))
        canvas[iy + 1:iy + 1 + p.shape[0], ix + 1:ix + 1 + p.shape[1]] = p
        canvas = ndimage.shift(canvas, (cy - iy, cx - ix), order=3, mode='constant')

        region = canvas[half + 1:half + 1 + segment.shape[0], half + 1:half + 1 + segment.shape[1]]
        return region[segment].sum()

    return float(inside(reference_psf) / inside(psf))


def projected_fluxes(
        projected,
        image: npt.ArrayLike,
        background: Optional[npt.ArrayLike] = None,
        rms: Optional[npt.ArrayLike] = None,
        correlation=1.0,
        offset: Tuple[int, int] = (0, 0),
        bad_value: Optional[float] = 0.0,
    ) -> Table:
    """
    Measure projected sources on the image of the target grid.

    Every pixel of the box of a projected source counts with its
    coverage `c` (`projected_sources(..., keep_coverage=True)`), so the
    flux is `sum c (image - background)`. The binary-footprint flux,
    `sum over c >= threshold`, is given too.

    Parameters
    ----------
    projected : attila.tiling.sources.Sources
        The output of `project_sources` (or `Sources.project_to`), with
        `coverage` kept.
    image
        The image of the target grid; may be a memory map.
    background
        A scalar or an image like `image`; `None` for 0.
    rms
        The noise of one pixel: a scalar or an image like `image`;
        `None` gives no errors.
    correlation
        The factor by which the noise of a sum of pixels exceeds the
        uncorrelated value (`noise_correlation`); 1 for independent
        pixels. A scalar, or a callable of the area of the footprint
        in target pixels returning the factor for that area: on real
        images the factor grows with the size of the sum (correlated
        pixels and large-scale sky structure), so a footprint should
        get the value measured at its own size (`noise_correlation`
        with `block` about the square root of the area).
    offset
        `(dy, dx)` from the target grid of `projected` to `image`.
    bad_value
        Pixel value that marks missing data (0 for the VIRCAM image);
        such pixels and NaN are excluded and counted.

    Returns
    -------
    astropy.table.Table
        One row per source: `flux` (coverage-weighted), `flux_err`,
        `flux_binary`, `area_coverage` (sum of `c`, pixels),
        `area_binary` (pixels), `frac_bad` (coverage fraction on
        missing pixels, excluded from the sums), `coverage_lost` (the
        fraction of the footprint outside the target image).
    """
    n = len(projected)
    flux, flux_err, flux_binary = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    area_cov, area_bin, frac_bad = np.zeros(n), np.zeros(n), np.full(n, np.nan)
    lost = np.array([getattr(s, 'coverage_lost', 0.0) for s in projected.sources], dtype=float)

    dy, dx = offset
    scalar_bkg = background is None or np.ndim(background) == 0
    scalar_rms = rms is None or np.ndim(rms) == 0

    for i, source in enumerate(projected.sources):
        coverage = getattr(source, 'coverage', None)
        if coverage is None:
            raise ValueError('the sources have no coverage: project with keep_coverage=True')
        if coverage.size == 0:
            continue

        b = source.bbox
        box = (b.iymin + dy, b.iymax + dy, b.ixmin + dx, b.ixmax + dx)
        data = _cut(image, *box)

        bad = ~np.isfinite(data)
        if bad_value is not None:
            bad |= data == bad_value

        if scalar_bkg:
            data = data - (0.0 if background is None else float(background))
        else:
            data = data - _cut(background, *box, fill=0.0)

        c = np.where(bad, 0.0, coverage)
        total = coverage.sum()

        area_cov[i] = total
        area_bin[i] = source.segment.sum()
        frac_bad[i] = coverage[bad].sum() / total if total > 0 else np.nan

        good = ~bad
        flux[i] = np.sum(c[good] * data[good])
        flux_binary[i] = np.sum(data[good & source.segment])

        if rms is not None:
            if scalar_rms:
                variance = float(rms) ** 2 * np.sum(c ** 2)
            else:
                sigma = _cut(rms, *box, fill=np.nan)
                variance = np.nansum((c * sigma) ** 2)
            factor = correlation(total) if callable(correlation) else correlation
            flux_err[i] = factor * np.sqrt(variance)

    return Table({'flux': flux, 'flux_err': flux_err, 'flux_binary': flux_binary, 'area_coverage': area_cov,
                  'area_binary': area_bin, 'frac_bad': frac_bad, 'coverage_lost': lost})


def noise_correlation(
        image: npt.ArrayLike,
        block: int = 8,
        mask: Optional[npt.ArrayLike] = None,
        sigma: float = 3.0,
        min_good: float = 0.75,
    ) -> float:
    """
    Return how much the noise of a sum of pixels exceeds the uncorrelated value.

    The image is cut into `block x block` squares. The sum of the `n`
    good pixels of each square, divided by `sqrt(n)`, would have the
    scatter of single pixels if the noise were independent; the
    factor is the ratio of the two robust scatters. Resampled or
    median-combined images have correlated noise and give a factor
    above 1; residual large-scale structure of the sky makes it grow
    with `block`. Sources must be masked or rare: the statistics are
    sigma-clipped.

    Parameters
    ----------
    image
        A region of sky.
    block
        The side of the squares; about the size of the apertures of
        interest.
    mask
        `True` for pixels to ignore (sources, missing data).
    sigma
        The clipping threshold.
    min_good
        The squares with a smaller fraction of good pixels are dropped.
        Requiring every pixel to be good leaves no large squares on a
        field with masked sources.

    Returns
    -------
    float
        The factor, to pass as `correlation` to `projected_fluxes`.
    """
    image = np.asarray(image, dtype=float)
    ny, nx = (image.shape[0] // block) * block, (image.shape[1] // block) * block
    image = image[:ny, :nx]

    bad = ~np.isfinite(image)
    if mask is not None:
        bad |= np.asarray(mask, dtype=bool)[:ny, :nx]

    _, _, pixel_sigma = sigma_clipped_stats(image[~bad], sigma=sigma)

    shape = (ny // block, block, nx // block, block)
    sums = np.where(bad, 0.0, image).reshape(shape).sum(axis=(1, 3))
    n_good = (~bad).reshape(shape).sum(axis=(1, 3))
    use = n_good >= min_good * block ** 2
    if not use.any():
        return np.nan

    _, _, block_sigma = sigma_clipped_stats(sums[use] / np.sqrt(n_good[use]), sigma=sigma)

    return float(block_sigma / pixel_sigma)
