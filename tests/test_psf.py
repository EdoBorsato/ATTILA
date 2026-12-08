"""Tests of attila.field.psf on synthetic stars."""

import numpy as np
import pytest
from astropy.convolution import convolve_fft
from astropy.modeling.models import Gaussian2D, Moffat2D

from attila.field.psf import (
    build_epsf,
    curve_of_growth,
    match_psfs,
    matching_kernel,
    psf_fwhm,
    psf_profile,
    resample_psf,
    write_psf,
)


def gaussian_psf(fwhm, side=31):
    sigma = fwhm / 2.3548
    c = (side - 1) / 2
    yy, xx = np.mgrid[:side, :side]
    psf = Gaussian2D(1, c, c, sigma, sigma)(xx, yy)
    return psf / psf.sum()


def star_field(fwhm=3.0, n=40, shape=(600, 600), noise=0.5, seed=0):
    """Moffat stars at sub-pixel positions on Gaussian noise."""
    rng = np.random.default_rng(seed)
    alpha = 3.0
    gamma = fwhm / (2 * np.sqrt(2 ** (1 / alpha) - 1))

    image = rng.normal(0, noise, shape)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    xs = rng.uniform(30, shape[1] - 30, n)
    ys = rng.uniform(30, shape[0] - 30, n)
    for x, y in zip(xs, ys):
        image += Moffat2D(rng.uniform(300, 1000), x, y, gamma, alpha)(xx, yy)

    return image, xs, ys


def test_build_epsf_recovers_the_psf():
    image, xs, ys = star_field(fwhm=3.0)

    # Positions off by up to half a pixel: recentring fixes them.
    rng = np.random.default_rng(1)
    psf, stars = build_epsf(image, xs + rng.uniform(-0.5, 0.5, xs.size), ys + rng.uniform(-0.5, 0.5, ys.size))

    assert psf.shape == (21, 21)
    assert np.isclose(psf.sum(), 1.0)
    assert np.unravel_index(psf.argmax(), psf.shape) == (10, 10)
    assert build_epsf(image, xs, ys, crop=False)[0].shape == (23, 23)
    assert psf_fwhm(psf) == pytest.approx(3.0, rel=0.03)
    assert stars['used'].sum() >= 0.8 * len(xs)
    assert np.allclose(stars['x'][stars['used']], xs[stars['used']], atol=0.1)


def test_build_epsf_background_and_edges():
    image, xs, ys = star_field(fwhm=3.0)

    # A sky level, and two stars too close to the edge.
    xs = np.append(xs, [3.0, 598.0])
    ys = np.append(ys, [300.0, 300.0])
    psf, stars = build_epsf(image + 7.0, xs, ys, subtract_background=True)

    assert not stars['used'][-2:].any()
    assert psf_fwhm(psf) == pytest.approx(3.0, rel=0.03)
    assert abs(psf[0].mean()) < 1e-3 * psf.max()

    with pytest.raises(ValueError):
        build_epsf(image, xs, ys, size=20)


def test_curve_of_growth():
    psf = gaussian_psf(3.0, side=51)
    sigma = 3.0 / 2.3548

    cog = curve_of_growth(psf, [0, sigma * 3, 25])
    assert cog[0] == pytest.approx(psf.max() / psf.sum())
    assert cog[-1] == pytest.approx(1.0, abs=1e-6)
    # Pixel sampling: close to 1 - exp(-4.5) only.
    assert cog[1] == pytest.approx(1 - np.exp(-4.5), abs=0.02)


def test_psf_fwhm():
    assert psf_fwhm(gaussian_psf(3.0, 31)) == pytest.approx(3.0, rel=0.02)
    assert psf_fwhm(gaussian_psf(6.0, 41)) == pytest.approx(6.0, rel=0.01)


def test_psf_profile_shape():
    profile = psf_profile(gaussian_psf(3.0, side=31))

    assert profile.size == 29
    assert profile.argmax() == 14
    assert np.allclose(profile, profile[::-1])


def test_resample_psf():
    psf = gaussian_psf(3.0 * 0.339 / 0.21, side=41)   # 3 px at 0.339" in 0.21" pixels

    out = resample_psf(psf, 0.21, 0.339)

    assert out.shape[0] % 2 == 1
    assert np.isclose(out.sum(), 1.0)
    assert np.unravel_index(out.argmax(), out.shape) == (out.shape[0] // 2,) * 2
    assert psf_fwhm(out) == pytest.approx(3.0, rel=0.03)


def test_matching_kernel_gaussians():
    narrow, broad = gaussian_psf(3.0, 41), gaussian_psf(4.5, 41)

    kernel = matching_kernel(narrow, broad)
    matched = convolve_fft(narrow, kernel, normalize_kernel=False)

    assert np.isclose(kernel.sum(), 1.0)
    assert np.max(np.abs(matched - broad)) < 0.02 * broad.max()


def test_match_psfs_picks_the_broadest():
    psfs = {'g': (gaussian_psf(4.4, 21), 0.21), 'r': (gaussian_psf(4.0, 21), 0.21),
            'H': (gaussian_psf(3.2, 21), 0.339)}

    result = match_psfs(psfs, pixel_scale=0.21)

    # Truncated to a common circle.
    assert all(r['psf'][0, 0] == 0 for r in result.values())

    # H: 3.2 x 0.339 = 1.08" is the broadest.
    assert {r['target'] for r in result.values()} == {'H'}
    assert result['H']['residual'] < 1e-12
    for band in 'gr':
        assert result[band]['residual'] < 0.03
        assert result[band]['fwhm_arcsec'] < result['H']['fwhm_arcsec']


def test_write_psf(tmp_path):
    path = write_psf(tmp_path, 'H', gaussian_psf(3.0))

    assert path.name == 'epsf_1_H.fits'
    assert (tmp_path / 'epsf_1_H_profile.npy').exists()


def _star_image():
    from astropy import units as u
    from astropy.wcs import WCS

    from attila.field.field import Image

    data, xs, ys = star_field(fwhm=3.0)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.cdelt = [-0.2 / 3600, 0.2 / 3600]

    return Image('g', data, np.full(data.shape, 0.5), 0.2 * u.arcsec, wcs.to_header(), wcs), xs, ys


def test_image_builds_and_shares_its_psf():
    from astropy.coordinates import SkyCoord

    image, xs, ys = _star_image()

    assert image.psf is None and image.psf_oversampling == 1

    stars = image.build_psf(xs, ys, size=21)

    assert np.array_equal(image.psf, build_epsf(image.data, xs, ys, size=21)[0])
    assert len(stars) == len(xs)
    assert psf_fwhm(image.psf) == pytest.approx(3.0, rel=0.03)

    # The cutouts carry the PSF of the image.
    assert image.cutout_pixels(100, 200, 100, 200).psf is image.psf

    centre = SkyCoord(*image.wcs.wcs_pix2world(300, 300, 0), unit='deg')

    assert image.cutout(centre, (50, 50)).psf is image.psf


def test_fit_targets_take_the_psf_of_the_image():
    pytest.importorskip('astrophot')

    from photutils.aperture import BoundingBox

    from attila.field.field import MultibandImage
    from attila.fitting.deblend_2D import AP_initialize, read_AP_targets
    from attila.tiling.sources import Source

    image, xs, ys = _star_image()

    class Field:
        zpt = {'g': 30.0}

    source = Source(np.ones((40, 40), bool), None, 1, 1600, BoundingBox(280, 320, 280, 320))
    source.mask = np.zeros((40, 40), bool)

    source.get_data(MultibandImage([image]), same_grid=True)

    assert read_AP_targets(AP_initialize(source, Field()))['g']['psf'] is None

    image.psf = gaussian_psf(3.0, 21)
    source.get_data(MultibandImage([image]), same_grid=True)

    targets = AP_initialize(source, Field())

    assert np.allclose(read_AP_targets(targets)['g']['psf'], image.psf)
