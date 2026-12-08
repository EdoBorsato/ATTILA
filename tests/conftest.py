"""Synthetic fields shared by the tests."""
import numpy as np
import pytest

from astropy.io import fits
from astropy.wcs import WCS


def make_header(shape, scale_arcsec=0.2, crval=(159.2, -27.5)):
    """Return the header of a TAN image centred on `crval`."""
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = list(crval)
    wcs.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    wcs.wcs.cdelt = [-scale_arcsec / 3600, scale_arcsec / 3600]

    header = wcs.to_header()
    header['NAXIS'] = 2
    header['NAXIS1'] = shape[1]
    header['NAXIS2'] = shape[0]

    return header


def make_model(shape, seed=3, n_small=70):
    """Return an image of small sources and two large ones."""
    rng = np.random.default_rng(seed)
    ny, nx = shape
    yy, xx = np.mgrid[:ny, :nx]

    model = np.zeros(shape)

    for _ in range(n_small):
        x0, y0 = rng.uniform(0, nx), rng.uniform(0, ny)
        sigma, amplitude = rng.uniform(1.5, 5), rng.uniform(0.5, 6)

        model += amplitude * np.exp(-0.5 * ((xx - x0)**2 + (yy - y0)**2) / sigma**2)

    # Larger than the cells of order 12 (52 arcsec, 258 pixels).
    for x0, y0, sigma, amplitude in [(300, 250, 70, 1.5), (650, 500, 50, 2.0)]:
        model += amplitude * np.exp(-0.5 * (((xx - x0) / sigma)**2 + ((yy - y0) / (0.7 * sigma))**2))

    return model


@pytest.fixture(scope='session')
def field_files(tmp_path_factory):
    """Write the g and r images of a synthetic field; return its prefix."""
    folder = tmp_path_factory.mktemp('field')
    shape = (700, 900)
    header = make_header(shape)

    rng = np.random.default_rng(11)
    model = make_model(shape)

    for band, scale, sigma in (('g', 1.0, 0.25), ('r', 1.4, 0.3)):
        noise = np.full(shape, sigma, dtype=np.float32)
        data = (scale * model + rng.normal(0, 1, shape) * noise).astype(np.float32)
        data[100:130, 800:900] = np.nan

        fits.writeto(folder / f'syn_{band}_data.fits', data, header)
        fits.writeto(folder / f'syn_{band}_noise.fits', noise, header)

    return str(folder / 'syn')


class FakeSFD:
    """A smooth, deterministic reddening map instead of the SFD files."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, coords):
        return 0.05 + 0.02 * np.sin(np.deg2rad(coords.ra.deg * 40)) + 0.01 * np.cos(np.deg2rad(coords.dec.deg * 55))


@pytest.fixture
def fake_dust(monkeypatch):
    """Replace the SFD query, whose maps are not part of the repository."""
    import attila.properties.extinction as extinction

    monkeypatch.setattr(extinction, 'SFDQuery', FakeSFD)
