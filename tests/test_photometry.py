"""Tests of attila.properties.photometry."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from photutils.aperture import BoundingBox
from scipy import ndimage

from attila.properties.photometry import (
    aperture_corrections,
    convolve_image,
    noise_correlation,
    projected_fluxes,
    psf_aperture_correction,
    segment_aperture_correction,
)
from attila.field.psf import matching_kernel
from attila.tiling.sources import Source, Sources


def gaussian(fwhm, side=31, x=None, y=None):
    sigma = fwhm / 2.3548
    c = (side - 1) / 2
    x = c if x is None else x
    y = c if y is None else y
    yy, xx = np.mgrid[:side, :side]
    g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def disc(shape, centre, radius):
    yy, xx = np.indices(shape)
    return np.hypot(xx - centre[0], yy - centre[1]) <= radius


def header(shape, scale=0.2):
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [159.0, -27.5]
    w.wcs.cdelt = [-scale / 3600, scale / 3600]
    w.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    h = w.to_header()
    h['NAXIS'], h['NAXIS1'], h['NAXIS2'] = 2, shape[1], shape[0]
    return fits.Header(h)


def test_delta_kernel_gives_one():
    rng = np.random.default_rng(0)
    image = rng.normal(0, 0.1, (100, 100)) + 50 * gaussian(3.0, 100, 50.3, 49.6)
    segment = disc((20, 20), (10, 10), 6)
    delta = np.zeros((9, 9))
    delta[4, 4] = 1

    assert segment_aperture_correction(image, segment, (40, 60, 40, 60), delta) == pytest.approx(1.0)


def test_point_source_image_and_psf_agree():
    narrow, broad = gaussian(3.0, 41), gaussian(4.5, 41)
    kernel = matching_kernel(narrow, broad)

    # A point source with the narrow PSF; a small segment around it.
    x, y = 60.3, 59.7
    image = 1000 * gaussian(3.0, 120, x, y)
    segment = disc((16, 16), (x - 52, y - 52), 4)
    box = (52, 68, 52, 68)

    from_image = segment_aperture_correction(image, segment, box, kernel)
    from_psf = psf_aperture_correction(segment, (x - 52, y - 52), narrow, broad)
    exact = (broad_inside := (gaussian(4.5, 120, x, y)[52:68, 52:68][segment].sum())) / \
        gaussian(3.0, 120, x, y)[52:68, 52:68][segment].sum()

    assert broad_inside < 1
    assert from_image < 1                     # light leaves the segment
    assert from_image == pytest.approx(exact, abs=0.01)
    assert from_psf == pytest.approx(exact, abs=0.01)


def test_large_segment_needs_no_correction():
    narrow, broad = gaussian(3.0, 41), gaussian(4.5, 41)
    kernel = matching_kernel(narrow, broad)

    image = 1000 * gaussian(3.0, 160, 80, 80)
    segment = disc((80, 80), (40, 40), 35)

    assert segment_aperture_correction(image, segment, (40, 120, 40, 120), kernel) == pytest.approx(1.0, abs=1e-3)


def test_offset_and_edges():
    narrow, broad = gaussian(3.0, 21), gaussian(4.0, 21)
    kernel = matching_kernel(narrow, broad)
    image = 1000 * gaussian(3.0, 100, 50, 50)
    segment = disc((12, 12), (6, 6), 4)

    # The same pixels through an offset.
    shifted = np.pad(image, ((7, 0), (3, 0)))
    a = segment_aperture_correction(image, segment, (44, 56, 44, 56), kernel)
    b = segment_aperture_correction(shifted, segment, (44, 56, 44, 56), kernel, offset=(7, 3))
    assert a == pytest.approx(b)

    # Too close to the edge for the padded cutout.
    assert np.isnan(segment_aperture_correction(image, segment, (0, 12, 0, 12), kernel))


def test_aperture_corrections_of_a_catalogue():
    image = 1000 * gaussian(3.0, 100, 30, 30) + 500 * gaussian(3.0, 100, 70, 65)
    kernel = matching_kernel(gaussian(3.0, 21), gaussian(4.0, 21))

    sources = []
    for label, (x, y) in enumerate([(30, 30), (70, 65)], start=1):
        seg = disc((12, 12), (6, 6), 4)
        sources.append(Source(seg, None, label, int(seg.sum()), BoundingBox(x - 6, x + 6, y - 6, y + 6)))
    catalogue = Sources(sources, header((100, 100)))

    result = aperture_corrections(catalogue, image, kernel)

    assert result.shape == (2,)
    assert np.all(result < 1) and np.allclose(result[0], result[1], atol=1e-3)


def test_image_method_equals_cutouts():
    # Many sources, irregular light, NaN holes and sources at the edges:
    # convolving the image once gives the per-source values.
    rng = np.random.default_rng(5)
    shape = (300, 260)
    image = ndimage.gaussian_filter(rng.normal(0, 1, shape), 2.0) * 30 + rng.normal(0, 0.05, shape)
    for _ in range(25):
        image += 400 * gaussian(rng.uniform(2.5, 6), shape[0], rng.uniform(0, shape[1]), rng.uniform(0, shape[0]))[
            :, :shape[1]]
    image[100:104, 50:53] = np.nan
    kernel = matching_kernel(gaussian(3.0, 21), gaussian(4.2, 21))

    sources = []
    for label in range(1, 80):
        h, w = rng.integers(4, 30, 2)
        y, x = rng.integers(-3, shape[0] - h + 3), rng.integers(-3, shape[1] - w + 3)
        seg = rng.random((h, w)) < 0.7
        sources.append(Source(seg, None, label, int(seg.sum()), BoundingBox(x, x + w, y, y + h)))
    catalogue = Sources(sources, header(shape))

    for offset in ((0, 0), (2, -3)):
        a = aperture_corrections(catalogue, image, kernel, offset, method='cutout')
        b = aperture_corrections(catalogue, image, kernel, offset, method='image', tile=64)
        assert np.array_equal(np.isnan(a), np.isnan(b))
        assert np.isnan(a).sum() > 5 and (~np.isnan(a)).sum() >= 20
        assert np.allclose(a, b, rtol=1e-5, equal_nan=True)


def test_convolve_image_tiles():
    rng = np.random.default_rng(6)
    image = rng.normal(0, 1, (150, 170))
    kernel = gaussian(3.0, 11)
    one, _ = convolve_image(image, kernel, tile=1000, dtype=float)
    tiled, bad = convolve_image(image, kernel, tile=37, dtype=float)
    assert np.allclose(one, tiled)
    assert bad[:5].all() and not bad[5:-5, 5:-5].any()


def test_projected_fluxes_conserve_flux():
    # A flat image: the coverage-weighted flux is the area of the
    # footprint times the level, whatever the grid.
    from attila.tiling.projection import project_sources

    shape_from, shape_to = (400, 400), (240, 240)
    h_from, h_to = header(shape_from, 0.2), header(shape_to, 0.339)

    seg = disc((61, 61), (30, 30), 28)
    catalogue = Sources([Source(seg, None, 1, int(seg.sum()), BoundingBox(170, 231, 170, 231))], h_from)
    projected = project_sources(catalogue, h_to, oversampling=4)

    level = 2.5
    image = np.full(shape_to, level + 1.0)
    table = projected_fluxes(projected, image, background=1.0, rms=0.1)

    area_target = seg.sum() * (0.2 / 0.339) ** 2
    assert table['area_coverage'][0] == pytest.approx(area_target, rel=2e-3)
    assert table['flux'][0] == pytest.approx(level * area_target, rel=2e-3)
    assert table['frac_bad'][0] == 0
    assert table['flux_err'][0] == pytest.approx(0.1 * np.sqrt(np.sum(projected.sources[0].coverage ** 2)))

    # A correlation factor that depends on the area.
    scaled = projected_fluxes(projected, image, background=1.0, rms=0.1, correlation=lambda area: 2.0)
    assert scaled['flux_err'][0] == pytest.approx(2 * table['flux_err'][0])

    # Missing pixels (value 0) are excluded and counted.
    image[120, :] = 0.0
    table = projected_fluxes(projected, image, background=1.0)
    assert 0 < table['frac_bad'][0] < 0.1


def test_noise_correlation():
    rng = np.random.default_rng(2)
    white = rng.normal(0, 1, (800, 800))
    assert noise_correlation(white, block=8) == pytest.approx(1.0, abs=0.05)

    smooth = ndimage.gaussian_filter(white, 1.0)
    assert noise_correlation(smooth, block=8) > 2

    # Masked pixels in most squares: still measured, and unbiased.
    mask = np.zeros(white.shape, bool)
    mask[::10, ::7] = True
    assert noise_correlation(white, block=32, mask=mask) == pytest.approx(1.0, abs=0.1)



class _Field:
    """The parts of a `Field` that `Properties` reads."""

    def __init__(self, images, zpt):
        from attila.field.field import MultibandImage

        self.multibandimages = MultibandImage(images)
        self.bands = [image.band for image in images]
        self.zpt = zpt


def _image(band, data, noise, hdr):
    from astropy import units as u

    from attila.field.field import Image

    return Image(band, data, noise, 0.339 * u.arcsec, hdr, WCS(hdr))


def test_properties_measure_projected_sources():
    # The measurements of `Properties` on a projected catalogue are
    # those of `projected_fluxes` on every band of the field.
    from attila.properties.properties import Properties

    shape_from, shape_to = (400, 400), (240, 240)
    h_from, h_to = header(shape_from, 0.2), header(shape_to, 0.339)

    sources = []
    for label, (x, y) in enumerate([(200, 200), (120, 260), (395, 60)], start=1):
        seg = disc((41, 41), (20, 20), 18)
        sources.append(Source(seg, None, label, int(seg.sum()), BoundingBox(x - 20, x + 21, y - 20, y + 21)))

    projected = Sources(sources, h_from).project_to(h_to, oversampling=4)

    rng = np.random.default_rng(3)
    data = {'J': rng.normal(5.0, 1.0, shape_to), 'H': rng.normal(8.0, 1.0, shape_to)}
    data['H'][150:153, :] = 0.0
    noise = {'J': np.full(shape_to, 0.5), 'H': np.full(shape_to, 0.8)}

    field = _Field([_image(band, data[band], noise[band], h_to) for band in ('J', 'H')], {'J': 25.0, 'H': 24.0})

    props = Properties(projected, field)
    props.background = {'J': 5.0, 'H': 8.0}
    props.correlation = 1.5
    props.functions = [props.label, props.area_pixel, props.area_coverage, props.flux_projected,
                       props.flux_projected_err, props.flux_binary, props.frac_bad, props.coverage_lost]

    table = props.detection_properties().properties

    assert list(table['label']) == [1, 2, 3]

    for band, background in (('J', 5.0), ('H', 8.0)):
        expected = projected_fluxes(projected, data[band], background=background, rms=noise[band], correlation=1.5)

        assert np.allclose(table[f'flux_projected_{band}'], expected['flux'])
        assert np.allclose(table[f'flux_projected_err_{band}'], expected['flux_err'])
        assert np.allclose(table[f'flux_binary_{band}'], expected['flux_binary'])
        assert np.allclose(table[f'frac_bad_{band}'], expected['frac_bad'])
        assert np.allclose(table['area_coverage'], expected['area_coverage'])

    assert table['frac_bad_J'].max() == 0 and table['frac_bad_H'].max() > 0
    assert table['coverage_lost'][0] == 0 and table['coverage_lost'][2] > 0

    # In parallel stacks the table is the same.
    stacked = Properties(projected, field)
    stacked.background, stacked.correlation = props.background, props.correlation
    stacked.functions = [getattr(stacked, function.__name__) for function in props.functions]

    assert np.allclose(stacked._stack(1, 3)._table()['flux_projected_H'], table['flux_projected_H'][1:])


def test_properties_aperture_correction():
    from attila.properties.properties import Properties

    shape = (100, 100)
    hdr = header(shape)
    image = 1000 * gaussian(3.0, 100, 30, 30) + 500 * gaussian(3.0, 100, 70, 65)
    kernel = matching_kernel(gaussian(3.0, 21), gaussian(4.0, 21))
    delta = np.zeros((21, 21))
    delta[10, 10] = 1.0

    sources = []
    for label, (x, y) in enumerate([(30, 30), (70, 65)], start=1):
        seg = disc((12, 12), (6, 6), 4)
        sources.append(Source(seg, None, label, int(seg.sum()), BoundingBox(x - 6, x + 6, y - 6, y + 6)))
    catalogue = Sources(sources, hdr)

    field = _Field([_image(band, image, np.ones(shape), hdr) for band in ('g', 'r')], {'g': 30.0, 'r': 30.0})

    props = Properties(catalogue, field)

    with pytest.raises(ValueError):
        props.aperture_correction()

    props.kernels = {'g': kernel, 'r': delta}

    result = props.aperture_correction()

    assert result.shape == (2, 2)
    assert np.allclose(result[:, 0], aperture_corrections(catalogue, image, kernel))
    assert np.allclose(result[:, 1], 1.0)
