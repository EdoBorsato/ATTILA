"""Tests of `Dataset` and of the datasets of a `Field`."""
import os

import numpy as np
import pytest

from astropy import units as u
from astropy.wcs import WCS

from attila import pipelines
from attila.field.field import Dataset, Field, Image
from attila.tiling.sources import read_catalogue
from attila.tiling.tilingrid import Tiling

from conftest import make_header, make_model


def make_image(band, shape=(60, 80), scale=0.2, value=1.0, noise=0.5, crval=(159.2, -27.5)):
    header = make_header(shape, scale, crval)

    return Image(band, np.full(shape, value, dtype=np.float32), np.full(shape, noise, dtype=np.float32),
                 scale * u.arcsec / u.pixel, header, WCS(header))


def test_dataset_describes_its_grid_and_recipe():
    dataset = Dataset('nir', [make_image('J', scale=0.34), make_image('Ks', scale=0.34)])

    assert dataset.bands == ['J', 'Ks']
    assert dataset.shape == (60, 80)
    assert dataset.pixel_scale.value == pytest.approx(0.34)
    assert dataset.header is dataset.images['J'].header

    assert dataset.detection == {'bands': ['J', 'Ks'], 'weights': {'J': 1.0, 'Ks': 1.0}, 'sigma': None,
                                 'band': 'nir:JKs'}
    assert dataset.detection_band == 'nir:JKs'

    # The width of the kernel is given on the sky.
    assert dataset.sigma_pixels() is None and dataset.sigma_pixels(default=2.0) == 2.0

    dataset = Dataset('nir', dataset.images, detection={'bands': ['Ks'], 'sigma': 0.68 * u.arcsec})

    assert dataset.detection_band == 'nir:Ks'
    assert dataset.sigma_pixels(default=2.0) == pytest.approx(2.0)


def test_dataset_refuses_images_on_different_grids():
    with pytest.raises(ValueError, match='shapes'):
        Dataset('mixed', [make_image('g'), make_image('J', shape=(40, 50))])

    with pytest.raises(ValueError, match='pixels apart'):
        Dataset('mixed', [make_image('g'), make_image('J', scale=0.34)])

    with pytest.raises(ValueError, match='at least one image'):
        Dataset('empty', [])


def test_dataset_checks_the_recipe():
    images = [make_image('g'), make_image('r')]

    with pytest.raises(ValueError, match="no band \\['i'\\]"):
        Dataset('vst', images, detection={'bands': ['g', 'i']})

    with pytest.raises(ValueError, match='one weight per band'):
        Dataset('vst', images, detection={'weights': [1.0]})

    with pytest.raises(ValueError, match='angle'):
        Dataset('vst', images, detection={'sigma': 3 * u.pixel})

    with pytest.raises(ValueError, match='Unknown keys'):
        Dataset('vst', images, detection={'kernel': 2})


def test_signal_to_noise_of_the_weighted_sum():
    rng = np.random.default_rng(0)

    data = {band: rng.normal(1, 1, (20, 30)).astype(np.float32) for band in 'gr'}
    noise = {band: rng.uniform(0.5, 1, (20, 30)).astype(np.float32) for band in 'gr'}

    images = [make_image('g', shape=(20, 30)), make_image('r', shape=(20, 30))]

    # Weights of 1: the expression of the template, to the last bit.
    snr = Dataset('vst', images).signal_to_noise(data, noise)

    assert np.array_equal(snr, (data['g'] + data['r']) / np.sqrt(noise['g']**2 + noise['r']**2))

    weighted = Dataset('vst', images, detection={'weights': {'g': 2.0, 'r': 0.5}}).signal_to_noise(data, noise)

    assert np.allclose(weighted, (2 * data['g'] + 0.5 * data['r'])
                       / np.sqrt(4 * noise['g']**2 + 0.25 * noise['r']**2))

    one = Dataset('vst', images, detection={'bands': ['r']}).signal_to_noise(data, noise)

    assert np.array_equal(one, data['r'] / noise['r'])


def test_psf_fwhm_given_or_measured():
    from astropy.modeling.models import Gaussian2D

    images = [make_image('J', scale=0.34), make_image('Ks', scale=0.34), make_image('H', scale=0.34)]

    yy, xx = np.mgrid[:31, :31]
    images[1].psf = Gaussian2D(1, 15, 15, 3 / 2.3548, 3 / 2.3548)(xx, yy)

    fwhm = Dataset('nir', images, psf_fwhm={'J': 0.9}).psf_fwhm

    assert fwhm['J'] == 0.9
    assert fwhm['Ks'] == pytest.approx(3 * 0.34, rel=0.02)
    assert fwhm['H'] is None


def test_field_has_one_dataset_by_default(field_files):
    field = Field({'g': field_files + '_g', 'r': field_files + '_r'})
    field.zpt = {'g': 30.0, 'r': 30.0}

    assert list(field.datasets) == ['main']

    dataset = field.dataset

    assert dataset.images is field.multibandimages
    assert dataset.detection_band == 'gr'
    assert dataset.zero_points == {'g': 30.0, 'r': 30.0}

    # The field of the main dataset is the field.
    same = field.select('main')

    assert same.bands == ['g', 'r'] and same.multibandimages is field.multibandimages and same.zpt == field.zpt


def test_field_selects_a_dataset(field_files):
    from astropy.cosmology import Planck18

    field = Field({'g': field_files + '_g', 'r': field_files + '_r'})
    field.zpt = {'g': 30.0, 'r': 30.0}
    field.compute_physical(Planck18, 51 * u.Mpc)

    nir = Dataset('nir', [make_image('J', scale=0.34), make_image('Ks', scale=0.34)],
                  zero_points={'J': 28.0, 'Ks': 27.5})

    field.add_dataset(nir)

    with pytest.raises(ValueError, match="already has a dataset named 'nir'"):
        field.add_dataset(nir)

    with pytest.raises(KeyError):
        field.select('mir')

    # The field itself does not change.
    assert field.bands == ['g', 'r'] and field.dataset.name == 'main'

    selected = field.select('nir')

    assert selected.dataset is nir
    assert selected.bands == ['J', 'Ks']
    assert selected.multibandimages is nir.images
    assert selected.zpt == {'J': 28.0, 'Ks': 27.5}
    assert selected.distance == field.distance
    assert list(selected.angular_scale_dict) == ['J', 'Ks']
    assert selected.select('main').bands == ['g', 'r']

    # A dataset without zero points does not take those of another.
    field.add_dataset(Dataset('mir', [make_image('W1', scale=1.0)]))

    assert not hasattr(field.select('mir'), 'zpt')


def test_dataset_detected_on_the_tiling_of_another(field_files, fake_dust, tmp_path):
    """A coarser dataset gets the cells of the tiling of the first."""
    field = Field({'g': field_files + '_g', 'r': field_files + '_r'})
    field.zpt = {'g': 30.0, 'r': 30.0}

    # The same region of the sky with pixels of 0.34 arcsec.
    shape, scale = (412, 530), 0.34
    header = make_header(shape, scale)
    rng = np.random.default_rng(5)
    model = make_model(shape, seed=8, n_small=40)

    images = []

    for band, factor, sigma in (('J', 1.0, 0.3), ('Ks', 0.8, 0.35)):
        noise = np.full(shape, sigma, dtype=np.float32)
        data = (factor * model + rng.normal(0, 1, shape) * noise).astype(np.float32)

        images.append(Image(band, data, noise, scale * u.arcsec / u.pixel, header, WCS(header)))

    field.add_dataset(Dataset(
        'nir', images,
        zero_points={'J': 28.0, 'Ks': 27.5},
        filters=['SLOAN_SDSS.i', 'SLOAN_SDSS.z'],
        detection={'sigma': 0.68 * u.arcsec},
    ))

    tiling = Tiling(field.multibandimages.property_dict('header'), order=12, margin_sky=6 * u.arcsec)
    tiling.make_tiles()

    previous = os.getcwd()
    os.chdir(tmp_path)

    try:
        combined = pipelines.combine(field.select('nir'), tiling)
        sources = pipelines.detect(*combined, threshold=1.5, nconn=30)[0]
    finally:
        os.chdir(previous)

    detarray_dict, _, nir_tiling = combined

    assert list(detarray_dict) == ['nir:JKs']
    assert set(nir_tiling.bands) == {'g', 'r', 'J', 'Ks', 'nir:JKs'}
    assert set(nir_tiling.cell_ids) <= set(tiling.cell_ids)

    # Its own folder, next to the catalogue of the main dataset.
    assert sources.catalogue.startswith('./output/nir/detection/1.5_30')

    catalogue = read_catalogue(str(tmp_path / 'output' / 'nir' / 'detection' / '1.5_30'))
    table = sources.properties

    assert len(table) > 10
    assert catalogue['healpix_order'] == 12
    assert 'ra_centroid_quad_Ks' in table.columns and 'ra_centroid_quad_g' not in table.columns

    # The cell of a source is that of its position in the tiling of
    # the first dataset.
    cells = tiling.healpix.lonlat_to_healpix(
        table['ra_centroid_quad_J'].to_numpy() * u.deg, table['dec_centroid_quad_J'].to_numpy() * u.deg)

    assert np.mean(cells == table['healpix_cell'].to_numpy()) > 0.9
    assert set(table['healpix_cell']) <= set(tiling.cell_ids)


def test_bands_without_filters_are_refused(field_files, fake_dust, tmp_path):
    field = Field({'g': field_files + '_g', 'r': field_files + '_r'})
    field.add_dataset(Dataset('nir', [make_image('J', scale=0.34)]))

    with pytest.raises(ValueError, match='filter curves'):
        pipelines._extinction_filters(field.select('nir'))

    assert pipelines._extinction_filters(field) == ['SLOAN_SDSS.g', 'SLOAN_SDSS.r']
    assert pipelines._output_root(field) == './output'
    assert pipelines._output_root(field.select('nir')) == './output/nir'
