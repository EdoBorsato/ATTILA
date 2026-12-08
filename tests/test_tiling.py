"""Tests of `attila.tiling.tilingrid` and `attila.tiling.tiles`."""
import numpy as np
import pytest

from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS

from attila.tiling.tiles import BaseTile, ConvolutionTile, DetectionTile
from attila.tiling.tilingrid import Tiling, guess_order

from conftest import make_header

SHAPE = (700, 900)


@pytest.fixture
def tiling():
    tiling = Tiling({'g': make_header(SHAPE), 'r': make_header(SHAPE)}, order=12, margin_sky=6 * u.arcsec)
    tiling.make_tiles()

    return tiling


def test_cells_cover_the_image(tiling):
    covered = np.zeros(SHAPE, dtype=int)

    for index in range(len(tiling.cell_ids)):
        y0, y1, x0, x1 = tiling.cell_box(index, 'g')[0]
        covered[y0:y1, x0:x1] += 1

    assert covered.min() >= 1
    assert len(tiling.centres) == len(tiling.polygons) == len(tiling.cell_ids)

    # Every pixel belongs to a cell of the tiling.
    yy, xx = np.mgrid[:SHAPE[0]:25, :SHAPE[1]:25]
    cells = tiling.cells_of_pixels(xx.ravel(), yy.ravel(), 'g')

    assert np.isin(cells, tiling.cell_ids).all()


def test_cells_are_defined_on_the_sky():
    # A band on another pixel grid gets the same cells where it overlaps.
    coarse = make_header((420, 540), scale_arcsec=0.339)
    fine = Tiling({'g': make_header(SHAPE)}, order=12)
    fine.make_tiles()

    both = fine.add_band('H', coarse)

    assert set(both.bands) == {'g', 'H'}
    assert np.isin(both.cell_ids, fine.cell_ids).all()

    # The cell at the centre of the image, well inside both bands.
    cell = both.cells_of_pixels(SHAPE[1] / 2, SHAPE[0] / 2, 'g')[0]
    index = int(np.flatnonzero(both.cell_ids == cell)[0])
    centre = both.centres[index]

    for band in both.bands:
        y0, y1, x0, x1 = both.cell_box(index, band)[0]
        x, y = both.wcs_dict[band].world_to_pixel(centre)

        assert x0 <= x < x1 and y0 <= y < y1


def test_sparse_tiling_keeps_the_cells_of_the_centres(tiling):
    wcs = WCS(make_header(SHAPE))
    centres = SkyCoord(wcs.pixel_to_world([100, 700], [100, 500]))

    sparse = Tiling(tiling.header_dict, order=12, grid_type='sparse', centres=centres)
    sparse.make_tiles()

    assert len(sparse.cell_ids) == 2
    assert np.isin(sparse.cell_ids, tiling.cell_ids).all()
    assert np.array_equal(np.sort(sparse.cells_of_pixels([100, 700], [100, 500], 'g')), sparse.cell_ids)

    # The selection survives the addition of a band.
    assert np.array_equal(sparse.add_band('gr', make_header(SHAPE)).cell_ids, sparse.cell_ids)

    with pytest.raises(ValueError):
        Tiling(tiling.header_dict, grid_type='sparse')

    with pytest.raises(ValueError):
        Tiling(tiling.header_dict, grid_type='rectangles')


def test_coverage_masks_select_the_cells(tiling):
    mask = np.ones(SHAPE, dtype=bool)
    mask[:, :450] = False

    masked = Tiling(tiling.header_dict, order=12)
    masked.make_tiles({'g': mask, 'r': np.ones(SHAPE, dtype=bool)}, min_coverage=0.5)

    assert 0 < len(masked.cell_ids) < len(tiling.cell_ids)

    for index in range(len(masked.cell_ids)):
        y0, y1, x0, x1 = masked.cell_box(index, 'g')[0]

        assert mask[y0:y1, x0:x1].mean() > 0.5


def test_tile_data_and_mosaic(tiling):
    image = np.random.default_rng(0).normal(size=SHAPE).astype(np.float32)

    tile = tiling.get_tile_data(3, BaseTile, {'g': {'data': image}})

    y0, y1, x0, x1 = tile.outer_box['g']

    assert tile.cell_id == tiling.cell_ids[3]
    assert tile.index == 3
    assert np.shares_memory(tile.data2D['g']['data'], image)
    assert np.array_equal(tile.data2D['g']['data'], image[y0:y1, x0:x1])

    # The WCS of the cutout gives the same sky positions as the image.
    sky_tile = tile.reg['g']['data'].pixel_to_world(5, 7)
    sky_image = tiling.wcs_dict['g'].pixel_to_world(5 + x0, 7 + y0)

    assert sky_tile.separation(sky_image).arcsec < 1e-6

    # The tiles of all the cells give back the image.
    mosaic = {'g': {'data': np.zeros(SHAPE, dtype=np.float32)}}

    for index in range(len(tiling.cell_ids)):
        tiling.tile_to_mosaic(tiling.get_tile_data(index, BaseTile, {'g': {'data': image}}), 'g', mosaic)

    assert np.array_equal(mosaic['g']['data'], image)


def test_remove_overlap(tiling):
    image = np.arange(SHAPE[0] * SHAPE[1], dtype=np.float32).reshape(SHAPE)

    tile = tiling.get_tile_data(5, ConvolutionTile, {'g': {'detection_array': image}})

    inner = tile.inner_box['g']

    assert tile.outer_box['g'] != inner

    tile.remove_overlap()

    y0, y1, x0, x1 = inner

    assert tile.outer_box['g'] == inner
    assert tile.overlap == 0
    assert np.array_equal(tile.data2D['g']['detection_array'], image[y0:y1, x0:x1])

    sky_tile = tile.reg['g']['detection_array'].pixel_to_world(0, 0)

    assert sky_tile.separation(tiling.wcs_dict['g'].pixel_to_world(x0, y0)).arcsec < 1e-6

    with pytest.raises(ValueError):
        tile.remove_overlap()


def test_box_tile(tiling):
    image = np.random.default_rng(1).normal(size=SHAPE)

    tile = tiling.get_box_data((-10, 120, 300, 2000), BaseTile, {'g': {'data': image}, 'r': {'data': image}})

    assert tile.cell_id is None and tile.index is None
    assert tile.outer_box['g'] == tile.inner_box['r'] == (0, 120, 300, 900)
    assert np.array_equal(tile.data2D['r']['data'], image[0:120, 300:900])


def test_tile_folder_round_trip(tiling, tmp_path):
    image = np.random.default_rng(2).normal(size=SHAPE).astype(np.float32)

    tile = tiling.get_tile_data(2, BaseTile, {'g': {'data': image}})
    tile.to_folder(str(tmp_path))

    loaded = BaseTile.from_folder(str(tmp_path), 2)

    assert loaded.cell_id == tile.cell_id
    assert loaded.inner_box == tile.inner_box and loaded.outer_box == tile.outer_box
    assert np.array_equal(loaded.data2D['g']['data'], tile.data2D['g']['data'])


def test_detection_tile_segments(tiling):
    image = np.zeros(SHAPE, dtype=np.float32)

    y0, y1, x0, x1 = tiling.cell_box(4, 'g')[1]

    # One segment inside the cutout, one on its border.
    image[y0 + 20:y0 + 30, x0 + 40:x0 + 55] = 5
    image[y0 + 24, x0 + 47] = 9
    image[y1 - 5:y1 + 5, x0 + 80:x0 + 90] = 5

    tile = tiling.get_tile_data(4, DetectionTile, {'g': {'detection_array': image}})
    tile.apply_detection_function('g', lambda array: __import__('scipy').ndimage.label(array > 1)[0])

    assert tile.labels('g') == [1, 2]

    inside = tile.label_at('g', y0 + 24, x0 + 47)
    cut = tile.label_at('g', y1 - 1, x0 + 85)

    assert not tile.touches_border('g', inside, SHAPE)
    assert tile.touches_border('g', cut, SHAPE) == (y1 < SHAPE[0])

    source = tile.to_source('g', inside)

    assert source.area == 150
    assert source.peak == (y0 + 24, x0 + 47)
    assert (source.bbox.iymin, source.bbox.iymax, source.bbox.ixmin, source.bbox.ixmax) == (y0 + 20, y0 + 30,
                                                                                         x0 + 40, x0 + 55)
    assert source.det_arr.max() == 9 and source.cell_id is None
    assert tile.segment_pixel('g', inside) == (y0 + 20, x0 + 40)


def test_save_and_load(tiling, tmp_path):
    tiling.save(str(tmp_path / 'tiling'))

    loaded = Tiling.load(str(tmp_path / 'tiling'))

    assert np.array_equal(loaded.cell_ids, tiling.cell_ids)
    assert loaded.cell_box(0, 'g') == tiling.cell_box(0, 'g')
    assert loaded.cells_of_pixels(10, 10, 'g') == tiling.cells_of_pixels(10, 10, 'g')


def test_guess_order():
    guess = guess_order(47 * u.arcmin**2)

    assert guess['order'] == 9
    assert guess['side'].to_value(u.arcmin) == pytest.approx(6.87, abs=0.01)

    for area in (1, 10, 300):
        guess = guess_order(area * u.arcmin**2)

        assert 0.5 <= guess['A'].to_value(u.arcmin**2) / area <= 2

    guess = guess_order(0.75 * u.arcmin**2, WCS(make_header(SHAPE)), SHAPE)

    tiling = Tiling({'g': make_header(SHAPE)}, order=guess['order'])
    tiling.make_tiles()

    assert guess['N'] <= len(tiling.cell_ids)
