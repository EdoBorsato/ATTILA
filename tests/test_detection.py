"""Tests of the detection by cells in `attila.detection.detection`."""
from functools import partial

import numpy as np
import pytest

from astropy import units as u

from attila.detection.detection import LazyDetectionArray, detect_in_cells, segment
from attila.tiling.sources import Sources
from attila.tiling.tilingrid import Tiling
from attila.utils.image_utils import gaussian_smooth

from conftest import make_header, make_model

SHAPE = (700, 900)
THRESHOLD = 1.0


@pytest.fixture(scope='module')
def det_arr():
    rng = np.random.default_rng(5)

    return gaussian_smooth((make_model(SHAPE) + rng.normal(0, 0.3, SHAPE)) / 0.3, 2.0).astype(np.float32)


def detection_function():
    return partial(segment, nconn=50, threshold=THRESHOLD, fill=True, merge_touching=True)


def make_tiling(order, margin):
    tiling = Tiling({'gr': make_header(SHAPE)}, order=order, margin_sky=margin)
    tiling.make_tiles()

    return tiling


def footprints(sources):
    """The footprints as a set, whatever the order of the sources."""
    return {
        (source.bbox.iymin, source.bbox.ixmin, source.area, np.asarray(source.segment).tobytes())
        for source in sources
    }


@pytest.fixture(scope='module')
def whole(det_arr):
    """The segmentation of the whole array at once."""
    segmap = detection_function()(det_arr)

    return Sources.from_segmentation_image(segmap, det_arr, make_header(SHAPE))


@pytest.mark.parametrize("order, margin, n_workers, backend", [
    (12, 6 * u.arcsec, 1, 'threads'),
    (13, 2 * u.arcsec, 3, 'threads'),
    (11, 20 * u.arcsec, 2, 'processes'),
])
def test_cells_give_the_segmentation_of_the_whole_array(det_arr, whole, order, margin, n_workers, backend):
    tiling = make_tiling(order, margin)

    sources = detect_in_cells(det_arr, tiling, 'gr', detection_function(), threshold=THRESHOLD,
                              n_workers=n_workers, backend=backend, progress=False)

    assert len(whole) > 20
    assert footprints(sources) == footprints(whole)

    # Labels from 1, one cell and one peak per source.
    assert [source.label for source in sources] == list(range(1, len(sources) + 1))

    for source in sources:
        y, x = source.peak

        assert source.cell_id == tiling.cells_of_pixels(x, y, 'gr')[0]
        assert det_arr[y, x] == source.det_arr.max()


def test_sources_larger_than_the_cutouts_are_whole(det_arr, whole):
    # Cells of 13 arcsec (64 pixels): the large sources span many.
    tiling = make_tiling(14, 1 * u.arcsec)

    largest = max(source.area for source in whole)

    assert largest > 4 * (tiling.cell_size_sky * 3600 / 0.2)**2

    for threshold in (THRESHOLD, None):
        sources = detect_in_cells(det_arr, tiling, 'gr', detection_function(), threshold=threshold, progress=False)

        assert max(source.area for source in sources) == largest
        assert footprints(sources) == footprints(whole)


def test_sink_receives_the_sources_cell_by_cell(det_arr, whole):
    tiling = make_tiling(12, 6 * u.arcsec)

    received = []

    def measure(sources):
        return [source.area for source in sources]

    def sink(sources, measured):
        assert measured == [source.area for source in sources]
        assert len({source.cell_id for source in sources}) == 1

        received.extend(sources.sources)

    returned = detect_in_cells(det_arr, tiling, 'gr', detection_function(), threshold=THRESHOLD, measure=measure,
                               sink=sink, progress=False)

    assert len(returned) == 0
    assert footprints(received) == footprints(whole)


def test_sparse_tiling_detects_the_sources_of_its_cells(det_arr):
    tiling = make_tiling(12, 6 * u.arcsec)

    sources = detect_in_cells(det_arr, tiling, 'gr', detection_function(), threshold=THRESHOLD, progress=False)

    cell = sources.sources[len(sources) // 2].cell_id
    index = int(np.flatnonzero(tiling.cell_ids == cell)[0])

    sparse = Tiling(tiling.header_dict, order=12, margin_sky=6 * u.arcsec, grid_type='sparse',
                    centres=tiling.centres[index:index + 1])
    sparse.make_tiles()

    selected = detect_in_cells(det_arr, sparse, 'gr', detection_function(), threshold=THRESHOLD, progress=False)

    assert footprints(selected) == footprints([source for source in sources if source.cell_id == cell])


def test_terraced_cutouts(det_arr):
    tiling = make_tiling(12, 6 * u.arcsec)

    exact = detect_in_cells(det_arr, tiling, 'gr', detection_function(), threshold=THRESHOLD, progress=False)
    terraced = detect_in_cells(det_arr, tiling, 'gr', detection_function(), threshold=THRESHOLD, det_step=1e-3,
                               progress=False)

    assert footprints(exact) == footprints(terraced)

    for a, b in zip(exact, terraced):
        inside = np.asarray(a.segment)

        assert np.allclose(b.det_arr[inside], np.maximum(a.det_arr[inside], THRESHOLD), rtol=2e-3)

    with pytest.raises(ValueError):
        detect_in_cells(det_arr, tiling, 'gr', detection_function(), det_step=1e-3, progress=False)


def test_lazy_array_equals_the_full_one(det_arr):
    raw = np.random.default_rng(9).normal(size=SHAPE).astype(np.float32)

    calls = []

    def piece(box):
        calls.append(box)
        y0, y1, x0, x1 = box

        return gaussian_smooth(raw[y0:y1, x0:x1], 2.0)

    lazy = LazyDetectionArray(SHAPE, piece, margin=9)

    full = gaussian_smooth(raw, 2.0)

    assert lazy.shape == SHAPE and lazy.ndim == 2
    assert np.allclose(lazy[100:260, 300:420], full[100:260, 300:420], atol=1e-5)
    assert calls[-1] == (91, 269, 291, 429)
    assert np.allclose(lazy[0:50, 850:900], full[0:50, 850:900], atol=1e-5)
    assert calls[-1] == (0, 59, 841, 900)
    assert np.allclose(lazy.materialize(block=256), full, atol=1e-5)
