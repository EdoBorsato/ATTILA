"""End-to-end tests of the stages in `attila.pipelines`."""
import os

import numpy as np
import pandas as pd
import pytest

from astropy import units as u

from attila import pipelines
from attila.detection.detection import LazyDetectionArray
from attila.field.field import Field
from attila.tiling.sources import Sources, read_catalogue
from attila.tiling.tilingrid import Tiling


def run(field_files, folder, order, margin, combine_kwargs=None, detect_kwargs=None, deblend_kwargs=None):
    """Run the three stages in `folder`; return what they hand over."""
    folder.mkdir()
    previous = os.getcwd()
    os.chdir(folder)

    try:
        field = Field({'g': field_files + '_g', 'r': field_files + '_r'})
        field.zpt = {'g': 30.0, 'r': 30.0}

        tiling = Tiling(field.multibandimages.property_dict('header'), order=order, margin_sky=margin)
        tiling.make_tiles()

        combined = pipelines.combine(field, tiling, **(combine_kwargs or {}))
        detected = pipelines.detect(*combined, threshold=1, nconn=50, **(detect_kwargs or {}))
        deblended = pipelines.deblend(*detected, **(deblend_kwargs or {}))

        return combined, detected, deblended
    finally:
        os.chdir(previous)


def table_of(properties):
    """A table in an order that does not depend on the tiling."""
    columns = [column for column in properties.columns
               if column not in ('label', 'previous_label', 'healpix_order', 'healpix_cell', 'Unnamed: 0')]

    return properties.sort_values(['x_centroid_quad_g', 'y_centroid_quad_g', 'area_pixel'])[columns].reset_index(
        drop=True)


@pytest.fixture(scope='module')
def reference(field_files, tmp_path_factory):
    import attila.properties.extinction as extinction
    from conftest import FakeSFD

    patcher = pytest.MonkeyPatch()
    patcher.setattr(extinction, 'SFDQuery', FakeSFD)

    try:
        folder = tmp_path_factory.mktemp('pipeline') / 'reference'

        yield folder, run(field_files, folder, 12, 6 * u.arcsec)
    finally:
        patcher.undo()


def test_stages_hand_over_a_catalogue(reference):
    folder, (combined, detected, deblended) = reference

    detarray_dict, field, tiling = combined

    assert isinstance(detarray_dict['gr']['detection_array'], LazyDetectionArray)
    assert 'gr' in tiling.bands

    sources, ext, _, _, threshold, nconn = detected

    assert (threshold, nconn) == (1, 50)
    assert len(sources) == 0 and len(sources.properties) > 20

    # The stages write in `./output`: the path they hand over is
    # relative to the folder they ran in.
    assert sources.catalogue == './output/detection/1_50/catalogue.json'

    catalogue = read_catalogue(str(folder / 'output' / 'detection' / '1_50'))

    assert catalogue['healpix_order'] == 12
    assert sum(pack['n_sources'] for pack in catalogue['packs']) == len(sources.properties)
    assert set(pack['cell_id'] for pack in catalogue['packs']) <= set(tiling.cell_ids.tolist())

    stored = Sources.load_light(str(folder / 'output' / 'detection' / '1_50'))

    assert len(stored) == len(sources.properties)
    assert all(source.cell_id in tiling.cell_ids for source in stored)

    for column in ('mag_g', 'sb_mean_r', 'ra_centroid_quad_g', 'healpix_cell', 'healpix_order'):
        assert column in sources.properties

    cells = tiling.cells_of_pixels([source.peak[1] for source in stored], [source.peak[0] for source in stored], 'gr')

    assert np.array_equal(cells, [source.cell_id for source in stored])

    # The deblending keeps or splits every source.
    assert len(deblended.properties) >= len(sources.properties)
    assert set(deblended.properties['previous_label']) - {0} <= set(sources.properties['label'])

    children = Sources.load_light(str(folder / 'output' / 'deblend' / '1_50_10'))
    cell_of = {source.label: source.cell_id for source in stored}

    for source in children:
        if source.previous_label:
            assert source.cell_id == cell_of[source.previous_label]


@pytest.mark.parametrize("order, margin, combine_kwargs, detect_kwargs", [
    (13, 2 * u.arcsec, {}, dict(n_workers=1)),
    (11, 15 * u.arcsec, dict(lazy=False, n_workers=2), dict(backend='threads', n_workers=2)),
])
def test_catalogue_does_not_depend_on_the_tiling(reference, field_files, fake_dust, tmp_path, order, margin,
                                                 combine_kwargs, detect_kwargs):
    _, (_, detected, deblended) = reference

    _, other_detected, other_deblended = run(field_files, tmp_path / 'other', order, margin, combine_kwargs,
                                             detect_kwargs)

    # The sources are the same; the extinction is read on the cells of
    # a grid that follows the order of the tiling, so the magnitudes
    # agree to the variation of the reddening inside a cell.
    for table, other in ((detected[0].properties, other_detected[0].properties),
                         (deblended.properties, other_deblended.properties)):
        table, other = table_of(table), table_of(other)

        photometry = [column for column in table.columns if column.startswith(('mag', 'sb_'))]
        geometry = [column for column in table.columns if column not in photometry]

        pd.testing.assert_frame_equal(table[geometry], other[geometry], check_exact=True)
        pd.testing.assert_frame_equal(table[photometry], other[photometry], check_exact=False, atol=5e-3, rtol=0)


def test_sources_in_memory(reference, field_files, fake_dust, tmp_path):
    _, (_, detected, deblended) = reference

    _, other_detected, other_deblended = run(field_files, tmp_path / 'memory', 12, 6 * u.arcsec,
                                             detect_kwargs=dict(packed=False, keep_sources=True, det_step=None),
                                             deblend_kwargs=dict(n_workers=2))

    sources = other_detected[0]

    assert sources.catalogue is None
    assert len(sources) == len(detected[0].properties)
    assert len(other_deblended) == len(other_deblended.properties) == len(deblended.properties)
    assert os.path.isdir(tmp_path / 'memory' / 'output' / 'deblend' / '1_50_10' / 'sources')
