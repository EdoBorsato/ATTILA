"""
Tests of `attila.tiling.projection`.

The grids are synthetic TAN projections near the Hydra cluster: a
"VST" grid of 0.20" pixels and a "VIRCAM" grid of 0.339" pixels,
rotated by a few degrees. The footprints are ellipses, so the
expected areas are known.
"""
import numpy as np
import pytest

from astropy.wcs import WCS
from photutils.aperture import BoundingBox

from attila.field.astrometry import AstrometricPatch, GridMap
from attila.tiling.projection import (
    compute_edge_distances,
    compute_sky_frames,
    edge_distance_map,
    project_segment,
    project_sources,
)
from attila.tiling.sources import Source, Sources

CENTRE = (159.178, -27.528)


def make_wcs(scale_arcsec, shape, rotation_deg=0.0, crpix=None, crval=CENTRE):
    """Return a TAN WCS with the given pixel scale and rotation."""
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = list(crval)
    wcs.wcs.crpix = [shape[1] / 2, shape[0] / 2] if crpix is None else list(crpix)

    scale = scale_arcsec / 3600.0
    theta = np.deg2rad(rotation_deg)

    wcs.wcs.cd = scale * np.array([[-np.cos(theta), np.sin(theta)],
                                   [np.sin(theta), np.cos(theta)]])

    wcs.pixel_shape = (shape[1], shape[0])

    return wcs


def header_of(wcs, shape):
    """Return a FITS header with the WCS and the image size."""
    header = wcs.to_header()
    header['NAXIS'] = 2
    header['NAXIS1'] = shape[1]
    header['NAXIS2'] = shape[0]

    return header


def ellipse(shape, centre, a, b, angle_deg=30.0):
    """Return a boolean ellipse with semi-axes `a`, `b` in pixels."""
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    theta = np.deg2rad(angle_deg)

    dx, dy = xx - centre[1], yy - centre[0]
    u = dx * np.cos(theta) + dy * np.sin(theta)
    v = -dx * np.sin(theta) + dy * np.cos(theta)

    return (u / a)**2 + (v / b)**2 <= 1


VST_SHAPE = (4000, 4000)
NIR_SHAPE = (2400, 2400)


@pytest.fixture
def grids():
    """A VST-like and a VIRCAM-like grid on the same field."""
    vst = make_wcs(0.20, VST_SHAPE)
    nir = make_wcs(0.339, NIR_SHAPE, rotation_deg=3.0)

    return vst, nir


def test_identity_is_exact():
    wcs = make_wcs(0.20, VST_SHAPE)
    grid_map = GridMap(wcs, wcs)

    segment = ellipse((60, 80), (30, 40), 25, 12)
    box = (1000, 1060, 2000, 2080)

    result = project_segment(segment, box, grid_map)

    rows = np.flatnonzero(segment.any(axis=1))
    cols = np.flatnonzero(segment.any(axis=0))
    expected = segment[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

    assert result.box == (1000 + rows[0], 1000 + rows[-1] + 1, 2000 + cols[0], 2000 + cols[-1] + 1)
    assert np.array_equal(result.coverage, expected.astype(np.float32))
    assert np.array_equal(result.footprint, expected)
    assert result.exact_blocks == 0


def test_integer_shift_is_exact():
    wcs_a = make_wcs(0.20, VST_SHAPE, crpix=(2000, 2000))
    # Same sky, reference pixel moved by (+7, -4): a pixel (y, x) of A
    # is the pixel (y - 4, x + 7) of B.
    wcs_b = make_wcs(0.20, VST_SHAPE, crpix=(2007, 1996))

    segment = ellipse((50, 50), (25, 25), 20, 9)
    box = (500, 550, 800, 850)

    result = project_segment(segment, box, GridMap(wcs_a, wcs_b))

    rows = np.flatnonzero(segment.any(axis=1))
    cols = np.flatnonzero(segment.any(axis=0))

    assert result.box == (500 - 4 + rows[0], 500 - 4 + rows[-1] + 1, 800 + 7 + cols[0], 800 + 7 + cols[-1] + 1)
    assert np.array_equal(result.footprint, segment[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1])


def test_area_is_conserved(grids):
    vst, nir = grids

    segment = ellipse((400, 400), (200, 200), 150, 70)
    box = (1800, 2200, 1700, 2100)

    result = project_segment(segment, box, GridMap(vst, nir), oversampling=4)

    area_vst = segment.sum() * 0.20**2
    area_nir = result.coverage.sum() * 0.339**2

    assert abs(area_nir / area_vst - 1) < 2e-3


def test_coverage_matches_reproject_exact(grids):
    reproject = pytest.importorskip('reproject')

    vst, nir = grids

    segment = ellipse((120, 160), (60, 80), 70, 30)
    y0, x0 = 1900, 1950
    box = (y0, y0 + 120, x0, x0 + 160)

    # `reproject_exact` conserves surface brightness: the value of a
    # target pixel is the mean of the input over its area, which for a
    # 0/1 image is the covered fraction.
    errors = {}

    for oversampling in (2, 8):
        result = project_segment(segment, box, GridMap(vst, nir), oversampling=oversampling)
        ty0, ty1, tx0, tx1 = result.box

        reference, _ = reproject.reproject_exact(
            (segment.astype(float), vst[y0:y0 + 120, x0:x0 + 160]),
            nir[ty0:ty1, tx0:tx1],
            shape_out=(ty1 - ty0, tx1 - tx0),
        )
        reference = np.nan_to_num(reference)

        errors[oversampling] = np.abs(result.coverage - reference)

        assert abs(result.coverage.sum() / reference.sum() - 1) < 5e-3

    # Errors only on the border pixels, and they shrink with sampling.
    assert errors[8].mean() < errors[2].mean()
    assert errors[8].max() < 0.1
    assert errors[2].max() < 0.3


def test_round_trip_fine_coarse_fine(grids):
    vst, nir = grids

    segment = ellipse((300, 300), (150, 150), 120, 60)
    box = (1850, 2150, 1850, 2150)

    there = project_segment(segment, box, GridMap(vst, nir))
    back = project_segment(there.footprint, there.box, GridMap(nir, vst))

    by0, by1, bx0, bx1 = back.box
    canvas = np.zeros(VST_SHAPE, dtype=bool)
    canvas[by0:by1, bx0:bx1] = back.footprint

    original = np.zeros(VST_SHAPE, dtype=bool)
    original[box[0]:box[1], box[2]:box[3]] = segment

    iou = (canvas & original).sum() / (canvas | original).sum()

    assert iou > 0.97


def test_threshold(grids):
    vst, nir = grids

    segment = ellipse((40, 40), (20, 20), 12, 6)
    box = (2000, 2040, 2000, 2040)

    strict = project_segment(segment, box, GridMap(vst, nir), threshold=0.5)
    loose = project_segment(segment, box, GridMap(vst, nir), threshold=0.0)

    assert strict.footprint.sum() < loose.footprint.sum()
    assert loose.footprint.sum() == np.count_nonzero(loose.coverage)


def test_exact_path_agrees_with_affine(grids):
    vst, nir = grids

    segment = ellipse((600, 600), (300, 300), 280, 120)
    box = (1700, 2300, 1700, 2300)

    affine = project_segment(segment, box, GridMap(vst, nir))
    exact = project_segment(segment, box, GridMap(vst, nir, tolerance=0.0))

    assert affine.exact_blocks == 0
    assert exact.exact_blocks > 0
    assert affine.box == exact.box

    # Samples that sit on a pixel edge may fall on either side.
    assert np.mean(affine.coverage != exact.coverage) < 1e-3


def test_large_footprint_uses_blocks(grids):
    vst, nir = grids

    segment = ellipse((1600, 1600), (800, 800), 780, 500)
    box = (1200, 2800, 1200, 2800)

    result = project_segment(segment, box, GridMap(vst, nir))

    assert result.coverage.shape[0] > 256
    assert abs(result.coverage.sum() * 0.339**2 / (segment.sum() * 0.20**2) - 1) < 2e-3


def test_patch_fit_shift():
    rng = np.random.default_rng(1)

    wcs = make_wcs(0.339, NIR_SHAPE)

    x = rng.uniform(50, 2350, 200)
    y = rng.uniform(50, 2350, 200)

    # The image WCS is off by (0.35, -0.20) pixels: the true sky of
    # (x, y) is what the WCS gives at (x + 0.35, y - 0.20).
    ra, dec = wcs.all_pix2world(x + 0.35, y - 0.20, 0)

    x_meas = x + rng.normal(0, 0.03, x.size)
    y_meas = y + rng.normal(0, 0.03, y.size)

    # A few bad matches.
    x_meas[:5] += 3.0

    patch = AstrometricPatch.fit(x_meas, y_meas, ra, dec, wcs, model='shift')

    assert patch.model == 'shift'
    assert patch.n_stars >= 190
    assert np.allclose(patch.offset, [0.35, -0.20], atol=0.01)
    assert np.allclose(patch.matrix, np.eye(2))
    assert patch.rms_arcsec < 0.03


def test_patch_fit_affine():
    rng = np.random.default_rng(2)

    wcs = make_wcs(0.339, NIR_SHAPE)

    theta = np.deg2rad(0.01)
    matrix = 1.0001 * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    offset = np.array([0.4, 0.1])

    x = rng.uniform(50, 2350, 300)
    y = rng.uniform(50, 2350, 300)

    xt, yt = matrix @ np.vstack([x, y]) + offset[:, None]
    ra, dec = wcs.all_pix2world(xt, yt, 0)

    patch = AstrometricPatch.fit(x, y, ra, dec, wcs, model='affine')

    assert np.allclose(patch.matrix, matrix, atol=1e-7)
    assert np.allclose(patch.offset, offset, atol=1e-4)

    # The inverse undoes the correction.
    back_x, back_y = patch.invert(*patch.apply(x, y))
    assert np.allclose(back_x, x) and np.allclose(back_y, y)


def test_patch_needs_enough_stars():
    wcs = make_wcs(0.339, NIR_SHAPE)

    with pytest.raises(ValueError):
        AstrometricPatch.fit([10, 20], [10, 20], [159.0, 159.0], [-27.5, -27.5], wcs, model='affine')

    with pytest.raises(ValueError):
        AstrometricPatch.fit([10], [10], [159.0], [-27.5], wcs, model='rotation')


def test_patch_equals_corrected_wcs(grids):
    vst, nir = grids

    # A shift patch on the target grid is the same as moving its
    # reference pixel by the opposite amount.
    patch = AstrometricPatch(offset=(2.0, -3.0))

    nir_moved = nir.deepcopy()
    nir_moved.wcs.crpix = nir.wcs.crpix - np.array([2.0, -3.0])

    segment = ellipse((80, 80), (40, 40), 30, 15)
    box = (1960, 2040, 1960, 2040)

    with_patch = project_segment(segment, box, GridMap(vst, nir, patch_to=patch))
    moved = project_segment(segment, box, GridMap(vst, nir_moved))

    assert with_patch.box == moved.box
    assert np.mean(with_patch.coverage != moved.coverage) < 1e-3


def test_project_sources(grids):
    vst, nir = grids

    sources = []
    for label, (cy, cx) in enumerate([(1000, 1000), (2000, 2500), (3990, 3990)], start=1):
        segment = ellipse((40, 40), (20, 20), 15, 8)
        y0, x0 = cy - 20, cx - 20

        source = Source(
            segment=segment,
            det_arr=segment.astype(np.float32),
            label=label,
            area=int(segment.sum()),
            bbox=BoundingBox(ixmin=x0, ixmax=x0 + 40, iymin=y0, iymax=y0 + 40),
            previous_label=0,
        )
        source.cell_id = 1234
        source.peak = (cy, cx)
        sources.append(source)

    catalogue = Sources(sources, header_of(vst, VST_SHAPE))

    projected = project_sources(catalogue, header_of(nir, NIR_SHAPE))

    assert len(projected) == 3
    assert projected.projected_from is catalogue.header
    assert [s.label for s in projected] == [1, 2, 3]

    for new in projected.sources:
        bbox = new.bbox
        assert 0 <= bbox.iymin <= bbox.iymax <= NIR_SHAPE[0]
        assert 0 <= bbox.ixmin <= bbox.ixmax <= NIR_SHAPE[1]
        assert new.segment.shape == (bbox.iymax - bbox.iymin, bbox.ixmax - bbox.ixmin)
        assert new.coverage.shape == new.segment.shape
        assert new.area == np.count_nonzero(new.segment)
        assert new.det_arr is None
        assert new.cell_id == 1234

    # The first two sources are inside the NIR image, and their peaks
    # land inside their boxes on the target grid.
    for new in projected.sources[:2]:
        assert new.coverage_lost == 0
        assert new.bbox.iymin <= new.peak[0] < new.bbox.iymax
        assert new.bbox.ixmin <= new.peak[1] < new.bbox.ixmax

    # The third sits on the corner of the VST image, outside the
    # rotated NIR image: it is kept, with an empty footprint.
    outside = projected.sources[2]
    assert outside.coverage_lost == 1
    assert outside.area == 0 and outside.segment.size == 0
    assert outside.coverage_area > 0


def make_catalogue(wcs, n=40, seed=3):
    """Return a catalogue of ellipses of various sizes on a grid."""
    rng = np.random.default_rng(seed)

    sources = []
    for label in range(1, n + 1):
        b = float(rng.uniform(3, 40))
        a = b * float(rng.uniform(1, 3))
        side = int(2 * a) + 4

        segment = ellipse((side, side), (side // 2, side // 2), a, b, float(rng.uniform(0, 180)))
        y0, x0 = (int(v) for v in rng.integers(300, 3700 - side, 2))

        source = Source(segment, None, label, int(segment.sum()),
                        BoundingBox(ixmin=x0, ixmax=x0 + side, iymin=y0, iymax=y0 + side))
        source.peak = (y0 + side // 2, x0 + side // 2)
        sources.append(source)

    return Sources(sources, header_of(wcs, VST_SHAPE))


def test_sky_frames_are_computed_once_and_reused(grids):
    vst, nir = grids

    catalogue = make_catalogue(vst)

    assert compute_sky_frames(catalogue) == len(catalogue)
    frames = [source.sky_frame for source in catalogue.sources]

    # Already there: nothing to do, and a projection does not redo it.
    assert compute_sky_frames(catalogue) == 0
    project_sources(catalogue, header_of(nir, NIR_SHAPE))
    assert all(source.sky_frame is frame for source, frame in zip(catalogue.sources, frames))

    # Slices share the source objects, hence the frames.
    assert catalogue[5:10].sources[0].sky_frame is frames[5]

    # The frame maps the box centre to the origin of its tangent plane.
    for source in catalogue.sources:
        frame = source.sky_frame
        cx = (source.bbox.ixmin + source.bbox.ixmax - 1) / 2
        cy = (source.bbox.iymin + source.bbox.iymax - 1) / 2

        assert np.allclose(frame.affine @ [cx, cy, 1.0], 0.0, atol=1e-3)
        assert frame.residual < 1e-3


def test_batched_path_matches_per_source_path(grids):
    vst, nir = grids

    catalogue = make_catalogue(vst)
    header_nir = header_of(nir, NIR_SHAPE)

    batched = project_sources(catalogue, header_nir)
    grid_map = GridMap(vst, nir)

    for original, new in zip(catalogue.sources, batched.sources):
        box = (original.bbox.iymin, original.bbox.iymax, original.bbox.ixmin, original.bbox.ixmax)
        single = project_segment(original.segment, box, grid_map)

        assert (new.bbox.iymin, new.bbox.iymax, new.bbox.ixmin, new.bbox.ixmax) == single.box
        # Samples that sit on a pixel edge may fall on either side.
        assert np.mean(new.coverage != single.coverage) < 5e-3
        assert abs(new.coverage.sum() - single.coverage.sum()) <= 0.02 * single.coverage.sum() + 0.1


def test_batched_path_with_patches(grids):
    vst, nir = grids

    catalogue = make_catalogue(vst, n=15)

    patch_from = AstrometricPatch(offset=(0.4, -0.3))
    patch_to = AstrometricPatch(matrix=[[1.0, 1e-5], [-1e-5, 1.0]], offset=(-1.2, 0.7))

    batched = project_sources(catalogue, header_of(nir, NIR_SHAPE), patch_from=patch_from, patch_to=patch_to)
    grid_map = GridMap(vst, nir, patch_from, patch_to)

    for original, new in zip(catalogue.sources, batched.sources):
        box = (original.bbox.iymin, original.bbox.iymax, original.bbox.ixmin, original.bbox.ixmax)
        single = project_segment(original.segment, box, grid_map)

        assert (new.bbox.iymin, new.bbox.iymax, new.bbox.ixmin, new.bbox.ixmax) == single.box
        assert np.mean(new.coverage != single.coverage) < 5e-3


def test_fallback_when_not_affine(grids):
    vst, nir = grids

    catalogue = make_catalogue(vst, n=10)

    # A zero tolerance sends every source through the block path,
    # which must give the same result as the batched path.
    fast = project_sources(catalogue, header_of(nir, NIR_SHAPE))
    slow = project_sources(catalogue, header_of(nir, NIR_SHAPE), tolerance=0.0)

    for a, b in zip(fast.sources, slow.sources):
        assert (a.bbox.iymin, a.bbox.iymax, a.bbox.ixmin, a.bbox.ixmax) == (b.bbox.iymin, b.bbox.iymax, b.bbox.ixmin, b.bbox.ixmax)
        assert np.mean(a.coverage != b.coverage) < 5e-3
        assert a.peak == b.peak


def test_sources_project_to(grids):
    vst, nir = grids

    catalogue = make_catalogue(vst, n=8)
    header_nir = header_of(nir, NIR_SHAPE)

    via_method = catalogue.project_to(header_nir, threshold=0.3)
    via_function = project_sources(catalogue, header_nir, threshold=0.3)

    for a, b in zip(via_method.sources, via_function.sources):
        assert np.array_equal(a.segment, b.segment)
        assert np.array_equal(a.coverage, b.coverage)


def irregular(shape, seed):
    """Return a blob with holes and thin parts, from smoothed noise."""
    from scipy import ndimage

    rng = np.random.default_rng(seed)
    field = ndimage.gaussian_filter(rng.normal(size=shape), 4)

    blob = field > 0.02
    labels, _ = ndimage.label(blob)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0

    return labels == np.argmax(sizes)


@pytest.mark.parametrize('scale, rotation', [(0.339, 3.0), (2.75, 10.0), (0.10, 45.0)])
def test_edge_sampling_is_exact(scale, rotation):
    vst = make_wcs(0.20, VST_SHAPE)
    target = make_wcs(scale, (int(4000 * 0.20 / scale), int(4000 * 0.20 / scale)), rotation_deg=rotation)
    grid_map = GridMap(vst, target)

    for seed in range(4):
        segment = irregular((180, 150), seed)
        box = (1900, 2080, 1950, 2100)

        fast = project_segment(segment, box, grid_map)

        # A map of zeros puts every pixel on the edge: all are sampled.
        full = project_segment(segment, box, grid_map, edge_distance=np.zeros(segment.shape, np.uint8), edge_pad=0)

        assert fast.box == full.box
        assert np.array_equal(fast.coverage, full.coverage)


def test_edge_distance_map():
    segment = np.zeros((7, 9), dtype=bool)
    segment[1:6, 2:8] = True

    distance = edge_distance_map(segment, pad=3)

    assert distance.shape == (13, 15) and distance.dtype == np.uint8
    # Centre of the 5 x 6 rectangle: 3 pixels from the first one out.
    assert distance[3 + 3, 3 + 4] == 3
    # A pixel on the border of the footprint, and one just outside.
    assert distance[3 + 1, 3 + 2] == 1
    assert distance[3 + 0, 3 + 2] == 1
    # Corners of the padded box, far from the footprint.
    assert distance[0, 0] == int(np.floor(np.hypot(4, 5)))

    assert (edge_distance_map(np.zeros((4, 4)), pad=2) == 255).all()


def test_edge_maps_are_cached(grids):
    vst, nir = grids

    catalogue = make_catalogue(vst, n=12)

    assert compute_edge_distances(catalogue) == 12
    maps = [source.edge_distance for source in catalogue.sources]

    first = project_sources(catalogue, header_of(nir, NIR_SHAPE))
    assert compute_edge_distances(catalogue) == 0
    assert all(source.edge_distance is m for source, m in zip(catalogue.sources, maps))

    # Same result with every pixel sampled.
    for source in catalogue.sources:
        source.edge_distance = np.zeros(source.segment.shape, np.uint8)
        source.edge_pad = 0

    full = project_sources(catalogue, header_of(nir, NIR_SHAPE))

    for a, b in zip(first.sources, full.sources):
        assert np.array_equal(a.coverage, b.coverage)


def test_image_edge_maps_are_lower_bounds(grids):
    # Touching and overlapping irregular footprints: the maps of the
    # 'image' method never exceed the per-footprint ones, and the
    # projections are the same.
    vst, nir = grids

    sources = []
    corners = [(1000, 1000), (1000, 1100), (1090, 1040), (1500, 900), (1530, 930), (2000, 2500)]
    for label, (y, x) in enumerate(corners, start=1):
        segment = irregular((120, 110), label)
        sources.append(Source(segment, None, label, int(segment.sum()),
                              BoundingBox(x, x + segment.shape[1], y, y + segment.shape[0])))
    catalogue = Sources(sources, header_of(vst, VST_SHAPE))

    exact = Sources([Source(s.segment, None, s.label, s.area, s.bbox) for s in sources], catalogue.header)
    assert compute_edge_distances(exact, method='segment') == len(sources)
    assert compute_edge_distances(catalogue, method='image', tile=64) == len(sources)

    for a, b in zip(catalogue.sources, exact.sources):
        assert a.edge_distance.shape == b.edge_distance.shape and a.edge_pad == b.edge_pad
        assert np.all(a.edge_distance <= b.edge_distance)
        # Inside a footprint, at most ~1.4 times smaller and 1 pixel.
        inside = np.pad(a.segment, a.edge_pad)
        assert np.all(a.edge_distance[inside] >= np.floor((b.edge_distance[inside] - 1) / np.sqrt(2)))

    target = header_of(nir, NIR_SHAPE)
    for a, b in zip(project_sources(catalogue, target).sources, project_sources(exact, target).sources):
        assert np.array_equal(a.coverage, b.coverage)
