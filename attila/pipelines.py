"""
Template of the three stages of the ATTILA detection pipeline.

The module chains the building blocks of the package into three
functions, each taking the output of the previous one:

1. `combine` defines the detection array: the signal-to-noise map of
   the summed bands of the field (g + r), smoothed with a Gaussian
   kernel. It is computed tile by tile, when the tile is detected.
2. `detect` segments the detection array tile by tile, on the HEALPix
   cells of the tiling, assigns every source to the cell of its peak,
   computes the Galactic extinction and the photometric properties of
   the sources and writes them to `./output/detection/`.
3. `deblend` splits the blended sources with `photutils`, measures the
   deblended sources again and writes them to `./output/deblend/`.

The signatures are such that the stages can be chained as
`deblend(*detect(*combine(field, tiling)))`.

The stages work cell by cell and hand over a catalogue file, not the
sources: the data in memory are those of the tiles being processed,
whatever the size of the field.

The stages work on one dataset, a set of images on one pixel grid
(`attila.field.field.Dataset`): the one of the field or, for a field
with several, the one chosen with `Field.select`. The dataset gives
the bands that are summed and can give the width of the kernel on the
sky; its catalogues are written to `./output/` for the main dataset
and to `./output/<name>/` for the others.

The functions are a reference implementation: the parameters of the
detection (kernel width, threshold, minimum area, deblending levels)
are keyword arguments whose defaults are those of the template, the
extinction is computed for the bands g and r with the SDSS filter
curves unless the dataset names its own, and the output folder is
relative to the current working directory.
"""

from attila.field.field import Field

import numpy as np
import pandas as pd

from astropy.wcs import WCS

from functools import partial

from attila.tiling.tilingrid import Tiling
from attila.utils.image_utils import gaussian_smooth
from attila.tiling.tiles import ConvolutionTile, BaseTile
from attila.detection.detection import segment, LazyDetectionArray, detect_in_cells
from attila.tiling.sources import Sources, _same_grid, read_catalogue, read_pack, write_catalogue, write_pack
from attila.properties.extinction import Extinction
from attila.properties.properties import Properties

from tqdm import tqdm

import warnings
from photutils.segmentation import SegmentationImage

import os

from attila import attila_logger

from typing import Dict

from attila.deblending.deblending import deblend as photutils_deblend
from multiprocessing import Pool, get_all_start_methods, get_context

from astropy.io import fits
from multiprocessing.pool import ThreadPool
from os import path


def _measure_sources(sources, field, ext, same_grid, order):
    """
    Measure the sources of one cell.

    The images of the sources are cut from the images of the field,
    the extinction of the grid is assigned and the measurements of
    `Properties` are run. The image cutouts are then released.

    Parameters
    ----------
    sources : Sources
        The sources of the cell, each with its `cell_id`.
    field : Field
        The field with the images of the bands.
    ext : Extinction
        The extinction object, with the grid already computed.
    same_grid : bool
        Whether the images have the pixel grid of the sources (see
        `Source.get_data`).
    order : int
        The HEALPix order of the tiling, written in the table.

    Returns
    -------
    pandas.DataFrame
        The table of the measurements, one row per source, with the
        extra columns `healpix_order` and `healpix_cell`.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        for source in sources:
            source.get_data(field.multibandimages, sources.wcs, same_grid=same_grid)

        props = Properties(sources, field)
        props.A = ext.apply_grid_to_sources(sources)

        table = props._table()

    table['healpix_order'] = order
    table['healpix_cell'] = [source.cell_id for source in sources]

    # The images are cut again where they are needed.
    for source in sources:
        del source.data

    return table


def _pack_record(pack_file, sources):
    """
    Describe a packed file for the catalogue.

    Parameters
    ----------
    pack_file : str
        The path of the file.
    sources : iterable of Source
        The sources it holds, all of the same cell.

    Returns
    -------
    dict
        The path, the cell, the number of sources and the area of
        the largest one, which the deblending uses to take the
        heaviest files first.
    """
    sources = list(sources)

    return {
        'path': pack_file,
        'cell_id': int(sources[0].cell_id),
        'n_sources': len(sources),
        'max_area': int(max(source.area for source in sources)),
    }


# Filter curves of the template, for a dataset of the bands g and r.
_TEMPLATE_FILTERS = {'g': 'SLOAN_SDSS.g', 'r': 'SLOAN_SDSS.r'}


def _output_root(field):
    """
    Return the folder the stages write in for the dataset of a field.

    Parameters
    ----------
    field : Field
        The field given to the stage.

    Returns
    -------
    str
        `./output` for the main dataset and `./output/<name>` for the
        others, so that the catalogues of the datasets do not mix.
    """
    name = field.dataset.name

    return './output' if name == field.main_dataset else f'./output/{name}'


def _extinction_filters(field):
    """
    Return the filter curves used for the extinction of a field.

    Parameters
    ----------
    field : Field
        The field given to the stage.

    Returns
    -------
    list of str
        The filters of the dataset (`Dataset.filters`) or, for bands
        named g and r, the SDSS curves of the template.

    Raises
    ------
    ValueError
        If the dataset gives no filters and has other bands.
    """
    dataset = field.dataset

    if dataset.filters is not None:
        return list(dataset.filters)

    if any(band not in _TEMPLATE_FILTERS for band in field.bands):
        raise ValueError(
            f"The dataset '{dataset.name}' has the bands {field.bands}: give the names of "
            "their filter curves in `Dataset.filters`."
        )

    return [_TEMPLATE_FILTERS[band] for band in field.bands]


def combine(field: Field, tiling: Tiling, sigma: float = 2.0, n_workers: int = 4, lazy: bool = True):
    """
    Define the smoothed signal-to-noise detection array of the field.

    For a box of the image, the cutouts of the images and of the
    noise maps of the dataset of the field (`Field.dataset`) are
    combined into the signal-to-noise ratio of their sum
    (`Dataset.signal_to_noise`); for a field with the bands g and r,

        S/N = (g + r) / sqrt(noise_g^2 + noise_r^2)

    which is then smoothed with a Gaussian kernel
    (`attila.utils.image_utils.gaussian_smooth`, which ignores the
    invalid pixels) to enhance faint extended sources. The bands that
    are summed, their weights and the width of the kernel on the sky
    are the detection recipe of the dataset; by default all its bands
    are summed with weight 1.

    By default the array is not computed here: a
    `LazyDetectionArray` is returned, which computes the piece that
    is requested, reading only that part of the images. The
    detection asks for the tile of one cell at a time, so it holds in
    memory one cutout per worker instead of the whole field. A piece
    is computed on a box enlarged by the half-size of the kernel, so
    its values are those of the array smoothed in one piece: the
    detection array does not depend on the tiling.

    The detection array is registered in the tiling as a new band,
    the detection band of the dataset (`'gr'` for a field with the
    bands g and r), with the header of the first band that is summed.
    This creates a new `Tiling` object with the same order and margin
    and remakes its tiles; the tiling given in input is not modified.
    The tiling can be that of another dataset, on another pixel
    grid: the bands of this dataset are then registered too, the
    cells kept are those covered by both, and the sources get the
    cell identifiers of that tiling.

    Parameters
    ----------
    field
        The field with the images and the noise maps, in counts: a
        field with one dataset, or the field of one dataset
        (`Field.select`).
    tiling
        The tiling of the field. Only its definition (headers, order,
        margin, selection of the cells) is used: the tiles are remade
        when the detection band is added.
    sigma
        The standard deviation of the Gaussian kernel in pixels. It
        is used when the detection recipe of the dataset gives no
        width on the sky.
    n_workers
        The number of threads, used only if `lazy` is `False`.
    lazy
        If `False` the full array is computed now, tile by tile
        (`Tiling.tile_to_mosaic`), and kept in memory, which is faster
        for a field that fits in it. The pixels that belong to no
        tile are then 0.

    Returns
    -------
    output_detarray_dict : dict
        The detection array, as
        `{band: {'detection_array': array}}` with the detection band
        of the dataset, with the lazy or the full array. It has the
        shape of the images, axis order
        (y, x), and is in units of sigma (dimensionless
        signal-to-noise).
    field : Field
        The input field, unchanged.
    tiling : Tiling
        The new tiling, with the detection band added.
    """

    attila_logger.logger.info("starting the preprocessing to compute the desired detection array")

    dataset = field.dataset
    images = dataset.images

    # The bands that are summed and the name of the detection band.
    bands = dataset.detection['bands']
    det_band = dataset.detection_band

    # The width given on the sky by the dataset comes first.
    sigma = dataset.sigma_pixels(default=sigma)

    # A dataset detected on the tiling of another one: its bands are
    # registered first, with their own grid.
    for band in bands:
        if band not in tiling.header_dict:
            tiling = tiling.add_band(band, images[band].header)

    tiling = tiling.add_band(det_band, images[bands[0]].header)

    input_dict = {band: {'data': images[band].data, 'noise': images[band].noise} for band in bands}

    # Smoothing function: a Gaussian with a sigma of `sigma` pixels.
    smooth = partial(gaussian_smooth, sigma=sigma)

    def piece(box):
        """Compute the detection array on a box of the image."""
        # Cutouts of the data and noise of the bands on the box.
        combine_tile = tiling.get_box_data(box, BaseTile, input_dict)

        data, noise = (
            {band: np.asarray(combine_tile.data2D[band][name], dtype=np.float32) for band in bands}
            for name in ('data', 'noise')
        )

        # Sum of the bands over its noise, added in quadrature.
        snr = dataset.signal_to_noise(data, noise)

        convolve_tile = ConvolutionTile(
            shape=combine_tile.shape,
            overlap=combine_tile.overlap,
            bands=[det_band],
            index=combine_tile.index
        )

        # The S/N tile inherits the WCS of the cutout of the first band.
        convolve_tile.add_data(
            band = det_band,
            key = 'detection_array',
            arr = snr,
            reg = combine_tile.reg[bands[0]]['data']
        )

        convolve_tile.apply_convolution_function(
            band = det_band,
            convolution_function = smooth
        )

        return convolve_tile.data2D[det_band]['detection_array'].astype(np.float32, copy=False)

    # Half-size of the kernel: the margin that makes the smoothed
    # values independent of the box.
    detection_array = LazyDetectionArray(
        shape = dataset.shape,
        function = piece,
        margin = int(np.ceil(4 * sigma)) + 1
    )

    if not lazy:
        output_detarray_dict = {
            det_band: {
                'detection_array': np.zeros(detection_array.shape, dtype=np.float32),
            }
        }

        def run(i):
            """Compute the tile of a cell and write it in the array."""
            convolve_tile = tiling.get_tile_data(
                index = i,
                Tile = ConvolutionTile,
                input_dict = {det_band: {'detection_array': detection_array}},
                margin_pixels = 0
            )

            tiling.tile_to_mosaic(
                tile = convolve_tile,
                band = det_band,
                output_dict = output_detarray_dict
            )

        with ThreadPool(n_workers) as pool:
            list(tqdm(pool.imap(run, range(len(tiling.cell_ids))), total=len(tiling.cell_ids)))

    else:
        output_detarray_dict = {det_band: {'detection_array': detection_array}}

    attila_logger.logger.info("Convolution and combination done.")

    return output_detarray_dict, field, tiling


def detect(
        output_detarray_dict: Dict,
        field: Field,
        tiling: Tiling,
        threshold = 1,
        nconn = 100,
        n_workers: int = 4,
        backend: str = 'processes',
        keep_sources: bool = False,
        det_step: float = 1e-3,
        packed: bool = True,
    ):
    """
    Detect the sources on the detection array and measure them.

    The cells of the tiling are processed independently
    (`attila.detection.detection.detect_in_cells`). For every cell,
    a worker performs these steps:

    1. Segmentation. The tile of the cell is taken from the detection
       array, which computes it at this point if it is lazy, and
       segmented with `attila.detection.detection.segment`: a source
       is a group of at least `nconn` connected pixels above
       `threshold` (in units of sigma, since the array is a
       signal-to-noise map); the holes of the segments are closed
       (`fill=True`) and the segments that touch each other are
       merged (`merge_touching=True`).
    2. Ownership. The sources whose peak lies in the cell are kept;
       the others belong to the neighbouring cells, which see them
       too. Nothing is mosaicked or relabelled.
    3. Extinction. Every source takes the Galactic extinction in the
       g and r SDSS filters of the region that contains its centre
       (`Extinction.apply_grid_to_sources`). The grid is computed
       once (`Extinction.compute_extinction_from_tiling`) on the
       cells of `extinction_tiling`, a dedicated tiling of order 10
       (3.4 arcmin), or of the order of the tiling if it is finer,
       since the reddening varies on scales smaller than the
       detection tiles.
    4. Properties. The image cutouts of the sources are extracted
       from the images of the field and the measurements of
       `Properties` are run, with the extinction of step 3. The
       cutouts and the tile are then released.

    The sources of the cell and their table are then saved in
    `./output/detection/<threshold>_<nconn>/` before the next cell
    is taken. The sources cut by a cutout are detected again on a
    box that contains them and handled in the same way, one at a
    time. The data in memory are therefore one cutout per worker,
    whatever the size of the field.

    The table has the two extra columns `healpix_order` and
    `healpix_cell`. The sources do not depend on the order or on the
    margin of the tiling; only the grid of the extinction follows
    the order, when it is finer than 10.

    The filter curves are read from the `synphot_filters` folder of
    the repository, and the SFD dust map from the `data_dir` of the
    `dustmaps` configuration, or from the `dustmaps` folder of the
    repository when that is not set (see `Extinction`).

    Parameters
    ----------
    output_detarray_dict
        The detection array, as
        `{band: {'detection_array': array}}`, as returned by
        `combine`. Its key is the detection band.
    field
        The field with the images of the bands, in counts. It must
        have the attribute `zpt` required by `Properties`.
    tiling
        The tiling returned by `combine`, which includes the
        detection band.
    threshold
        The detection threshold, in units of sigma.
    nconn
        The minimum number of connected pixels of a source.
    n_workers
        The number of workers.
    backend
        `'processes'` or `'threads'`, see `detect_in_cells`. The
        measurements only run in parallel with processes.
    keep_sources
        If `False` (default) nothing is kept in memory: the returned
        container has no sources, only the table (`properties`) and
        the path of the catalogue file (`catalogue`), from which the
        next stage, or `Sources.load_light`, reads them. If `True`
        the sources are also returned, with their segments and
        detection cutouts; their images are views of the images of
        the field.
    det_step
        The relative step of the terraces of the detection cutouts
        stored in the sources (`detect_in_cells`); None keeps the
        exact values. With the default of 0.1% the deblending finds
        the same number of children and the files are about four
        times smaller.
    packed
        If `True` the sources are saved in one compressed file per
        cell, in the `cells` sub-folder (`write_pack`), declared by
        a catalogue file; if `False` in three files per source, in
        the `sources` sub-folder.

    Returns
    -------
    sources : Sources
        The detected sources (see `keep_sources`), with their
        `properties` table and, if `packed`, the path of their
        `catalogue` file.
    ext : Extinction
        The extinction object, holding the grid of extinction values.
    field : Field
        The input field, unchanged.
    tiling : Tiling
        The input tiling, unchanged.
    threshold : int
        The detection threshold that was used, in units of sigma.
    nconn : int
        The minimum number of connected pixels that was used.
    """

    attila_logger.logger.info(f"The detection will done with: nconn = {nconn} and threshold = {threshold}")

    # The detection band is the one `combine` registered.
    det_band = next(iter(output_detarray_dict))

    # Touching segments are merged, so that a group of connected
    # detected pixels is one source whatever the tile it is seen in.
    detection_function = partial(
        segment,
        nconn = nconn,
        threshold = threshold,
        fill = True,
        merge_touching = True
        )

    extinction_tiling = Tiling(
        header_dict = tiling.header_dict,
        order = max(tiling.order, 10)
    )
    extinction_tiling.make_tiles()

    attila_logger.logger.info("Compute the extinction on the grid...")

    ext = Extinction(
        field = field,
        extinction_map_name = 'sfd',
        bands = _extinction_filters(field),
        )

    ext.compute_extinction_from_tiling(coord_list=extinction_tiling.centres,
                                    regions=extinction_tiling.polygons)

    images = field.multibandimages
    header = tiling.header_dict[det_band]

    same_grid = _same_grid(images, header, WCS(header))

    measure = partial(_measure_sources, field=field, ext=ext, same_grid=same_grid, order=tiling.order)

    output = f'{_output_root(field)}/detection/{threshold}_{nconn}'
    os.makedirs(path.join(output, 'cells' if packed else 'sources'), exist_ok=True)

    tables, kept, packs = [], [], []

    # Number of files written for each cell: the sources that were
    # cut by a cutout arrive after those of their cell.
    n_files = {}

    def sink(sources, table):
        """Save the sources of one cell; runs in this process."""
        table['label'] = [source.label for source in sources]
        tables.append(table)

        if packed:
            cell_id = sources.sources[0].cell_id
            part = n_files[cell_id] = n_files.get(cell_id, 0) + 1

            pack_file = write_pack(
                path.join(output, 'cells', f'cell_{cell_id}_{part}'),
                sources,
                threshold = None if det_step is None else threshold,
                step = det_step
            )

            packs.append(_pack_record(pack_file, sources))
        else:
            for source in sources:
                source.save_light(path.join(output, 'sources', f'source_{source.previous_label}_{source.label}'))

        if keep_sources:
            kept.extend(sources.sources)

    attila_logger.logger.info("Detect, measure and save the sources cell by cell...")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        detect_in_cells(
            det_arr = output_detarray_dict[det_band]['detection_array'],
            tiling = tiling,
            band = det_band,
            detection_function = detection_function,
            n_workers = n_workers,
            threshold = threshold,
            backend = backend,
            measure = measure,
            sink = sink,
            det_step = det_step
        )

    sources = Sources(kept, header)

    if keep_sources:
        for source in sources:
            source.get_data(images, sources.wcs, same_grid=same_grid)

    if tables:
        sources.properties = pd.concat(tables, ignore_index=True)

    if packed:
        # Declare the files that were written: the next stage reads
        # them from this list.
        sources.catalogue = write_catalogue(
            output,
            packs,
            header,
            properties = getattr(sources, 'properties', None),
            threshold = threshold,
            nconn = nconn,
            det_step = det_step,
            healpix_order = tiling.order
        )
    else:
        if tables:
            sources.properties.to_csv(path.join(output, 'properties.csv'))

        header.tofile(path.join(output, 'header.hdr'), overwrite=True)

    attila_logger.logger.info("All done!")

    return sources, ext, field, tiling, threshold, nconn


def _deblend_source(source, nlevels, contrast=1/8., npixels=5):
    """
    Deblend one source and attach the result to it.

    The function is defined at module level so that it can be sent to
    the worker processes of a `multiprocessing.Pool`.

    Parameters
    ----------
    source : Source
        The source to deblend.
    nlevels : int
        The number of multi-threshold levels.

    Returns
    -------
    Source
        The same source, with the deblended segmentation image in its
        attribute `deblend`.
    """

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        source.deblend = photutils_deblend(
            detection_array=np.asarray(source.det_arr, dtype=np.float32),
            segmap=SegmentationImage(source.label*source.segment.astype(int)),
            nlevels=nlevels,
            contrast=contrast,
            npixels=npixels,
        )
        return source


# The arguments of the worker processes of `_deblend_catalogue`, which
# inherit them when forked.
_SHARED_DEBLEND = None


def _deblend_pack(record):
    """
    Deblend, measure and save the sources of one packed file.

    The function runs in a worker process. It reads the file,
    deblends its sources one by one, replaces those that are divided
    by their children, measures the result and writes it to a packed
    file with the same name in the output folder. Nothing but the
    table goes back to the main process.

    A child belongs to the cell of its parent. Its detection cutout
    is zero outside its own footprint, and its peak is the highest
    pixel of the detection array on its footprint.

    Parameters
    ----------
    record : dict
        The entry of the packed file in the catalogue.

    Returns
    -------
    table : pandas.DataFrame
        The measurements of the deblended sources of the file.
    record : dict
        The entry of the file that was written.
    """
    shared = _SHARED_DEBLEND

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        parents = Sources(read_pack(record['path']), shared['header'])

        for source in parents:
            _deblend_source(source, shared['nlevels'], shared['contrast'], shared['npixels'])

        deblended = Sources.from_deblend(parents)

    cell_of = {source.label: source.cell_id for source in parents}

    for source in deblended:
        if hasattr(source, 'deblend'):
            # Not divided: the parent itself.
            del source.deblend
            continue

        source.cell_id = cell_of[source.previous_label]
        source.det_arr = np.where(source.segment, source.det_arr, 0).astype(np.float32)

        peak_y, peak_x = np.unravel_index(
            np.argmax(np.where(source.segment, source.det_arr, -np.inf)), source.segment.shape
        )

        source.peak = (int(source.bbox.iymin + peak_y), int(source.bbox.ixmin + peak_x))

    table = _measure_sources(deblended, shared['field'], shared['ext'], shared['same_grid'], shared['order'])

    name = path.basename(record['path']).split('.')[0]

    pack_file = write_pack(
        path.join(shared['output'], 'cells', name),
        deblended,
        threshold = None if shared['det_step'] is None else shared['threshold'],
        step = shared['det_step']
    )

    return table, _pack_record(pack_file, deblended)


def _deblend_catalogue(
        sources: Sources,
        ext: Extinction,
        field: Field,
        tiling: Tiling,
        threshold,
        nconn,
        nlevels: int = 10,
        contrast: float = 1 / 8.,
        n_workers: int = 8,
        keep_sources: bool = False,
        npixels: int = 5,
        output: str = None,
    ):
    """
    Deblend a packed detection catalogue, one file at a time.

    The function does not receive the sources: it reads the catalogue
    file of the detection (`sources.catalogue`), which declares the
    packed files and the area of the largest source of each. Every
    file is a task of a pool of forked worker processes
    (`_deblend_pack`), which reads it, deblends and measures its
    sources and writes the result in the output folder; the files
    with the largest sources are taken first. The main process only
    collects the tables.

    The data in memory are therefore the sources of one file per
    worker, whatever the size of the field. No source is sent
    between processes.

    The parameters and the returned value are those of `deblend`.
    """
    global _SHARED_DEBLEND

    attila_logger.logger.info("deblending the data...")

    catalogue = read_catalogue(sources.catalogue)

    header = fits.Header.fromfile(catalogue['header'])

    if output is None:
        output = f'{_output_root(field)}/deblend/{threshold}_{nconn}_{nlevels}'

    os.makedirs(path.join(output, 'cells'), exist_ok=True)

    # The files with the largest sources first: they take most of
    # the time, and none of them should start late.
    records = sorted(catalogue['packs'], key=lambda record: -record['max_area'])

    _SHARED_DEBLEND = dict(
        header = header,
        field = field,
        ext = ext,
        same_grid = _same_grid(field.multibandimages, header, WCS(header)),
        order = tiling.order,
        nlevels = nlevels,
        contrast = contrast,
        npixels = npixels,
        output = output,
        threshold = catalogue.get('threshold'),
        det_step = catalogue.get('det_step'),
    )

    try:
        if n_workers > 1 and 'fork' in get_all_start_methods():
            with get_context('fork').Pool(n_workers) as pool:
                results = list(tqdm(pool.imap(_deblend_pack, records, chunksize=1), total=len(records)))
        else:
            results = [_deblend_pack(record) for record in tqdm(records)]
    finally:
        _SHARED_DEBLEND = None

    properties = pd.concat([table for table, _ in results], ignore_index=True)

    # Catalogue order: the parents by label, each followed by its
    # children.
    parent = np.where(properties['previous_label'] > 0, properties['previous_label'], properties['label'])

    properties = properties.iloc[np.lexsort((properties['label'], parent))].reset_index(drop=True)

    catalogue_file = write_catalogue(
        output,
        [record for _, record in results],
        header,
        properties = properties,
        threshold = catalogue.get('threshold'),
        nconn = nconn,
        det_step = catalogue.get('det_step'),
        healpix_order = tiling.order,
        nlevels = nlevels,
        contrast = contrast
    )

    if keep_sources:
        deblended_sources = Sources.load_light(output)
    else:
        deblended_sources = Sources([], header)

    deblended_sources.properties = properties
    deblended_sources.catalogue = catalogue_file

    attila_logger.logger.info("All done!")

    return deblended_sources


def _deblend_sources(
        sources: Sources,
        ext: Extinction,
        field: Field,
        threshold,
        nconn,
        nlevels: int = 10,
        contrast: float = 1 / 8.,
        n_workers: int = 8,
        npixels: int = 5,
        output: str = None,
    ):
    """
    Deblend sources that are held in memory.

    The sources are sent to a pool of worker processes and come back
    with their deblended segmentation; the result is measured and
    saved with `Sources.save_light`, in three files per source.

    The parameters and the returned value are those of `deblend`.
    """
    attila_logger.logger.info("deblending the data...")

    if output is None:
        output = f'{_output_root(field)}/deblend/{threshold}_{nconn}_{nlevels}'

    # The largest sources take most of the time: they are handed out
    # first, one at a time, so that none of them starts late or waits
    # behind another one. The order of the catalogue is then restored.
    order = sorted(range(len(sources)), key=lambda index: -sources.sources[index].area)

    deblend_function = partial(_deblend_source, nlevels=nlevels, contrast=contrast, npixels=npixels)

    with Pool(processes=n_workers) as pool:
        deblended = list(tqdm(
            pool.imap(deblend_function, [sources.sources[index] for index in order], chunksize=1),
            total=len(sources)
        ))

    for index, source in zip(order, deblended):
        sources.sources[index] = source

    deblended_sources = Sources.from_deblend(sources)

    A_lambda = ext.apply_grid_to_sources(deblended_sources)

    attila_logger.logger.info("Load the data")

    deblended_sources.get_data(field.multibandimages)

    props = Properties(deblended_sources, field)
    props.A = A_lambda

    attila_logger.logger.info("Compute the properties of the sources...")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        deblended_sources = props.detection_properties(n_workers=4)

    attila_logger.logger.info("All done! Outputting the detection results...")

    os.makedirs(output, exist_ok=True)

    deblended_sources.save_light(output)

    return deblended_sources


def deblend(
        sources: Sources,
        ext: Extinction,
        field: Field,
        tiling: Tiling,
        threshold: int,
        nconn: int,
        nlevels: int = 10,
        contrast: float = 1 / 8.,
        n_workers: int = 8,
        keep_sources: bool = False,
        npixels: int = 5,
        output: str = None,
    ):
    """
    Deblend the detected sources and measure the deblended ones.

    The stage reads the catalogue file of the detection
    (`sources.catalogue`), which declares the packed files of the
    cells. Every file is a task of a pool of worker processes, which
    performs these steps:

    1. Deblending. Every source of the file is deblended on the
       cutout of its detection array with
       `attila.deblending.deblending.deblend` (the multi-threshold
       and watershed algorithm of `photutils`). The segmentation
       given to the deblender contains the segment of the source
       alone, with its label.
    2. Sources. A new `Sources` container is built with
       `Sources.from_deblend`: a source split into several components
       is replaced by one source per component, each keeping the label
       of its parent in `previous_label`; the others are kept as they
       are. A component belongs to the cell of its parent.
    3. Extinction. The grid computed in `detect` is applied to the
       deblended sources (`Extinction.apply_grid_to_sources`).
    4. Properties. The image cutouts are extracted and the
       measurements of `Properties` are run, as in `detect`.
    5. Output. The deblended sources of the file are written to a
       packed file with the same name in
       `./output/deblend/<threshold>_<nconn>_<nlevels>/`.

    The files with the largest sources are taken first. The main
    process collects the tables and writes the catalogue file of the
    result; no source is sent between processes.

    If `sources` has no catalogue file (the detection was run with
    `packed=False`, or the container was built by hand), the sources
    it holds are deblended in memory instead and saved with
    `Sources.save_light`, in three files per source.

    Parameters
    ----------
    sources
        The detected sources, as returned by `detect`.
    ext
        The extinction object returned by `detect`, with the grid of
        extinction values already computed.
    field
        The field with the images of the bands, in counts.
    tiling
        The tiling of the field, whose order is written in the table.
    threshold
        The detection threshold used in `detect`; it only enters the
        name of the output folder.
    nconn
        The minimum number of connected pixels used in `detect`; it
        only enters the name of the output folder.
    nlevels
        The number of multi-threshold deblending levels.
    contrast
        The minimum fraction of the flux of the parent that a child
        must hold.
    n_workers
        The number of worker processes.
    keep_sources
        If `True` the deblended sources are read back and returned;
        if `False` the returned container only has the table and
        the path of the catalogue file. Sources deblended in memory
        are always returned.
    npixels
        The minimum number of connected pixels of a child.
    output
        The output folder. By default
        `./output/deblend/<threshold>_<nconn>_<nlevels>`.

    Returns
    -------
    Sources
        The deblended sources (see `keep_sources`), with their
        `properties` table.
    """

    if getattr(sources, 'catalogue', None) is not None:
        return _deblend_catalogue(sources, ext, field, tiling, threshold, nconn, nlevels, contrast, n_workers,
                                  keep_sources, npixels, output)

    return _deblend_sources(sources, ext, field, threshold, nconn, nlevels, contrast, n_workers, npixels, output)
