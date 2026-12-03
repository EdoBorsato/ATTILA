"""
Template of the three stages of the ATTILA detection pipeline.

The module chains the building blocks of the package into three
functions, each taking the output of the previous one:

1. `combine` builds the detection array: the g + r signal-to-noise map
   of the field, smoothed with a Gaussian kernel. It is computed tile
   by tile and mosaicked back to the full image.
2. `detect` segments the detection array tile by tile, merges the tile
   segmentations into one map, turns the segments into `Sources`,
   computes their Galactic extinction and photometric properties, and
   writes them to `./output/detection/`.
3. `deblend` splits the blended sources with `photutils`, measures the
   deblended sources again and writes them to `./output/deblend/`.

The signatures are such that the stages can be chained as
`deblend(*detect(*combine(field, tiling)))`.

The functions are a reference implementation: the parameters of the
detection (kernel width, threshold, minimum area, deblending levels)
are hard-coded, the field must have the bands `'g'` and `'r'`, and the
output is written to `./output/`, relative to the current working
directory.
"""

from attila.field.field import Field

from astropy import units as u

import numpy as np
import pandas as pd

from astropy.wcs import WCS

from astropy.convolution import Gaussian2DKernel, convolve_fft
from functools import partial

from attila.tiling.tilingrid import Tiling, _combine_labels
from attila.tiling.healpix import HealpixTiling, LazyDetectionArray, detect_in_cells
from attila.utils.image_utils import gaussian_smooth
from attila.tiling.tiles import ConvolutionTile, BaseTile, DetectionTile
from attila.detection.detection import segment
from attila.tiling.sources import Sources, _same_grid, read_catalogue, read_pack, write_catalogue, write_pack
from attila.properties.extinction import Extinction
from attila.properties.properties import Properties

from scipy import ndimage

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

def _measure_and_save(sources: Sources, field: Field, extinction_tiling, threshold, nconn):
    """
    Compute the extinction and the properties of detected sources.

    This is the common end of the detection stage (steps 5 to 7 of
    `detect`): the Galactic extinction is computed at the centres of
    the tiles of `extinction_tiling` and assigned to the sources, the
    image cutouts are extracted, the measurements of
    `Properties.detection_properties` are run and the sources are
    saved in `./output/detection/<threshold>_<nconn>/`.

    Parameters
    ----------
    sources
        The detected sources.
    field
        The field with the images of the bands, in counts.
    extinction_tiling : Tiling or HealpixTiling
        The tiling whose `centres` and `polygons` define the grid of
        extinction values.
    threshold : float
        The detection threshold, used in the name of the output
        folder.
    nconn : int
        The minimum number of connected pixels, used in the name of
        the output folder.

    Returns
    -------
    sources : Sources
        The sources, with their `properties` table.
    ext : Extinction
        The extinction object, holding the grid of extinction values.
    """

    attila_logger.logger.info("Compute the extinction from the detection sources...")

    ext = Extinction(
        field = field,
        extinction_map_name = 'sfd',
        bands=['SLOAN_SDSS.g', 'SLOAN_SDSS.r'],
        )

    ext.compute_extinction_from_tiling(coord_list=extinction_tiling.centres,
                                    regions=extinction_tiling.polygons)

    A_lambda = ext.apply_grid_to_sources(sources)

    attila_logger.logger.info("Load the data")

    sources.get_data(field.multibandimages)

    attila_logger.logger.info("Compute the properties of the sources...")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        props = Properties(sources, field)

        props.A = A_lambda
        sources = props.detection_properties(n_workers=4)

    attila_logger.logger.info("All done! Outputting the detection results...")

    os.makedirs(f'./output/detection/{threshold}_{nconn}', exist_ok=True)

    sources.save_light(f'./output/detection/{threshold}_{nconn}')

    return sources, ext


def _snr_smoothed(data_g, data_r, noise_g, noise_r, sigma):
    """
    Return the smoothed g + r signal-to-noise image.

    Parameters
    ----------
    data_g, data_r : numpy.ndarray
        The images of the two bands, in counts.
    noise_g, noise_r : numpy.ndarray
        The RMS noise maps of the two bands.
    sigma : float
        The standard deviation of the Gaussian kernel in pixels.

    Returns
    -------
    numpy.ndarray
        `(g + r) / sqrt(noise_g^2 + noise_r^2)`, smoothed with
        `attila.utils.image_utils.gaussian_smooth`.
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        snr = (data_g + data_r) / np.sqrt(noise_g**2 + noise_r**2)

    return gaussian_smooth(snr, sigma)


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


def _combine_healpix(field: Field, tiling: HealpixTiling, sigma: float = 2.0, n_workers: int = 4, lazy: bool = True):
    """
    Define the detection array of a field tiled with HEALPix cells.

    The detection array is the signal-to-noise ratio of the g and r
    bands, `(g + r) / sqrt(noise_g^2 + noise_r^2)`, smoothed with a
    Gaussian kernel (`gaussian_smooth`).

    By default the array is not computed here: a
    `LazyDetectionArray` is returned, which computes the piece that
    is requested, reading only that part of the images. The
    detection then holds in memory one cutout per worker instead of
    the whole field. A piece is computed on a box enlarged by the
    half-size of the kernel, so its values are those of the array
    smoothed in one piece.

    Parameters
    ----------
    field
        The field with the images of the g and r bands.
    tiling
        The HEALPix tiling, with the tiles already made.
    sigma
        The standard deviation of the Gaussian kernel in pixels.
    n_workers
        The number of threads, used only if `lazy` is `False`.
    lazy
        If `False` the full array is computed now and kept in
        memory, which is faster for a field that fits in it.

    Returns
    -------
    output_detarray_dict : dict
        `{'gr': {'detection_array': array}}`, with the lazy or the
        full detection array.
    field : Field
        The input field, unchanged.
    tiling : HealpixTiling
        The tiling, with the band `'gr'` added.
    """
    tiling = tiling.add_band('gr', field.multibandimages.property_dict('header')['g'])

    image_g, image_r = field.multibandimages['g'], field.multibandimages['r']

    def piece(box):
        """Compute the detection array on a box of the image."""
        window = (slice(box[0], box[1]), slice(box[2], box[3]))

        return _snr_smoothed(
            np.asarray(image_g.data[window], dtype=np.float32),
            np.asarray(image_r.data[window], dtype=np.float32),
            np.asarray(image_g.noise[window], dtype=np.float32),
            np.asarray(image_r.noise[window], dtype=np.float32),
            sigma
        ).astype(np.float32, copy=False)

    # Half-size of the kernel: the margin that makes the smoothed
    # values independent of the box.
    detection_array = LazyDetectionArray(
        shape = image_g.data.shape,
        function = piece,
        margin = int(np.ceil(4 * sigma)) + 1
    )

    if not lazy:
        full = np.zeros(detection_array.shape, dtype=np.float32)

        def run(i):
            y0, y1, x0, x1 = tiling.cell_box(i, 'gr', 0)[0]
            full[y0:y1, x0:x1] = detection_array[y0:y1, x0:x1]

        with ThreadPool(n_workers) as pool:
            list(tqdm(pool.imap(run, range(len(tiling.cell_ids))), total=len(tiling.cell_ids)))

        detection_array = full

    attila_logger.logger.info("Convolution and combination done.")

    return {'gr': {'detection_array': detection_array}}, field, tiling


def _detect_healpix(
        output_detarray_dict: Dict,
        field: Field,
        tiling: HealpixTiling,
        threshold,
        nconn,
        n_workers: int = 4,
        backend: str = 'processes',
        keep_sources: bool = False,
        det_step: float = 1e-3,
        packed: bool = True,
    ):
    """
    Detect, measure and save the sources of a HEALPix tiling.

    The cells are processed independently (`detect_in_cells`). For
    every cell, the worker

    1. takes the cutout of the detection array, computing it at this
       point if the array is lazy, and segments it;
    2. keeps the sources whose peak lies in the cell;
    3. assigns them the extinction of the grid, cuts their images
       and measures them (`Properties`);
    4. releases the cutout.

    The sources of the cell and their table are then saved in
    `./output/detection/<threshold>_<nconn>/` before the next cell
    is taken. The sources cut by a cutout are detected again on a
    box that contains them and handled in the same way, one at a
    time. The data in memory are therefore one cutout per worker,
    whatever the size of the field.

    The extinction is evaluated on HEALPix cells of order 10
    (3.4 arcmin) or of the order of the tiling if it is finer. The
    table has the two extra columns `healpix_order` and
    `healpix_cell`.

    Parameters
    ----------
    output_detarray_dict
        The detection array, as returned by `_combine_healpix`.
    field
        The field with the images of the bands.
    tiling
        The tiling returned by `_combine_healpix`.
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
        cell, in the `cells` sub-folder (`write_pack`); if `False`
        in three files per source, in the `sources` sub-folder.

    Returns
    -------
    tuple
        `(sources, ext, field, tiling, threshold, nconn)`, as
        `detect`.
    """
    # Touching segments are merged, as the relabelling of the mosaic
    # does on a rectangular tiling.
    detection_function = partial(
        segment,
        nconn = nconn,
        threshold = threshold,
        fill = True,
        merge_touching = True
        )

    extinction_tiling = HealpixTiling(
        header_dict = tiling.header_dict,
        order = max(tiling.order, 10)
    )
    extinction_tiling.make_tiles()

    attila_logger.logger.info("Compute the extinction on the grid...")

    ext = Extinction(
        field = field,
        extinction_map_name = 'sfd',
        bands=['SLOAN_SDSS.g', 'SLOAN_SDSS.r'],
        )

    ext.compute_extinction_from_tiling(coord_list=extinction_tiling.centres,
                                    regions=extinction_tiling.polygons)

    images = field.multibandimages
    header = tiling.header_dict['gr']

    same_grid = _same_grid(images, header, WCS(header))

    measure = partial(_measure_sources, field=field, ext=ext, same_grid=same_grid, order=tiling.order)

    output = f'./output/detection/{threshold}_{nconn}'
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
            det_arr = output_detarray_dict['gr']['detection_array'],
            tiling = tiling,
            band = 'gr',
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


def combine(field: Field, tiling: Tiling):
    """
    Build the smoothed g + r signal-to-noise detection array.

    With a `HealpixTiling` the work is done by `_combine_healpix`,
    which processes the cells independently; the description below
    applies to the rectangular `Tiling`.

    For every tile of the tiling, the cutouts of the g and r images and
    of their noise maps are combined into the signal-to-noise ratio of
    the summed image,

        S/N = (g + r) / sqrt(noise_g^2 + noise_r^2)

    which is then convolved with a 2D Gaussian kernel of standard
    deviation 2 pixels (`astropy.convolution.convolve_fft`) to enhance
    faint extended sources. The g and r images must share the same
    pixel grid.

    The smoothed tiles are pasted into an array with the shape of the
    g image, initially filled with zeros. Where a tile meets values
    already written (the zeros, or another tile in the overlap regions)
    the pixel-wise maximum is kept. As a consequence the detection
    array has no negative values, and the pixels not covered by any
    tile are 0.

    The detection array is registered in the tiling as a new band named
    `'gr'`, with the header of the g image. This creates a new `Tiling`
    object with the same tile shape and overlap and remakes its tiles;
    the tiling given in input is not modified.

    All the warnings raised while a tile is processed are silenced.

    Parameters
    ----------
    field
        The field with the images and the noise maps of the bands
        `'g'` and `'r'`, in counts.
    tiling
        The tiling of the field. Only its definition (headers, tile
        shape, overlap, grid type) is used: the tiles are remade when
        the `'gr'` band is added.

    Returns
    -------
    output_detarray_dict : dict
        The detection array, as
        `{'gr': {'detection_array': numpy.ndarray}}`. The array has
        the shape of the g image, axis order (y, x), and is in units
        of sigma (dimensionless signal-to-noise).
    field : Field
        The input field, unchanged.
    tiling : Tiling
        The new tiling, with the additional band `'gr'`.
    """

    attila_logger.logger.info("starting the preprocessing to compute the desired detection array")

    if isinstance(tiling, HealpixTiling):
        return _combine_healpix(field, tiling)

    # Smoothing kernel: a Gaussian with a sigma of 2 pixels.
    kernel = Gaussian2DKernel(x_stddev=2)

    partial_convolve = partial(convolve_fft, kernel=kernel)

    output_detarray_dict = {
        'gr': {
            'detection_array': np.zeros(field.multibandimages['g'].shape),
        }
    }

    def combine_func(arr1, arr2):
        """Return the pixel-wise maximum of the mosaic and the tile."""
        return np.maximum(arr1, arr2)

    tiling = tiling.add_band('gr', field.multibandimages.property_dict('header')['g'])

    for i in tqdm(range(len(tiling.centres))):

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            # Cutouts of the data and noise of every band on tile i.
            combine_tile = tiling.get_tile_data(
                index = i,
                Tile = BaseTile,
                input_dict = field.multibandimages.property_dict(['data', 'noise'])
            )

            # Sum of the two bands and its noise, added in quadrature.
            combined_data = combine_tile.data2D['g']['data'] + combine_tile.data2D['r']['data']
            combined_noise = np.sqrt(combine_tile.data2D['g']['noise']**2 +
                                    combine_tile.data2D['r']['noise']**2)

            convolve_tile = ConvolutionTile(
                shape=combine_tile.shape,
                overlap=combine_tile.overlap,
                bands=['gr'],
                index=i
            )

            # The S/N tile inherits the WCS of the g-band cutout.
            convolve_tile.add_data(
                band = 'gr',
                key = 'detection_array',
                arr = combined_data/combined_noise,
                reg = combine_tile.reg['g']['data']
            )

            convolve_tile.apply_convolution_function(
                band='gr',
                convolution_function = partial_convolve
            )

            tiling.tile_to_mosaic(
                    tile = convolve_tile,
                    band='gr',
                    output_dict = output_detarray_dict,
                    combine_func = combine_func
                )

    attila_logger.logger.info("Convolution and combination done.")

    return output_detarray_dict, field, tiling

def detect(output_detarray_dict: Dict, field: Field, tiling: Tiling):
    """
    Detect the sources on the detection array and measure them.

    With a `HealpixTiling` the work is done by `_detect_healpix`, in
    which every source belongs to the cell that contains its peak and
    steps 2 and 3 below (mosaicking and relabelling) do not exist.

    The stage performs these steps:

    1. Segmentation. Every tile of the detection array is segmented
       with `attila.detection.detection.segment`: a source is a group
       of at least `nconn` = 100 connected pixels above `threshold` =
       1 (in units of sigma, since the array is a signal-to-noise
       map), and the holes of the segments are closed (`fill=True`).
    2. Mosaicking. The tile segmentations are pasted into a full-size
       map. Each tile numbers its segments from 1, so the labels of
       different tiles are not consistent: where tiles overlap the
       larger label is kept (`_combine_labels`), which preserves every
       pixel that is detected in at least one tile.
    3. Relabelling. The mosaic is relabelled globally with
       `scipy.ndimage.label` and 8-connectivity. Every connected group
       of detected pixels becomes one source with a unique label, so
       segments that touch each other are merged.
    4. Sources. The segments are converted to a `Sources` container
       (`Sources.from_segmentation_image`), each source holding the
       cutouts of its segment and of the detection array.
    5. Extinction. The Galactic extinction in the g and r SDSS filters
       is computed at the centres of the tiles
       (`Extinction.compute_extinction_from_tiling`) and assigned to
       every source according to the tile polygon that contains its
       centre (`Extinction.apply_grid_to_sources`). The tiles used are
       those of `extinction_tiling`, a dedicated tiling with tiles of
       3 arcmin, since the reddening varies on scales smaller than
       the detection tiles.
    6. Properties. The image cutouts of the sources are extracted
       from the images of the field and the measurements of
       `Properties.detection_properties` are run, with the extinction
       of step 5.
    7. Output. The sources are saved with `Sources.save_light` in
       `./output/detection/<threshold>_<nconn>/`.

    The filter curves are read from the `synphot_filters` folder of
    the repository, and the SFD dust map from the `data_dir` of the
    `dustmaps` configuration, or from the `dustmaps` folder of the
    repository when that is not set (see `Extinction`).

    Parameters
    ----------
    output_detarray_dict
        The detection array, as
        `{'gr': {'detection_array': numpy.ndarray}}`, as returned by
        `combine`.
    field
        The field with the images of the bands, in counts. It must
        have the attribute `zpt` required by `Properties`.
    tiling
        The tiling returned by `combine`, which includes the band
        `'gr'`.

    Returns
    -------
    sources : Sources
        The detected sources, with their `properties` table.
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

    output_dict_segmap = {
        'gr': {
            'segmap_data': np.zeros(field.multibandimages['g'].shape),
        }
    }

    # Minimum number of connected pixels and S/N threshold of a source.
    nconn = 100
    threshold = 1

    attila_logger.logger.info(f"The detection will done with: nconn = {nconn} and threshold = {threshold}")

    if isinstance(tiling, HealpixTiling):
        return _detect_healpix(output_detarray_dict, field, tiling, threshold, nconn)

    detection_function = partial(
        segment,
        nconn = nconn,
        threshold = threshold,
        fill = True
        )

    # Element-wise rule to merge the labels of overlapping tiles.
    combine_func = np.vectorize(_combine_labels)

    for i in tqdm(range(len(tiling.centres))):

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            detection_tile = tiling.get_tile_data(
                index = i,
                Tile = DetectionTile,
                input_dict = output_detarray_dict
            )

            detection_tile.apply_detection_function('gr', detection_function)

            tiling.tile_to_mosaic(
                tile = detection_tile,
                band='gr',
                output_dict = output_dict_segmap,
                combine_func = combine_func)

    # The labels of the mosaic are only meaningful as "detected or
    # not": relabel the connected regions (8-connectivity) globally.
    stitched_segmap_dict = {'gr': ndimage.label(
        output_dict_segmap['gr']['segmap_data'],
        structure=np.ones((3, 3)),
        output=np.uint32
        )[0]}

    attila_logger.logger.info("Now I can stack each detection on top of the other! This might take a while...")

    sources = Sources.from_segmentation_image(
        segmap = SegmentationImage(stitched_segmap_dict['gr']),
        full_det_arr = output_detarray_dict['gr']['detection_array'],
        header = tiling.header_dict['gr']
    )

    tile_shape_sky = (3 * u.arcmin, 3 * u.arcmin)

    extinction_tiling = Tiling(
        header_dict = tiling.header_dict,
        tile_shape_sky = tile_shape_sky,
        grid_type = 'grid'
        )

    extinction_tiling.make_tiles()

    sources, ext = _measure_and_save(sources, field, extinction_tiling, threshold, nconn)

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


# The arguments of the worker processes of `_deblend_healpix`, which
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


def _deblend_healpix(
        sources: Sources,
        ext: Extinction,
        field: Field,
        tiling: HealpixTiling,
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

    The stage does not receive the sources: it reads the catalogue
    file of the detection (`sources.catalogue`), which declares the
    packed files and the area of the largest source of each. Every
    file is a task of a pool of forked worker processes
    (`_deblend_pack`), which reads it, deblends and measures its
    sources and writes the result in
    `./output/deblend/<threshold>_<nconn>_<nlevels>/`; the files
    with the largest sources are taken first. The main process only
    collects the tables.

    The data in memory are therefore the sources of one file per
    worker, whatever the size of the field. No source is sent
    between processes.

    Parameters
    ----------
    sources
        The container returned by `_detect_healpix`, of which only
        the attribute `catalogue` is used.
    ext
        The extinction object of the detection stage.
    field
        The field with the images of the bands.
    tiling
        The HEALPix tiling.
    threshold, nconn
        The parameters of the detection, which name the output.
    nlevels
        The number of deblending levels.
    contrast
        The minimum fraction of the flux of the parent that a child
        must hold.
    n_workers
        The number of worker processes.
    keep_sources
        If `True` the deblended sources are read back and returned;
        if `False` the returned container only has the table and
        the path of the catalogue file.
    npixels
        The minimum number of connected pixels of a child.
    output
        The output folder. By default
        `./output/deblend/<threshold>_<nconn>_<nlevels>`.

    Returns
    -------
    Sources
        The deblended sources (see `keep_sources`).
    """
    global _SHARED_DEBLEND

    attila_logger.logger.info("deblending the data...")

    catalogue = read_catalogue(sources.catalogue)

    header = fits.Header.fromfile(catalogue['header'])

    if output is None:
        output = f'./output/deblend/{threshold}_{nconn}_{nlevels}'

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


def deblend(sources: Sources, ext: Extinction, field: Field, tiling: Tiling, threshold: int, nconn: int):
    """
    Deblend the detected sources and measure the deblended ones.

    The stage performs these steps:

    1. Deblending. Every source is deblended on the cutout of its
       detection array with `attila.deblending.deblending.deblend`
       (the multi-threshold and watershed algorithm of `photutils`),
       using 10 threshold levels and the default minimum area and
       contrast. The segmentation given to the deblender contains the
       segment of the source alone, with its label. The resulting
       segmentation image is assigned to the attribute `deblend` of
       the source. The sources are processed by a pool of 8 worker
       processes and replace the content of `sources`, in the same
       order.
    2. Sources. A new `Sources` container is built with
       `Sources.from_deblend`: a source split into several components
       is replaced by one source per component, each keeping the label
       of its parent in `previous_label`; the others are kept as they
       are.
    3. Extinction. The grid computed in `detect` is applied to the
       deblended sources (`Extinction.apply_grid_to_sources`).
    4. Properties. The image cutouts are extracted and the
       measurements of `Properties.detection_properties` are run, as
       in `detect`.
    5. Output. The deblended sources are saved with
       `Sources.save_light` in
       `./output/deblend/<threshold>_<nconn>_<nlevels>/`.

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
        The tiling of the field. It is not used.
    threshold
        The detection threshold used in `detect`; it only enters the
        name of the output folder.
    nconn
        The minimum number of connected pixels used in `detect`; it
        only enters the name of the output folder.

    Returns
    -------
    Sources
        The deblended sources, with their `properties` table.
    """

    if isinstance(tiling, HealpixTiling) and getattr(sources, 'catalogue', None) is not None:
        return _deblend_healpix(sources, ext, field, tiling, threshold, nconn)

    attila_logger.logger.info("deblending the data...")

    # Number of multi-threshold deblending levels.
    nlevels = 10

    # The largest sources take most of the time: they are handed out
    # first, one at a time, so that none of them starts late or waits
    # behind another one. The order of the catalogue is then restored.
    order = sorted(range(len(sources)), key=lambda index: -sources.sources[index].area)

    with Pool(processes=8) as pool:
        deblended = list(tqdm(
            pool.imap(partial(_deblend_source, nlevels=nlevels), [sources.sources[index] for index in order], chunksize=1),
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

    os.makedirs(f'./output/deblend/{threshold}_{nconn}_{nlevels}', exist_ok=True)

    deblended_sources.save_light(f'./output/deblend/{threshold}_{nconn}_{nlevels}')

    return deblended_sources
