"""
Detection of the sources on a detection array.

A detection array (in ATTILA the smoothed g + r signal-to-noise map
defined by `attila.pipelines.combine`) is turned into sources in two
steps, which this module provides:

- `segment`, a thin wrapper around
  `photutils.segmentation.detect_sources`, which turns an array into
  a segmentation map: an integer image where 0 is the background and
  every connected group of pixels above the threshold carries its own
  label;
- `detect_in_cells`, which applies a segmentation function tile by
  tile, on the cutouts of the HEALPix cells of a `Tiling`
  (`attila.tiling.tiles.DetectionTile.apply_detection_function`), and
  assigns every source to exactly one cell. The tile segmentations
  are not stitched together:

  - a source belongs to the cell that contains its peak, the pixel
    with the highest value of the detection array;
  - a source that is cut by the border of a cutout is not trusted
    there: it is detected again on a box that contains the whole
    source.

  A source is therefore never split at the border between two tiles
  and never counted twice, whatever its size.

`LazyDetectionArray` stands for a detection array that is computed
piece by piece, when a tile asks for it, so that the full array is
never in memory.
"""
import multiprocessing
import numbers

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Callable, Optional, Tuple

import numpy as np

from astropy.io import fits

from scipy import ndimage
from scipy.ndimage import grey_closing, label

from photutils.segmentation import detect_sources
from photutils.segmentation import SegmentationImage

from tqdm import tqdm

from attila.tiling.sources import Sources
from attila.tiling.tiles import DetectionTile
from attila.tiling.tilingrid import Tiling
from attila.utils.image_utils import clip_box


def _compute_threshold(arr, arg):
    """
    Resolve the detection threshold to a number.

    The threshold can be given directly as a number, or as a callable
    that derives it from the detection array (for example a function
    returning a multiple of its standard deviation).

    Parameters
    ----------
    arr : numpy.ndarray
        The 2D detection array the threshold applies to.
    arg : float, int or callable
        The threshold, in the units of `arr`, or a callable taking
        `arr` and returning it.

    Returns
    -------
    float
        The threshold in the units of `arr`. A number is returned
        unchanged; for a callable, whatever it returns.

    Raises
    ------
    ValueError
        If `arg` is neither a real number nor a callable.
    """

    if isinstance(arg, numbers.Real):
        # A number is used as the threshold as it is.
        return arg

    # TODO (Nicola): allow the threshold to be given as a numpy.ndarray,
    # i.e. as a per-pixel threshold map.
    elif callable(arg):
        # A callable is evaluated on the array to produce the threshold.
        return arg(arr)
    else:
        # Any other type is rejected.
        raise ValueError("Second argument must be either a float or a callable.")

def segment(detection_array,
                    nconn,
                    threshold,
                    remove_borders=False,
                    mask=None,
                    fill=False,
                    merge_touching=False):
    """
    Segment a detection array into labelled sources.

    A source is a group of at least `nconn` pixels, connected along
    edges or corners (8-connectivity), whose values are all above the
    threshold. The work is done by
    `photutils.segmentation.detect_sources`; this wrapper adds the
    resolution of the threshold, the optional removal of the sources
    touching the border and the optional closing of small holes.

    When `fill` is True a 3 x 3 grey-scale closing
    (`scipy.ndimage.grey_closing`) is applied to the label image. It
    fills holes and gaps about one pixel wide inside and between the
    segments; because it acts on the label values, a filled pixel takes
    the label given by the closing (a maximum followed by a minimum
    over the 3 x 3 neighbourhood), and pixels on the boundary between
    two touching segments can change label.

    If no source is found `detect_sources` returns `None`, which is
    replaced by an all-zero segmentation image. The border removal is
    executed before this replacement.

    Parameters
    ----------
    detection_array : numpy.ndarray
        The 2D array to segment, with axis order (y, x). In the
        pipeline it is a signal-to-noise map, so the threshold is in
        units of sigma.
    nconn : int
        The minimum number of connected pixels of a source.
    threshold : float, int or callable
        The detection threshold in the units of `detection_array`, or
        a callable that computes it from `detection_array` (see
        `_compute_threshold`).
    remove_borders : bool
        If True, remove the sources with at least one pixel on the
        outermost row or column of the array.
    mask : numpy.ndarray
        A boolean array with the shape of `detection_array` where True
        marks the pixels excluded from the detection. `None` means no
        pixel is excluded.
    fill : bool
        If True, apply the 3 x 3 closing described above to the label
        image.
    merge_touching : bool
        If True, the segments that touch each other after the closing
        (8-connectivity) are merged: the label image is replaced by
        the connected regions of its non-zero pixels. Segments
        separated by a gap of one pixel, which the closing fills,
        therefore become one source. The footprints then no longer
        depend on the numbering of the labels. This is what the
        relabelling of the mosaic did in version 0.1.0.

    Returns
    -------
    photutils.segmentation.SegmentationImage
        The segmentation image, with the shape of `detection_array`:
        0 for the background and a positive integer label for the
        pixels of each source.
    """

    threshold_value = _compute_threshold(detection_array, threshold)

    segmap = detect_sources(
        detection_array,
        threshold=threshold_value,
        npixels=nconn,
        connectivity=8,
        mask=mask
    )

    # `detect_sources` returns None when nothing is detected; use an
    # empty map so that the callers always receive a SegmentationImage.
    if segmap is None:
        segmap = SegmentationImage(np.zeros(detection_array.shape, dtype=int))

    elif remove_borders:
        segmap.remove_border_labels(border_width=1)

    if fill:
        segmap.data = grey_closing(segmap.data, size=(3, 3))

    if merge_touching:
        merged, _ = label(segmap.data > 0, structure=np.ones((3, 3)))
        segmap = SegmentationImage(merged)

    # else:
    #     closed_segmap = grey_closing(segmap.data, size=(4, 4))
    #     # segmap = SegmentationImage(closed_segmap)

    #     threshmap = threshold * np.where(segmap.data>0, 1, 0).astype(np.float32)

    return segmap

# def block_background(detection_array, size=100):

#     sc = SigmaClip(sigma_lower=3.0, sigma_upper=3.0, maxiters=5)

#     bkg = biweight_location(sc(detection_array)[~sc(detection_array).mask]) * np.ones(detection_array.shape)

#     return detection_array - bkg, bkg


# Side in pixels of the blocks of the coarse map that is used to find
# the extent of the sources cut by a cutout.
_BLOCK = 8


class LazyDetectionArray:
    """
    A detection array that is computed piece by piece, on request.

    The object stands for a full-size detection array without holding
    it in memory. Slicing it with two slices, `array[y0:y1, x0:x1]`,
    computes that box only: the function given at construction is
    called on the box enlarged by a margin, and the margin is trimmed
    from its result. With a margin at least as wide as the footprint
    of the operation (the half-size of a smoothing kernel) the values
    are the same as those of the array computed in one piece.

    Attributes
    ----------
    shape : tuple of int
        The shape `(n_y, n_x)` of the full array.
    margin : int
        The margin in pixels added around a box before computing it.
    """

    def __init__(self, shape: Tuple[int, int], function: Callable, margin: int) -> None:
        """
        Store the shape, the function and the margin.

        Parameters
        ----------
        shape
            The shape `(n_y, n_x)` of the full array.
        function
            The function that computes a piece of the array: it
            receives a box `(y0, y1, x0, x1)` in full-image pixels and
            returns the array of that box.
        margin
            The margin in pixels added around a requested box.
        """
        self.shape = tuple(shape)
        self.function = function
        self.margin = int(margin)

    @property
    def ndim(self):
        """The number of dimensions of the array."""
        return 2

    def __getitem__(self, key):
        """
        Compute a box of the array.

        Parameters
        ----------
        key : tuple of slice
            The two slices `(y, x)` of the box, with unit steps.

        Returns
        -------
        numpy.ndarray
            The array of the box.
        """
        sl_y, sl_x = key

        y0, y1, _ = sl_y.indices(self.shape[0])
        x0, x1, _ = sl_x.indices(self.shape[1])

        oy0, oy1, ox0, ox1 = clip_box(
            (y0 - self.margin, y1 + self.margin, x0 - self.margin, x1 + self.margin), self.shape
        )

        piece = self.function((oy0, oy1, ox0, ox1))

        return piece[y0 - oy0:y1 - oy0, x0 - ox0:x1 - ox0]

    def materialize(self, block: int = 4096) -> np.ndarray:
        """
        Compute the full array, block by block.

        Parameters
        ----------
        block
            The side in pixels of the blocks that are computed.

        Returns
        -------
        numpy.ndarray
            The full array, as 32-bit floats.
        """
        full = np.zeros(self.shape, dtype=np.float32)

        for y0 in range(0, self.shape[0], block):
            for x0 in range(0, self.shape[1], block):
                full[y0:y0 + block, x0:x0 + block] = self[y0:y0 + block, x0:x0 + block]

        return full


def _coarse_piece(cutout, box, shape, threshold):
    """
    Reduce a cutout to the blocks of the coarse map it contains.

    The coarse map divides the image into blocks of `_BLOCK` pixels
    and marks a block if any of its pixels is above the threshold.
    Only the blocks that lie entirely inside the cutout are returned.

    Parameters
    ----------
    cutout : numpy.ndarray
        The cutout of the detection array.
    box : tuple of int
        The box `(y0, y1, x0, x1)` of the cutout in the image.
    shape : tuple of int
        The shape `(n_y, n_x)` of the image.
    threshold : float
        The detection threshold.

    Returns
    -------
    tuple
        The first block along y and x, and the boolean array of the
        blocks.
    """
    y0, y1, x0, x1 = box

    def block_range(start, stop, size):
        first = -(-start // _BLOCK)
        # The last block of the image may be incomplete.
        last = -(-size // _BLOCK) if stop == size else stop // _BLOCK

        return first, max(last, first)

    by0, by1 = block_range(y0, y1, shape[0])
    bx0, bx1 = block_range(x0, x1, shape[1])

    above = cutout > threshold

    piece = np.zeros((by1 - by0, bx1 - bx0), dtype=bool)

    for i, block_y in enumerate(range(by0, by1)):
        rows = above[block_y * _BLOCK - y0:min((block_y + 1) * _BLOCK, y1) - y0]

        if not rows.any():
            continue

        columns = rows.any(axis=0)

        for j, block_x in enumerate(range(bx0, bx1)):
            piece[i, j] = columns[block_x * _BLOCK - x0:min((block_x + 1) * _BLOCK, x1) - x0].any()

    return by0, bx0, piece


def _detect_cell(det_arr, tiling, index, band, detection_function, threshold=None, header=None, measure=None,
                 det_terrace=None):
    """
    Detect, and optionally measure, the sources of one cell.

    The tile of the cell is taken from the detection array (which is
    computed at this point if it is lazy) and segmented. A segment
    that does not reach the border of the cutout is complete: it is
    kept if its peak lies in the cell. A segment that reaches the
    border and overlaps the bounding box of the cell is reported as
    open, to be detected again on a larger box. The tile is not kept:
    the sources hold copies of their own boxes only.

    Parameters
    ----------
    det_arr : numpy.ndarray or LazyDetectionArray
        The full detection array.
    tiling : Tiling
        The tiling.
    index : int
        The position of the cell in `tiling.cell_ids`.
    band : str
        The band of the tiling the detection array belongs to.
    detection_function : callable
        The function that segments an array.
    threshold : float, optional
        If given, the blocks of the coarse map covered by the cutout
        are also returned.
    header : astropy.io.fits.Header, optional
        The header of the mosaic, stored in the returned container.
    measure : callable, optional
        A function applied to the sources of the cell; its result is
        returned with them.
    det_terrace : tuple of float, optional
        The threshold and the relative step of the terraces of the
        detection cutouts stored in the sources.

    Returns
    -------
    sources : Sources
        The complete sources owned by the cell, labelled from 1 in
        the order of their peaks.
    measured : object
        The result of `measure`, or None.
    seeds : list of tuple
        For every open segment, the position `(y, x)` in the image of
        one of its pixels and the box of the cutout it was seen in.
    coarse : tuple or None
        The piece of the coarse map (see `_coarse_piece`).
    """
    tile = tiling.get_tile_data(
        index = index,
        Tile = DetectionTile,
        input_dict = {band: {'detection_array': det_arr}},
        margin_pixels = max(tiling.margin_pixels(band), _BLOCK)
    )

    tile.apply_detection_function(band, detection_function)

    outer = tile.outer_box[band]

    coarse = None
    if threshold is not None:
        coarse = _coarse_piece(tile.data2D[band]['detection_array'], outer, det_arr.shape, threshold)

    candidates, seeds = [], []

    for tile_label in tile.labels(band):
        # Skip the segments that lie entirely in the margin.
        if not tile.overlaps_cell(band, tile_label):
            continue

        if tile.touches_border(band, tile_label, det_arr.shape):
            seeds.append((tile.segment_pixel(band, tile_label), outer))
        else:
            candidates.append(tile.to_source(band, tile_label, det_terrace))

    owned = []

    if candidates:
        peaks = np.array([candidate.peak for candidate in candidates])
        cells = tiling.cells_of_pixels(peaks[:, 1], peaks[:, 0], band)

        for candidate, cell in zip(candidates, cells):
            if cell == tile.cell_id:
                candidate.cell_id = tile.cell_id
                owned.append(candidate)

        owned.sort(key=lambda candidate: candidate.peak)

    # Provisional labels, from 1; `detect_in_cells` gives the final ones.
    for provisional, source in enumerate(owned, start=1):
        source.label = provisional

    sources = Sources(owned, header)

    measured = measure(sources) if (measure is not None and len(sources) > 0) else None

    return sources, measured, seeds, coarse


def _resolve_open(det_arr, tiling, band, seeds, box, detection_function, det_terrace=None):
    """
    Detect again the sources that were cut by the border of a cutout.

    The box is taken from the detection array as a tile that is not
    a cell (`Tiling.get_box_data`) and segmented; every seed pixel
    selects a segment. If one of the selected segments still reaches
    a border of the box, the box is doubled in size around its centre
    and segmented again, until all of them are complete or the box is
    the whole image.

    Parameters
    ----------
    det_arr : numpy.ndarray or LazyDetectionArray
        The full detection array.
    tiling : Tiling
        The tiling.
    band : str
        The band of the tiling the detection array belongs to.
    seeds : list of tuple of int
        The positions `(y, x)` in the image of one pixel of each
        source to detect.
    box : tuple of int
        The first box `(y0, y1, x0, x1)` to segment. It must contain
        all the seeds.
    detection_function : callable
        The function that segments an array.
    det_terrace : tuple of float, optional
        The threshold and the relative step of the terraces of the
        detection cutouts stored in the sources.

    Returns
    -------
    list of Source
        The complete sources (see `DetectionTile.to_source`), without
        duplicates and without a cell. A seed that is not in a
        segment of the box gives nothing.
    """
    shape = det_arr.shape
    box = clip_box(box, shape)

    while True:
        tile = tiling.get_box_data(box, DetectionTile, {band: {'detection_array': det_arr}})

        tile.apply_detection_function(band, detection_function)

        wanted = sorted({tile.label_at(band, y, x) for y, x in seeds} - {0})

        whole_image = box == (0, shape[0], 0, shape[1])

        if whole_image or not any(tile.touches_border(band, tile_label, shape) for tile_label in wanted):
            return [tile.to_source(band, tile_label, det_terrace) for tile_label in wanted]

        y0, y1, x0, x1 = box
        half_y, half_x = (y1 - y0 + 1) // 2, (x1 - x0 + 1) // 2

        box = clip_box((y0 - half_y, y1 + half_y, x0 - half_x, x1 + half_x), shape)


# The arguments of the worker processes of `detect_in_cells`, which
# inherit them when forked.
_SHARED_DETECTION = None


def _detect_cell_shared(index):
    """Run `_detect_cell` on the shared arguments, in a worker process."""
    return _detect_cell(index=index, **_SHARED_DETECTION)


def _resolve_open_shared(task):
    """Run `_resolve_open` on the shared arguments, in a worker process."""
    shared = _SHARED_DETECTION

    return _resolve_open(shared['det_arr'], shared['tiling'], shared['band'], task[0], task[1],
                         shared['detection_function'], shared['det_terrace'])


def _iter_tasks(function, shared_function, tasks, n_workers, backend, progress):
    """
    Apply a function to a list of tasks and yield the results in order.

    The results are produced one at a time, so that each can be used
    and released before the next one is taken. In parallel at most
    `2 * n_workers` tasks are running or waiting to be taken.

    Parameters
    ----------
    function : callable
        The function applied in this process (serial and threads).
    shared_function : callable
        The module-level counterpart applied by the worker processes,
        which reads its other arguments from `_SHARED_DETECTION`.
    tasks : list
        The tasks.
    n_workers : int
        The number of workers.
    backend : str
        `'threads'` or `'processes'`.
    progress : bool
        If `True` a progress bar is shown.

    Yields
    ------
    object
        The result of every task, in the order of the tasks.
    """
    bar = tqdm(total=len(tasks), disable=not progress)

    if n_workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            yield function(task)
            bar.update()

    else:
        if backend == 'processes':
            pool = multiprocessing.get_context('fork').Pool(n_workers)
            submit = partial(pool.apply_async, shared_function)
            result_of = lambda future: future.get()
        else:
            pool = ThreadPoolExecutor(max_workers=n_workers)
            submit = partial(pool.submit, function)
            result_of = lambda future: future.result()

        try:
            pending = deque()
            tasks = iter(tasks)

            while True:
                # Keep a bounded number of tasks in flight, so that
                # finished results do not pile up in memory.
                while len(pending) < 2 * n_workers:
                    try:
                        task = next(tasks)
                    except StopIteration:
                        break

                    pending.append(submit((task,)) if backend == 'processes' else submit(task))

                if not pending:
                    break

                yield result_of(pending.popleft())
                bar.update()

        finally:
            if backend == 'processes':
                pool.terminate()
            else:
                pool.shutdown(wait=True)

    bar.close()


def detect_in_cells(
        det_arr,
        tiling: Tiling,
        band: str,
        detection_function: Callable,
        header: Optional[fits.Header] = None,
        n_workers: int = 1,
        progress: bool = True,
        threshold: Optional[float] = None,
        backend: str = 'threads',
        measure: Optional[Callable] = None,
        det_step: Optional[float] = None,
        sink: Optional[Callable] = None,
    ) -> Sources:
    """
    Detect the sources of a field cell by cell, without stitching.

    Every cell of the tiling is segmented independently on its cutout
    (the bounding box of the cell plus the margin), and every source
    is assigned to one cell:

    1. A segment that does not reach the border of the cutout is
       complete. It is kept by the cell that contains its peak, the
       pixel with the highest value of the detection array, and
       ignored by the other cells that see it.
    2. A segment that reaches the border of a cutout is not complete
       there. If it overlaps the box of the cell it is detected
       again on a box that contains the whole segment, and then
       assigned to the cell of its peak.

    The box of step 2 is found in one step if `threshold` is given:
    a coarse map of the pixels above the threshold, 64 times smaller
    than the image, is assembled from the cutouts of the cells, and
    all the cut segments of a region of that map are detected
    together on the box of the region. Without `threshold`, or if a
    segment is still cut, the box is doubled until the segment fits.

    The result does not depend on the order or on the margin of the
    tiling, nor on the number of workers, and equals the segmentation
    of the whole array at once, provided that `detection_function`
    gives a complete segment the same footprint whatever the cutout
    it is seen in.

    Memory. Only the cutouts being segmented are in memory, one per
    worker, if `det_arr` is a `LazyDetectionArray`. If `sink` is
    given the sources are also handed over cell by cell and not
    kept, so that the memory in use does not grow with the size of
    the field.

    The sources are labelled from 1: first those of the cells, in the
    order of the cells and, within a cell, of the position of their
    peak; then those that were cut by a cutout, sorted by cell and
    peak. The cell of every source is stored in its attribute
    `cell_id`, and the peak in `peak`.

    Parameters
    ----------
    det_arr : numpy.ndarray or LazyDetectionArray
        The full detection array, shape `(n_y, n_x)`.
    tiling
        The tiling, with the tiles already made.
    band
        The band of the tiling whose WCS describes `det_arr`.
    detection_function
        The function that segments an array: it receives a 2D array
        and returns a label map or a photutils `SegmentationImage`.
    header
        The FITS header stored in the returned container. If None,
        the header of `band` in the tiling is used.
    n_workers
        The number of workers that process the cells and the cut
        segments.
    progress
        If `True` a progress bar is shown.
    threshold
        The threshold used by `detection_function`, in the units of
        `det_arr`. It is only used to find the extent of the cut
        segments; a value lower than the real one is safe.
    backend
        `'threads'` runs the workers as threads of this process;
        `'processes'` runs them as forked processes, which do not
        share the Python interpreter lock, at the cost of sending
        the sources back to this process. Where forking is not
        available threads are used.
    measure
        A function applied by the workers to the sources of a cell,
        a `Sources` container with provisional labels. Its result is
        passed to `sink`.
    sink
        A function `sink(sources, measured)` called in this process
        with the sources of one cell at a time, with their final
        labels, and the result of `measure`. If given, the sources
        are not kept and an empty container is returned.

    det_step
        If given, the cutouts of the detection array stored in the
        sources are terraced: the values are replaced by levels
        that differ by this relative step, starting at `threshold`
        (`attila.tiling.sources.terrace_values`). Terraced cutouts
        compress well and are saved exactly by `write_pack`. It
        needs `threshold`. The detection itself always uses
        `det_arr` as it is.

    Returns
    -------
    Sources
        The detected sources, or an empty container if `sink` is
        given.
    """
    global _SHARED_DETECTION

    if not isinstance(det_arr, LazyDetectionArray):
        det_arr = np.asarray(det_arr)

    if backend not in ('threads', 'processes'):
        raise ValueError("backend must be either 'threads' or 'processes'")

    if backend == 'processes' and 'fork' not in multiprocessing.get_all_start_methods():
        backend = 'threads'

    if header is None:
        header = tiling.header_dict[band]

    if det_step is not None and threshold is None:
        raise ValueError("det_step needs the threshold of the detection")

    det_terrace = None if det_step is None else (float(threshold), float(det_step))

    shared = dict(det_arr=det_arr, tiling=tiling, band=band, detection_function=detection_function,
                  threshold=threshold, header=header, measure=measure, det_terrace=det_terrace)

    def run(index):
        return _detect_cell(index=index, **shared)

    def resolve(task):
        return _resolve_open(det_arr, tiling, band, task[0], task[1], detection_function, det_terrace)

    kept = []
    peaks_found = set()
    next_label = 1

    def deliver(sources, measured):
        """Give the final labels to the sources and pass them on."""
        nonlocal next_label

        for source in sources:
            source.label = next_label
            next_label += 1

            peaks_found.add(source.peak)

        if sink is not None:
            sink(sources, measured)
        else:
            kept.extend(sources.sources)

    n_y, n_x = det_arr.shape
    coarse = np.zeros((-(-n_y // _BLOCK), -(-n_x // _BLOCK)), dtype=bool) if threshold is not None else None

    seeds = []

    _SHARED_DETECTION = shared

    try:
        results = _iter_tasks(run, _detect_cell_shared, list(range(len(tiling.cell_ids))), n_workers, backend, progress)

        for sources, measured, cell_seeds, piece in results:
            seeds += cell_seeds

            if piece is not None:
                by0, bx0, blocks = piece
                coarse[by0:by0 + blocks.shape[0], bx0:bx0 + blocks.shape[1]] |= blocks

            if len(sources) > 0:
                deliver(sources, measured)

        # Segments cut by a cutout: group them, so that each group is
        # detected again once.
        tasks = []

        if seeds and threshold is not None:
            coarse_labels, _ = ndimage.label(coarse, structure=np.ones((3, 3)))
            coarse_boxes = ndimage.find_objects(coarse_labels)

            groups = {}

            for seed, box in seeds:
                groups.setdefault(int(coarse_labels[seed[0] // _BLOCK, seed[1] // _BLOCK]), []).append((seed, box))

            for group, members in groups.items():
                if group == 0:
                    # Not above the threshold given: fall back on the
                    # cutouts the segments were seen in.
                    tasks += [([seed], box) for seed, box in members]
                    continue

                sl_y, sl_x = coarse_boxes[group - 1]

                # One more block on each side: the closing of the
                # segments and the border test need a free border.
                box = ((sl_y.start - 1) * _BLOCK, (sl_y.stop + 1) * _BLOCK,
                       (sl_x.start - 1) * _BLOCK, (sl_x.stop + 1) * _BLOCK)

                tasks.append(([seed for seed, _ in members], box))

        else:
            tasks = [([seed], box) for seed, box in seeds]

        # Smallest boxes first: their order fixes the labels, and the
        # large ones then run with fewer of the others in memory.
        tasks.sort(key=lambda task: ((task[1][1] - task[1][0]) * (task[1][3] - task[1][2]), task[1]))

        valid_cells = set(int(cell) for cell in tiling.cell_ids)

        late = {}

        for group in _iter_tasks(resolve, _resolve_open_shared, tasks, n_workers, backend, False):
            candidates = [candidate for candidate in group
                          if candidate.peak not in peaks_found and candidate.peak not in late]

            if not candidates:
                continue

            peaks = np.array([candidate.peak for candidate in candidates])
            cells = tiling.cells_of_pixels(peaks[:, 1], peaks[:, 0], band)

            for candidate, cell in zip(candidates, cells):
                # A source whose peak is in a cell that is not part
                # of the tiling is dropped, as the complete ones are.
                if int(cell) in valid_cells:
                    candidate.cell_id = int(cell)
                    late[candidate.peak] = candidate

    finally:
        _SHARED_DETECTION = None

    # The sources that were cut, one at a time: they can be large.
    for candidate in sorted(late.values(), key=lambda candidate: (candidate.cell_id, candidate.peak)):
        candidate.label = 1

        sources = Sources([candidate], header)

        measured = measure(sources) if measure is not None else None

        deliver(sources, measured)

    return Sources(kept, header)
