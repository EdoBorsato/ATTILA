"""
Tile containers holding the multi-band data of one sky tile.

A tile is the unit of work of the detection pipeline: `Tiling`
(`attila.tiling.tilingrid`) creates one tile object per HEALPix cell
and fills it with the cutouts of the full-image arrays, on the
bounding box of the cell plus a margin. The tiles are processed
independently; their results are not pasted back together but
assigned to one cell each (`attila.detection.detection`).

`BaseTile` is the generic container. `ConvolutionTile` and
`DetectionTile` add the methods that apply a smoothing function and
a detection function to the detection array of the tile, and
`DetectionTile` turns the segments it finds into `Source` objects.

Pixel boxes are `(y0, y1, x0, x1)` in the pixels of the full image,
with exclusive upper limits.
"""
import numpy as np

from astropy.io import fits
from astropy.wcs import WCS

from typing import List, Union, Optional
from numpy.typing import ArrayLike

from os import path, mkdir

from photutils.aperture import BoundingBox
from photutils.segmentation import SegmentationImage

from scipy import ndimage

import json

from attila.tiling.sources import Source, terrace_values

class BaseTile():
    """
    A container for the multi-band data of one tile of the mosaic.

    The object stores, for every band, a dictionary of named 2D arrays
    (for example the science data, the noise, the detection array or a
    segmentation map) together with the registration information (WCS)
    of each array. It can be written to and read from a folder, cropped
    of its overlap region and queried for a subset of its data.

    Attributes
    ----------
    shape : tuple
        The sky shape of the tile in degrees: the side of its HEALPix
        cell along both axes, without the margin.
    overlap : float
        The margin added around the cell in the cutouts, in degrees.
        It is what the cutouts of neighbouring tiles share, hence the
        name.
    bands : list of str
        The names of the bands.
    working_bands : list of str
        Initially the same list as `bands`.
    index : int or None
        The index identifying the tile in the tiling: the position of
        its cell in `Tiling.cell_ids`. None for a tile that is not a
        cell (`Tiling.get_box_data`).
    cell_id : int or None
        The HEALPix identifier (nested) of the cell of the tile.
    inner_box : dict
        For every band, the bounding box of the cell on the full
        image.
    outer_box : dict
        For every band, the box of the cutouts held by the tile: the
        inner box enlarged by the margin and clipped to the image.
    data2D : dict
        The arrays, as `data2D[band][key]`.
    data_keywords : list of str
        The names (`key`) of the arrays added so far, over all bands.
    reg : dict
        The registration information, as `reg[band][key]`.
    metadata : dict
        The summary dictionary written to `metadata.json`.
    """

    def __init__(self, 
                 shape, 
                 overlap, 
                 bands, 
                 index, 
                 cell_id=None,
                 ) -> None:
        """
        Store the geometry and create the empty data containers.

        The pixel boxes (`inner_box`, `outer_box`) are empty here:
        they are set by the tiling that fills the tile
        (`Tiling.get_tile_data`).

        Parameters
        ----------
        shape : tuple
            The sky shape of the tile in degrees.
        overlap : float
            The margin added around the cell in the cutouts, in
            degrees.
        bands : list of str
            The names of the bands.
        index : int or None
            The index identifying the tile in the tiling.
        cell_id : int, optional
            The HEALPix identifier of the cell of the tile.
        """
        
        self.shape = shape
        self.overlap = overlap
        self.bands = bands
        self.index = index
        self.working_bands = bands
        self.cell_id = cell_id

        self.inner_box = {}
        self.outer_box = {}

        self.data2D = {}
        for band in self.bands:
            self.data2D[band] = {}

        self.data_keywords = []

        self.reg = {}
        for band in self.bands:
            self.reg[band] = {}

        self._metadata = None
        
    @property
    def metadata(self):
        """The metadata dictionary of the object."""
        return self._metadata
    
    @metadata.setter
    def metadata(self, metadata):
        """Set the metadata dictionary."""
        self._metadata = metadata

    @metadata.getter
    def metadata(self):
        """
        Return the metadata dictionary, building it on first access.

        If no metadata have been set, a dictionary with the keys
        `index`, `cell_id`, `shape`, `bands`, `overlap` (in degrees),
        `inner_box`, `outer_box` and `data_keywords` is created from
        the current attributes and cached. Later changes of the
        attributes are not propagated to the cached dictionary, except
        for `data_keywords`, which is stored by reference.

        Returns
        -------
        dict
            The metadata dictionary.
        """

        if self._metadata is None:
            self._metadata = {"index": self.index,  # The tile index.
                            "cell_id": self.cell_id,  # The HEALPix cell.
                            "shape": tuple(self.shape),  # Two values.
                            "bands": self.bands,  # A list of strings.
                            "overlap": float(self.overlap),  # In degrees.
                            "inner_box": {band: [int(v) for v in box] for band, box in self.inner_box.items()},
                            "outer_box": {band: [int(v) for v in box] for band, box in self.outer_box.items()},
                            "data_keywords": self.data_keywords  # A list of strings.
                            }

        return self._metadata

    def add_data(
            self, 
            band: str,
            key: Union[List[str], str],
            arr: Union[List[ArrayLike], ArrayLike],
            reg: Optional[Union[List[WCS], WCS]]=None):
        """
        Store one or more arrays, with their registration, for a band.

        If `key`, `arr` and `reg` are all lists, they are stored element
        by element; otherwise they are stored as a single entry. An
        existing entry with the same key is overwritten. New keys are
        appended to `data_keywords`.

        Parameters
        ----------
        band
            The band the data belong to.
        key
            The name, or list of names, under which the data are stored.
        arr
            The 2D array, or list of 2D arrays, with axes `(y, x)`.
        reg
            The registration information of the array (its WCS), or a
            list of them. If None, None is stored in `reg[band][key]`.
        """

        if (isinstance(key, List) and isinstance(arr, List) and isinstance(reg, List)):
            for _key, _arr, _reg in zip(key, arr, reg):
                self.data2D[band][_key] = _arr
                self.reg[band][_key] = _reg

                if _key not in self.data_keywords:
                    self.data_keywords.append(_key)

        else:
            self.data2D[band][key] = arr
            self.reg[band][key] = reg

            if key not in self.data_keywords:
                self.data_keywords.append(key)

    # TODO: `to_folder` and `from_folder` might be outdated. They might
    # still be useful for "full control" or higher customisation
    # purposes. A pickling system might be preferable though.
    def to_folder(self, folder_path):
        """
        Write the metadata and the arrays to a folder tree.

        The layout is `<folder_path>/<index>/metadata.json` plus one
        sub-folder per band containing one file per data keyword:
        `<key>.npy` (unsigned 32-bit integers) if the array is a
        photutils `SegmentationImage`, otherwise `<key>.fits` (32-bit
        floats) with a header built from the WCS stored in
        `reg[band][key]`, if any. Missing folders are created (one level at a
        time) and existing FITS files are overwritten.

        Parameters
        ----------
        folder_path : str
            The existing folder in which the `<index>` folder is
            created.
        """

        box_path = path.join(folder_path, f"{self.index}")

        if not path.exists(box_path):
            mkdir(box_path)
        
        with open(path.join(box_path, "metadata.json"), "w") as handle:
            json.dump(self.metadata, handle, indent=4)

        for band in self.bands:
            box_band_path = path.join(box_path, f"{band}")

            if not path.exists(box_band_path):
                mkdir(box_band_path)
        
            for key in self.data_keywords:
                data_path = path.join(box_band_path, f"{key}")

                if isinstance(self.data2D[band][key], SegmentationImage):

                    np.save(data_path+".npy", self.data2D[band][key].data.astype(np.uint32))

                else:
                    wcs = self.reg[band].get(key)
                    header = wcs.to_header() if wcs is not None else None

                    fits.writeto(data_path+".fits", self.data2D[band][key].astype(np.float32), header=header, overwrite=True)


    @classmethod
    def from_folder(cls, folder_path, index):
        """
        Build an object from a folder written by `to_folder`.

        The constructor arguments (`shape`, `overlap`, `bands`, `index`)
        are taken from `metadata.json`, together with the cell and the
        pixel boxes, and the full metadata dictionary
        is attached to the new object. For every band and every data
        keyword, a key stored as `<key>.npy` is wrapped in a photutils
        `SegmentationImage`; any other key is read from `<key>.fits` as
        32-bit floats, together with the WCS of its header.

        Parameters
        ----------
        folder_path : str
            The folder containing the `<index>` folder.
        index : int
            The index of the tile to load.

        Returns
        -------
        BaseTile
            The loaded object (an instance of `cls`).
        """

        box_path = path.join(folder_path, f"{index}")

        with open(path.join(box_path, "metadata.json")) as handle:
            metadata = json.load(handle)

        min_metadata = {key: metadata[key] for key in  ["shape", "overlap", "bands", "index"]}
        min_metadata["shape"] = tuple(min_metadata["shape"])

        box = cls(**min_metadata)

        box.metadata = metadata

        box.cell_id = metadata.get("cell_id")
        box.inner_box = {band: tuple(values) for band, values in metadata.get("inner_box", {}).items()}
        box.outer_box = {band: tuple(values) for band, values in metadata.get("outer_box", {}).items()}

        for band in box.bands:
            box_band_path = path.join(box_path, f"{band}")

            for key in metadata["data_keywords"]:
                data_path = path.join(box_band_path, f"{key}")

                if path.exists(data_path + ".npy"):
                    # Segmentation maps are stored as .npy files.
                    segmap_data = np.load(data_path + ".npy")
                    segmap = SegmentationImage(segmap_data)

                    box.add_data(band, key, segmap)

                else:
                    hdr = fits.getheader(data_path + ".fits")

                    box.add_data(band, key, fits.getdata(data_path + ".fits").astype(np.float32), WCS(hdr))

        return box
    
    def remove_overlap(self):
        """
        Crop the margin from all the arrays of the tile.

        Every array of every band is sliced to the bounding box of the
        cell (`inner_box`), and its WCS with it; for a
        `SegmentationImage` a new one is made from the cropped labels.
        Afterwards `outer_box` equals `inner_box`, `overlap` is 0 and
        the metadata are updated accordingly.

        The bounding boxes of neighbouring cells still share pixels:
        the cells are not aligned with the pixel grid. What is removed
        is the margin, not every pixel that another tile also holds.

        Raises
        ------
        ValueError
            If the tile has no margin to remove.
        """
        if not self.outer_box or all(self.inner_box[band] == self.outer_box[band] for band in self.outer_box):
            raise ValueError("No overlap to remove.")

        for band in self.outer_box:
            iy0, iy1, ix0, ix1 = self.inner_box[band]
            oy0, _, ox0, _ = self.outer_box[band]

            crop = (slice(iy0 - oy0, iy1 - oy0), slice(ix0 - ox0, ix1 - ox0))

            for key in list(self.data2D[band].keys()):
                data = self.data2D[band][key]

                if isinstance(data, SegmentationImage):
                    self.data2D[band][key] = SegmentationImage(np.ascontiguousarray(data.data[crop]))
                else:
                    self.data2D[band][key] = data[crop]

                reg = self.reg[band].get(key)

                if reg is not None:
                    self.reg[band][key] = reg[crop]

            self.outer_box[band] = self.inner_box[band]

        self.overlap = 0

        self.metadata["overlap"] = 0
        self.metadata["outer_box"] = {band: [int(v) for v in box] for band, box in self.outer_box.items()}

        # Anything derived from the arrays is no longer valid.
        self.__dict__.pop('_segment_slices', None)

    def extract_data(
            self,
            bands: List[str],
            keywords: List[str],
            ):
        """
        Return a subset of the stored arrays as a nested dictionary.

        Either `bands` or `keywords` can be a list with a single
        element, but the intended use is not to have both of them so at
        the same time.

        Parameters
        ----------
        bands
            The bands to extract.
        keywords
            The names of the arrays to extract for every band.

        Returns
        -------
        dict
            The arrays as `extracted[band][keyword]`. They are
            references to the stored arrays, not copies.
        """
        extracted_data={}
        for band in bands:
            extracted_data[band]={}

            for keyword in keywords:
                extracted_data[band][keyword]=self.data2D[band][keyword]

        return extracted_data
    

class ConvolutionTile(BaseTile):
    """
    A tile whose detection array can be convolved.

    It is used in the smoothing step of the detection pipeline, where
    the detection array of each tile is convolved (for example with a
    Gaussian kernel) before the sources are detected.
    """

    def apply_convolution_function(self, band, convolution_function):
        """
        Replace the detection array of a band with its convolution.

        The WCS stored with the detection array is kept.

        Parameters
        ----------
        band : str
            The band whose `"detection_array"` is convolved.
        convolution_function : callable
            The function taking the 2D detection array and returning the
            convolved array.

        Raises
        ------
        ValueError
            If no `"detection_array"` has been added to the tile.
        """

        if 'detection_array' not in self.data_keywords:
            raise ValueError("Detection array not found in data keywords")

        self.add_data(band, "detection_array", convolution_function(self.data2D[band]["detection_array"]),
                      self.reg[band].get("detection_array"))


def _stored(det, segment, terrace):
    """
    Copy the cutout of the detection array that a source stores.

    The pixels outside the segment are set to zero: they belong to
    the background or to other sources and are not used. If
    `terrace` is given, the values inside the segment are replaced
    by their terrace levels (`attila.tiling.sources.terrace_values`),
    which a packed file reproduces exactly.

    Parameters
    ----------
    det : numpy.ndarray
        The cutout of the detection array on the box of the source.
    segment : numpy.ndarray
        The boolean footprint of the source in the box.
    terrace : tuple of float or None
        The threshold and the relative step of the terraces.

    Returns
    -------
    numpy.ndarray
        The cutout, as 32-bit floats.
    """
    stored = np.zeros(det.shape, dtype=np.float32)

    if terrace is None:
        stored[segment] = det[segment]
    else:
        stored[segment] = terrace_values(det[segment], *terrace)

    return stored


class DetectionTile(BaseTile):
    """
    A tile on which the source detection is run.

    It is used in the detection step of the pipeline, where a detection
    function (for example a thresholding with photutils
    `detect_sources`) turns the detection array of each tile into a
    segmentation map. The segments are then examined one by one: a
    segment that reaches the border of the cutout may continue outside
    it (`touches_border`) and is not trusted; a complete one becomes a
    `Source` in the pixel coordinates of the full image (`to_source`).
    Which cell a source belongs to is decided by the detection
    (`attila.detection.detection.detect_in_cells`), not by the tile.
    """

    def fix_zeros(self, fill):
        """
        Replace the zeros of the detection array with a fill value.

        The replacement is applied to the `"detection_array"` of every
        band of the tile.

        Parameters
        ----------
        fill : float
            The value assigned to the pixels equal to 0.
        """

        for band in self.bands:
            self.data2D[band]["detection_array"] = np.where(self.data2D[band]["detection_array"]==0, 
                                                            fill, self.data2D[band]["detection_array"])

    def apply_detection_function(self, band, detection_function):
        """
        Run a detection function on the detection array of a band.

        The integer label array of the result (0 for the background)
        is stored in the tile under the name `"segmap_data"`, with the
        WCS of the detection array.

        Parameters
        ----------
        band : str
            The band whose `"detection_array"` is used.
        detection_function : callable
            The function taking the 2D detection array and returning
            an integer label map, or an object with such a map in its
            attribute `data`, such as a photutils `SegmentationImage`.

        Raises
        ------
        ValueError
            If no `"detection_array"` has been added to the tile.
        """

        if 'detection_array' not in self.data_keywords:
            raise ValueError("Detection array not found in data keywords")

        segmap = detection_function(self.data2D[band]["detection_array"])

        self.add_data(band, "segmap_data", np.asarray(getattr(segmap, 'data', segmap)),
                      self.reg[band].get("detection_array"))

        self.__dict__.pop('_segment_slices', None)

    def segment_slices(self, band):
        """
        Return the bounding boxes of the segments inside the cutout.

        Parameters
        ----------
        band : str
            The band whose `"segmap_data"` is used.

        Returns
        -------
        list
            For the label `k`, the element `k - 1` is the pair of
            slices `(y, x)` of its bounding box in the cutout, or None
            if the label is not present
            (`scipy.ndimage.find_objects`). The list is computed once
            and kept.
        """
        cache = self.__dict__.setdefault('_segment_slices', {})

        if band not in cache:
            cache[band] = ndimage.find_objects(self.data2D[band]["segmap_data"])

        return cache[band]

    def labels(self, band):
        """
        Return the labels of the segments of the tile, in order.

        Parameters
        ----------
        band : str
            The band whose `"segmap_data"` is used.

        Returns
        -------
        list of int
            The labels that are present in the segmentation map.
        """
        return [label for label, obj_slices in enumerate(self.segment_slices(band), start=1)
                if obj_slices is not None]

    def label_at(self, band, y, x):
        """
        Return the label of the segment at a pixel of the full image.

        Parameters
        ----------
        band : str
            The band whose `"segmap_data"` is used.
        y, x : int
            The pixel, in the coordinates of the full image. It must
            lie inside the cutout.

        Returns
        -------
        int
            The label, 0 for the background.
        """
        y0, _, x0, _ = self.outer_box[band]

        return int(self.data2D[band]["segmap_data"][y - y0, x - x0])

    def overlaps_cell(self, band, label):
        """
        Tell whether a segment overlaps the bounding box of the cell.

        Parameters
        ----------
        band : str
            The band whose `"segmap_data"` is used.
        label : int
            The label of the segment.

        Returns
        -------
        bool
            `False` if the bounding box of the segment lies entirely
            in the margin of the tile.
        """
        iy0, iy1, ix0, ix1 = self.inner_box[band]
        oy0, _, ox0, _ = self.outer_box[band]

        sl_y, sl_x = self.segment_slices(band)[label - 1]

        return not (oy0 + sl_y.stop <= iy0 or oy0 + sl_y.start >= iy1
                    or ox0 + sl_x.stop <= ix0 or ox0 + sl_x.start >= ix1)

    def touches_border(self, band, label, image_shape):
        """
        Tell whether a segment reaches the border of the cutout.

        A border of the cutout that coincides with the border of the
        image does not count: the segment cannot continue beyond it.

        Parameters
        ----------
        band : str
            The band whose `"segmap_data"` is used.
        label : int
            The label of the segment.
        image_shape : tuple of int
            The shape `(n_y, n_x)` of the full image.

        Returns
        -------
        bool
            `True` if the segment may continue outside the cutout.
        """
        y0, y1, x0, x1 = self.outer_box[band]
        sl_y, sl_x = self.segment_slices(band)[label - 1]

        return ((sl_y.start == 0 and y0 > 0)
                or (sl_y.stop == y1 - y0 and y1 < image_shape[0])
                or (sl_x.start == 0 and x0 > 0)
                or (sl_x.stop == x1 - x0 and x1 < image_shape[1]))

    def segment_pixel(self, band, label):
        """
        Return one pixel of a segment, in full-image coordinates.

        Parameters
        ----------
        band : str
            The band whose `"segmap_data"` is used.
        label : int
            The label of the segment.

        Returns
        -------
        tuple of int
            The position `(y, x)` of the first pixel of the segment in
            raster order. It identifies the segment in any other
            cutout that contains it.
        """
        y0, _, x0, _ = self.outer_box[band]

        obj_slices = self.segment_slices(band)[label - 1]
        sl_y, sl_x = obj_slices

        segment = self.data2D[band]["segmap_data"][obj_slices] == label
        seed_y, seed_x = np.argwhere(segment)[0]

        return int(y0 + sl_y.start + seed_y), int(x0 + sl_x.start + seed_x)

    def to_source(self, band, label, det_terrace=None):
        """
        Turn a segment of the tile into a source of the full image.

        Parameters
        ----------
        band : str
            The band whose `"detection_array"` and `"segmap_data"` are
            used.
        label : int
            The label of the segment in the tile.
        det_terrace : tuple of float, optional
            The threshold and the relative step of the terraces of
            the detection cutout stored in the source (see `_stored`).
            None keeps the exact values.

        Returns
        -------
        Source
            The source: its footprint, the cutout of the detection
            array (zero outside the footprint), its bounding box in
            the full image, its area and its peak, the position
            `(y, x)` in the full image of the highest value of the
            detection array on the footprint. Its label is the one of
            the tile and its `cell_id` is None: both are assigned by
            the detection.
        """
        y0, _, x0, _ = self.outer_box[band]

        obj_slices = self.segment_slices(band)[label - 1]
        sl_y, sl_x = obj_slices

        segment = self.data2D[band]["segmap_data"][obj_slices] == label
        det = self.data2D[band]["detection_array"][obj_slices]

        # Peak of the detection array on the segment. `argmax` returns
        # the first maximum in raster order, which does not depend on
        # the cutout the segment is seen in.
        flat = np.argmax(np.where(segment, det, -np.inf))
        peak_y, peak_x = np.unravel_index(flat, segment.shape)

        return Source(
            segment=segment,
            det_arr=_stored(det, segment, det_terrace),
            label=label,
            area=int(np.count_nonzero(segment)),
            bbox=BoundingBox(ixmin=x0 + sl_x.start, ixmax=x0 + sl_x.stop,
                             iymin=y0 + sl_y.start, iymax=y0 + sl_y.stop),
            previous_label=0,
            peak=(int(y0 + sl_y.start + peak_y), int(x0 + sl_x.start + peak_x)),
        )
