"""
Containers for the single-band and multi-band images of a field.

This module is the entry point of the pipeline flow. `Field` reads
the FITS data and noise maps of every band of an observed field;
each band is stored as an `Image` (data, noise, WCS, header, pixel
scale and, when known, PSF) and the bands are collected in a
`MultibandImage`. The same classes are used for the cutouts made
around tiles and sources.

The images of one camera, on one pixel grid, form a `Dataset`, which
also says how its detection array is built. A `Field` holds one
dataset by default and more when images of other cameras are added
(`Field.add_dataset`); `Field.select` gives the field of one of
them, which is what the stages of the pipeline work on.

The other modules of this sub-package describe the images further:
`attila.field.psf` builds, measures and matches their PSFs, and
`attila.field.astrometry` ties their pixel grids to each other.
"""
import copy

import numpy as np

from astropy.wcs import WCS
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.coordinates import SkyCoord
from astropy import units as u

from typing import List, Dict, Optional, Tuple, Union, Iterator

from attila.utils.image_utils import compute_pixel_scale

from astropy.cosmology import units as cu

from astropy.visualization import make_lupton_rgb


def _mask_unphysical(data, max_abs_value, rows=512):
    """
    Blank the pixels of an image with non-physical values, in place.

    The finite pixels whose absolute value exceeds `max_abs_value`
    are set to NaN. The image is scanned in strips of rows, so a
    memory-mapped image is not loaded as a whole; astropy maps FITS
    files copy-on-write, so the file is not modified and only the
    memory pages that hold a blanked pixel are copied.

    Parameters
    ----------
    data : numpy.ndarray
        The image, modified in place. An image that cannot be
        written to is left unchanged.
    max_abs_value : float
        The largest absolute value that is accepted.
    rows : int
        The number of rows of a strip.

    Returns
    -------
    int
        The number of pixels that were blanked.
    """
    if not data.flags.writeable:
        return 0

    count = 0

    for start in range(0, data.shape[0], rows):
        strip = data[start:start + rows]

        # The comparison is False for NaN, which is left alone.
        bad = np.abs(strip) > max_abs_value

        if bad.any():
            strip[bad] = np.nan
            count += int(bad.sum())

    return count


class Field:
    """
    An observed field: the images and noise maps of all its bands.

    The images are read from FITS files at construction and stored in
    `multibandimages`. `compute_physical` optionally attaches a
    distance and the corresponding physical scale to the field.

    Attributes
    ----------
    bands : list of str
        The names of the bands, in the order of `obs_path_dict`.
    multibandimages : MultibandImage
        The images of all bands.
    cosmology : astropy.cosmology.Cosmology
        The cosmology, set by `compute_physical`.
    distance : astropy.units.Quantity
        The distance of the field in Mpc, set by `compute_physical`.
    redshift : astropy.units.Quantity
        The redshift derived from `distance`, set by
        `compute_physical`.
    angular_scale_dict : dict
        For every band, the physical scale in kpc / arcsec, set by
        `compute_physical`.
    datasets : dict
        The datasets of the field by name, see `Dataset`. The first
        one, `'main'`, holds the images read by the constructor.
    dataset : Dataset
        The dataset whose images are in `multibandimages`: `'main'`,
        or the one chosen with `select`.
    """
    

    def __init__(
            self, 
            obs_path_dict: Dict[str, str],
            extension=".fits",
            noise_type="rms",
            axis=0,  # Index (int) of the FITS HDU to read.
            max_abs_value=1e6
        ) -> None:
        """
        Read the data and noise FITS files of every band.

        For every band the files `<prefix>_data<extension>` and,
        depending on `noise_type`, `<prefix>_noise<extension>` or
        `<prefix>_weights<extension>` are opened, where `<prefix>` is
        the value of `obs_path_dict` for that band. The WCS and the
        pixel scale are derived from the header of the data file. The
        array read from the noise or weights file is stored unchanged in
        `Image.noise`.

        Parameters
        ----------
        obs_path_dict
            For every band, the path prefix of its FITS files (without
            the `_data` / `_noise` / `_weights` suffix and the
            extension).
        extension : str
            The file extension, including the dot.
        noise_type : str
            `"rms"` to read the `_noise` file, `"weights"` to read the
            `_weights` file. The weights are not converted to an RMS.
        axis : int
            The index of the HDU, in each FITS file, from which the data
            and the header are read.
        max_abs_value : float, optional
            The data pixels with an absolute value larger than this
            are not physical (for example the residuals of a failed
            interpolation) and are set to NaN in memory, see
            `_mask_unphysical`; the files are not modified. The
            number of pixels blanked in each band is stored in the
            attribute `masked_pixels`. The value is in the units of
            the images; None disables the check.

        Raises
        ------
        ValueError
            If `noise_type` is neither `"rms"` nor `"weights"`.
        """

        if noise_type not in ("rms", "weights"):
            raise ValueError("noise_type must be either 'rms' or 'weights'")

        self.bands = list(obs_path_dict.keys())

        # self.obs_dict = {}
        # self.header_dict = {}

        self.multibandimages = MultibandImage([])

        # Number of pixels blanked in every band, see `max_abs_value`.
        self.masked_pixels = {}

        for band in self.bands:

            data_path = obs_path_dict[band] + "_data"+extension

            # The files are left open: the arrays are memory-mapped.
            hdu = fits.open(data_path)[axis]
            data = hdu.data
            header = hdu.header

            if max_abs_value is not None:
                self.masked_pixels[band] = _mask_unphysical(data, max_abs_value)

            if noise_type == "rms":
                noise_path = obs_path_dict[band] + "_noise"+extension
                noise = fits.open(noise_path)[axis].data
            elif noise_type == "weights":
                noise_path = obs_path_dict[band] + "_weights"+extension
                noise = fits.open(noise_path)[axis].data

            self.multibandimages.append(
                Image(
                    band=band, 
                    data=data, 
                    noise=noise, 
                    pixel_scale=compute_pixel_scale(WCS(header)), 
                    header=header, 
                    wcs=WCS(header)
                )
            )

            # self.obs_dict[band] = {"data": data, "noise": noise}
            # self.header_dict[band] = header

        # self.wcs_dict = {band: WCS(header) for band, header in self.header_dict.items()}

        # self.pixel_scale_dict = {band: compute_pixel_scale(wcs) for band, wcs in self.wcs_dict.items()}


    def compute_physical(
            self, 
            cosmology,
            distance: u.Quantity
            ) -> None:
        """
        Attach a distance and the derived physical quantities.

        The distance is converted to Mpc and interpreted as a comoving
        distance to obtain the redshift in the given cosmology. The
        physical scale at that redshift, the inverse of
        `cosmology.arcsec_per_kpc_proper`, is stored for every band (the
        value is the same for all bands); it is the scale given by the
        angular diameter distance, and this convention was chosen
        because it matches the NED cosmology calculator. The results
        are stored in the
        attributes `cosmology`, `distance`, `redshift` and
        `angular_scale_dict`.

        Parameters
        ----------
        cosmology : astropy.cosmology.Cosmology
            The cosmology used for the conversions.
        distance
            The distance of the field, as a length quantity.
        """
    
        self.cosmology = cosmology

        self.distance = distance.to(u.Mpc)

        self.redshift = self.distance.to(cu.redshift, cu.redshift_distance(cosmology, kind='comoving', zmax=1000))

        self.angular_scale_dict = {band: (1/self.cosmology.arcsec_per_kpc_proper(self.redshift)) for band in self.bands}

    # Name of the dataset built from the images of the constructor.
    main_dataset = 'main'

    @property
    def datasets(self) -> Dict[str, "Dataset"]:
        """
        The datasets of the field, by name.

        The dataset `'main'` is built at the first access from the
        images read by the constructor. Its detection band is named
        after its bands alone (`'gr'` for g and r), as in the fields
        without datasets.

        Raises
        ------
        ValueError
            If the images read by the constructor do not share one
            pixel grid: they are then not one dataset.
        """
        if getattr(self, '_datasets', None) is None:
            main = Dataset(
                self.main_dataset,
                self.multibandimages,
                detection={'band': ''.join(self.bands)},
            )

            self._datasets = {self.main_dataset: main}
            self._selected = self.main_dataset

        return self._datasets

    @property
    def dataset(self) -> "Dataset":
        """
        The dataset whose images are in `multibandimages`.

        The zero points of a dataset that has none are those of the
        field (the attribute `zpt`), when they are set.
        """
        dataset = self.datasets[self._selected]

        if dataset.zero_points is None and hasattr(self, 'zpt'):
            dataset.zero_points = self.zpt

        return dataset

    def add_dataset(self, dataset: "Dataset") -> None:
        """
        Add the images of another camera to the field.

        The images, bands and zero points of the field itself do not
        change: `select` gives the field of the new dataset.

        Parameters
        ----------
        dataset
            The dataset to add.

        Raises
        ------
        ValueError
            If the field already has a dataset with that name.
        """
        if dataset.name in self.datasets:
            raise ValueError(f"The field already has a dataset named '{dataset.name}'")

        self._datasets[dataset.name] = dataset

    def select(self, name: str) -> "Field":
        """
        Return the field of one dataset.

        The result is a `Field` whose `bands`, `multibandimages` and
        `zpt` are those of the dataset, with the distance and the
        cosmology of this field. The images and the datasets are
        shared, not copied. The stages of the pipeline, `Extinction`
        and `Properties` take it as any other field.

        Parameters
        ----------
        name
            The name of the dataset.

        Returns
        -------
        Field
            The field of the dataset.

        Raises
        ------
        KeyError
            If the field has no dataset with that name.
        """
        if name not in self.datasets:
            raise KeyError(f"The field has no dataset named '{name}': it has {list(self.datasets)}")

        dataset = self._datasets[name]

        field = copy.copy(self)

        field._selected = name
        field.bands = list(dataset.bands)
        field.multibandimages = dataset.images

        if dataset.zero_points is not None:
            field.zpt = dataset.zero_points
        elif name != self._selected and hasattr(field, 'zpt'):
            # The zero points of another dataset do not apply.
            del field.zpt

        if hasattr(self, 'angular_scale_dict'):
            # The physical scale is the same for every band.
            scale = next(iter(self.angular_scale_dict.values()))

            field.angular_scale_dict = {band: scale for band in field.bands}

        return field
        

class Image:
    """
    A single-band image with its noise map and astrometry.

    Attributes
    ----------
    band : str
        The name of the band.
    data : numpy.ndarray
        The 2D science image, with axes `(y, x)`.
    noise : numpy.ndarray
        The 2D noise map, with the same shape as `data`.
    pixel_scale
        The pixel scale, as returned by `compute_pixel_scale` (arcsec
        per pixel).
    wcs : astropy.wcs.WCS
        The WCS of `data`.
    header : astropy.io.fits.Header
        The FITS header the image comes from.
    psf : numpy.ndarray or None
        The PSF of the image: a 2D array with an odd number of pixels
        per side, the peak on the central pixel, normalised to a unit
        sum. None until it is assigned or built with `build_psf`. The
        cutouts of the image share it.
    psf_oversampling : int
        The oversampling of `psf` with respect to the image pixels.
    ax : matplotlib.axes.Axes
        The axes of the last call to `plot`.
    """
    def __init__(
            self, 
            band: str,
            data: np.ndarray, 
            noise: np.ndarray, 
            pixel_scale: float,
            header: fits.Header,
            wcs: WCS,
            psf: Optional[np.ndarray] = None,
            psf_oversampling: int = 1,
        ) -> None:
        """
        Store the data, the noise and the astrometry of the image.

        Parameters
        ----------
        band
            The name of the band.
        data
            The 2D science image, with axes `(y, x)`.
        noise
            The 2D noise map, with the same shape as `data`.
        pixel_scale
            The pixel scale (arcsec per pixel).
        header
            The FITS header of the image.
        wcs
            The WCS of `data`.
        psf
            The PSF of the image, if known.
        psf_oversampling
            The oversampling of `psf` with respect to the image
            pixels.
        """
        
        self.band = band
        self.data = data
        self.noise = noise
        self.pixel_scale = pixel_scale
        self.wcs = wcs
        self.header = header
        self.psf = psf
        self.psf_oversampling = psf_oversampling

    @property
    def wcs(self) -> WCS:
        """
        The world coordinate system of the image.

        For a cutout made with `cutout_pixels` the WCS is built from
        that of the parent image the first time it is requested.
        """
        if self._wcs is None and getattr(self, '_parent_wcs', None) is not None:
            self._wcs = self._parent_wcs[self._parent_slices]

        return self._wcs

    @wcs.setter
    def wcs(self, wcs):
        """Set the world coordinate system of the image."""
        self._wcs = wcs

    @property
    def shape(self) -> Tuple[int, int]:
        """The shape `(ny, nx)` of the data array."""
        return self.data.shape
    
    @property
    def SNR(self) -> np.ndarray:
        """The signal-to-noise map, `data / noise`, pixel by pixel."""
        return self.data / self.noise

    def cutout(self, position: SkyCoord, size: u.Quantity) -> Cutout2D:
        """
        Return a cutout of the image around a sky position.

        The data and the noise are cut with `astropy.nddata.Cutout2D` in
        `"partial"` mode, so a cutout crossing the image border is
        padded with the `Cutout2D` fill value. The new image carries the
        WCS of the cutout, while `header` is the header of the parent
        image and the pixel scale is recomputed from that header.

        Parameters
        ----------
        position
            The sky position of the centre of the cutout.
        size
            The size of the cutout, as accepted by `Cutout2D`: a single
            quantity for a square or a `(ny, nx)` pair, in angular units
            or pixels.

        Returns
        -------
        Image
            The cutout as a new image of the same band.
        """

        data_cutout = Cutout2D(self.data, position, size, wcs=self.wcs, mode='partial')
        noise_cutout = Cutout2D(self.noise, position, size, wcs=self.wcs, mode='partial')

        # updated_header = header.copy().update(data_cutout.wcs.to_header())

        return Image(
            band=self.band,
            data=data_cutout.data,
            noise=noise_cutout.data,
            pixel_scale=compute_pixel_scale(WCS(self.header)), 
            wcs=data_cutout.wcs, 
            header=self.header,
            psf=self.psf,
            psf_oversampling=self.psf_oversampling)

    def cutout_pixels(self, y0: int, y1: int, x0: int, x1: int) -> "Image":
        """
        Return the cutout of a pixel box, without any sky conversion.

        The data and the noise are sliced on the box; the result
        shares its memory with this image. The pixel scale is the one
        of this image, and the WCS of the cutout is only built if it
        is requested, so the method is much faster than `cutout` when
        many small cutouts are needed.

        Parameters
        ----------
        y0, y1, x0, x1
            The limits of the box in pixels, with exclusive upper
            limits. The box must lie inside the image.

        Returns
        -------
        Image
            The cutout, with the header of this image.
        """
        box = (slice(y0, y1), slice(x0, x1))

        image = Image(
            band=self.band,
            data=self.data[box],
            noise=self.noise[box],
            pixel_scale=self.pixel_scale,
            wcs=None,
            header=self.header,
            psf=self.psf,
            psf_oversampling=self.psf_oversampling)

        image._parent_wcs = self.wcs
        image._parent_slices = box

        return image
    
    def build_psf(self, x, y, oversampling: int = 1, **kwargs):
        """
        Build the PSF of the image from the positions of stars.

        The effective PSF is built by `attila.field.psf.build_epsf`
        on the data of the image and stored in `psf`, with its
        oversampling in `psf_oversampling`. The cutouts made from the
        image afterwards carry it, so that it reaches the fits
        (`attila.fitting.deblend_2D.AP_initialize`).

        Parameters
        ----------
        x, y : array_like
            The positions of the stars, 0-based pixels of the image.
        oversampling
            The oversampling of the PSF with respect to the image.
        **kwargs
            Passed to `build_epsf` (stamp size, iterations,
            recentring, background subtraction).

        Returns
        -------
        astropy.table.Table
            One row per input star, as returned by `build_epsf`.
        """
        # Imported here: the PSF tools are not needed to load a field.
        from attila.field.psf import build_epsf

        self.psf, stars = build_epsf(self.data, x, y, oversampling=oversampling, **kwargs)
        self.psf_oversampling = oversampling

        return stars

    def plot(self, ax, additional_plotting=None, **kwargs):
        """
        Show the signal-to-noise map of the image on the given axes.

        The segmentation maps given in `additional_plotting` are drawn
        on top, semi-transparent. The axis frame is hidden and the axes
        are stored in the attribute `ax`.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes on which the image is drawn.
        additional_plotting : dict, optional
            The overlays. The recognised keys are `"detection"` (drawn
            with alpha 0.25) and `"deblending"` (alpha 0.1); the values
            are objects with an `imshow` method and a `cmap` attribute,
            such as a photutils `SegmentationImage`. If None nothing is
            overlaid.
        **kwargs
            Passed to `matplotlib.axes.Axes.imshow`.
        """

        self.ax = ax

        self.ax.imshow(self.SNR, **kwargs)

        if isinstance(additional_plotting, dict):  
            if "detection" in additional_plotting:
                additional_plotting["detection"].imshow(ax=self.ax, cmap=additional_plotting["detection"].cmap, alpha=0.25)

            if "deblending" in additional_plotting:
                additional_plotting["deblending"].imshow(ax=self.ax, cmap=additional_plotting["deblending"].cmap, alpha=0.1)


        self.ax.axis("off")

class MultibandImage:
    """
    An ordered collection of single-band images of the same region.

    The images can be accessed by band name (`multiband["g"]`) and
    iterated over in the order they were added.

    Attributes
    ----------
    image_list : list of Image
        The single-band images.
    bands : list of str
        The names of the bands, in the same order as `image_list`.
    ax : matplotlib.axes.Axes
        The axes of the last call to `plot_color`.
    """
    def __init__(
            self, 
            image_list: List[Image]
        ) -> None:
        """
        Store the list of images and the names of their bands.

        Parameters
        ----------
        image_list
            The single-band images. The list is stored by reference and
            is extended in place by `append`.
        """
        
        self.image_list = image_list

        self.bands = [image.band for image in image_list]

    def __getitem__(self, band: str) -> Image:
        """Return the image of the given band name."""
        return self.image_list[self.bands.index(band)]

    def __iter__(self) -> Iterator[Image]:
        """Iterate over the single-band images."""
        return iter(self.image_list)

    def append(self, image: Image) -> None:
        """Add an image, and its band name, to the collection."""
        self.image_list.append(image)
        self.bands.append(image.band)
    
    def cutout(self, position: SkyCoord, size: u.Quantity):
        """
        Return the cutouts of all bands around a sky position.

        Parameters
        ----------
        position
            The sky position of the centre of the cutout.
        size
            The size of the cutout, as in `Image.cutout`.

        Returns
        -------
        MultibandImage
            The collection of the single-band cutouts.
        """
        return MultibandImage([image.cutout(
            position, 
            size
            ) for image in self.image_list])

    def cutout_pixels(self, y0: int, y1: int, x0: int, x1: int) -> "MultibandImage":
        """
        Return the cutout of a pixel box in every band.

        All the bands must share the same pixel grid. See
        `Image.cutout_pixels`.

        Parameters
        ----------
        y0, y1, x0, x1
            The limits of the box in pixels, with exclusive upper
            limits.

        Returns
        -------
        MultibandImage
            The cutouts of all the bands.
        """
        return MultibandImage([image.cutout_pixels(y0, y1, x0, x1) for image in self.image_list])

    def property_dict(self, key: Union[List, str]) -> Dict[str, np.ndarray]:
        """
        Collect one or more attributes of the images in a dictionary.

        Parameters
        ----------
        key
            The name of an `Image` attribute (for example `"data"`,
            `"noise"`, `"wcs"` or `"header"`) or a list of such names.

        Returns
        -------
        dict
            If `key` is a string, the attribute of every band as `{band:
            value}`. If it is a list, a nested dictionary `{band: {name:
            value}}`. For any other type None is returned.
        """

        if isinstance(key, list):
            return {image.band: {k: getattr(image, k) for k in key} for image in self.image_list}
        if isinstance(key, str):
            return {image.band: getattr(image, key) for image in self.image_list}

    def plot_color(self, ax, additional_plotting=None, Q=25, stretch=75):
        """
        Show a colour composite of the bands on the given axes.

        The composite is built with
        `astropy.visualization.make_lupton_rgb`. With two bands the
        first is used as blue, the second as red and their
        pixel-by-pixel mean as green. With three bands they are used, in
        order, as blue, green and red. The image is drawn with the
        origin in the lower left corner, the axis frame is hidden and
        the axes are stored in the attribute `ax`.

        If `additional_plotting` contains the keys `"detection"` or
        `"deblending"`, the segmentation images stored under them are
        overlaid with their own colour maps, as in `Image.plot`.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes on which the image is drawn.
        additional_plotting : dict, optional
            The segmentation maps to overlay (see above). If None
            nothing is overlaid.
        Q : float
            The asinh softening parameter of the Lupton scaling.
        stretch : float
            The linear stretch of the Lupton scaling.

        Raises
        ------
        ValueError
            If the collection has one band or more than three bands.
        """

        self.ax = ax

        if len(self.bands) == 1:
            raise ValueError("The image must have at least two bands.")
        
        elif len(self.bands) == 2:
            blue_image_data = self[self.bands[0]].data
            red_image_data = self[self.bands[1]].data

            green_image_data = np.stack((blue_image_data, red_image_data), axis=-1).mean(axis=-1)

        elif len(self.bands) == 3:
            blue_image_data = self[self.bands[0]].data
            green_image_data = self[self.bands[1]].data
            red_image_data = self[self.bands[2]].data

        else:
            raise ValueError("The image must have at most three bands. Decide how to deal with it")
        
        color_image = make_lupton_rgb(
                red_image_data, 
                green_image_data, 
                blue_image_data, 
                Q=Q, stretch=stretch)

        self.ax.imshow(color_image, origin='lower')

        if isinstance(additional_plotting, dict):  
            if "detection" in additional_plotting:
                additional_plotting["detection"].imshow(ax=self.ax, cmap=additional_plotting["detection"].cmap, alpha=0.25)

            if "deblending" in additional_plotting:
                additional_plotting["deblending"].imshow(ax=self.ax, cmap=additional_plotting["deblending"].cmap, alpha=0.1)

        self.ax.axis("off")

            




    
        

class Dataset:
    """
    The images of one camera, which share one pixel grid and units.

    A dataset is the unit on which the images are worked on: the
    detection, the deblending and the measurements run on one dataset
    at a time, on its own pixels, and the results of several datasets
    are combined afterwards as sources (`Sources.project_to`). The
    VST g and r images are one dataset, the near-infrared J and Ks
    images of another camera a second one.

    The dataset also holds the recipe of its detection array: the
    signal-to-noise ratio of the weighted sum of some of its bands,

        S/N = sum(w_i d_i) / sqrt(sum(w_i^2 n_i^2))

    smoothed with a Gaussian kernel whose width is given on the sky,
    so that the recipe does not depend on the pixel scale.

    Attributes
    ----------
    name : str
        The name of the dataset, for example `'vst'` or `'nir'`.
    images : MultibandImage
        The images of the bands.
    bands : list of str
        The names of the bands.
    header : astropy.io.fits.Header
        The header of the grid, that of the first band.
    wcs : astropy.wcs.WCS
        The WCS of the grid.
    pixel_scale : astropy.units.Quantity
        The pixel scale of the grid, in arcsec / pixel.
    shape : tuple of int
        The shape of the images, (ny, nx).
    zero_points : dict or None
        The zero point of every band, in magnitudes.
    units : str or dict
        The units of the images, one for all the bands or one per
        band. They are recorded, not used.
    filters : list of str or None
        The names of the filter curves of the bands, in the order of
        `bands`, as `Extinction` wants them (for example
        `'SLOAN_SDSS.g'`).
    detection : dict
        The recipe of the detection array, with the keys `'bands'`
        (the bands that are summed), `'weights'` (one per band),
        `'sigma'` (the standard deviation of the smoothing kernel as
        an angle, or None) and `'band'` (the name of the detection
        band in the tiling).
    """

    def __init__(
            self,
            name: str,
            images: "MultibandImage",
            zero_points: Optional[Dict[str, float]] = None,
            units: Union[str, Dict[str, str]] = 'counts',
            psf_fwhm: Optional[Dict[str, float]] = None,
            filters: Optional[List[str]] = None,
            detection: Optional[Dict] = None,
            tolerance: float = 1e-3,
        ) -> None:
        """
        Group images on one grid and set the detection recipe.

        Parameters
        ----------
        name
            The name of the dataset.
        images
            The images of the bands, or a list of `Image`.
        zero_points
            The zero point of every band, in magnitudes.
        units
            The units of the images, see the attribute.
        psf_fwhm
            The FWHM of the PSF of the bands, in arcsec. For the
            bands that are not given it is measured on the PSF of the
            image, see the property `psf_fwhm`.
        filters
            The names of the filter curves of the bands, see the
            attribute.
        detection
            The recipe of the detection array; any of its keys can be
            left out. By default all the bands are summed with weight
            1, the width of the kernel is left to the stage that
            smooths (`'sigma'` is None) and the detection band is
            named `'<name>:<bands>'`, for example `'nir:JKs'`. The
            weights are a dictionary by band or a sequence in the
            order of the bands.
        tolerance
            The largest difference, in pixels, between the positions
            that two bands give to the same point of the sky.

        Raises
        ------
        ValueError
            If the dataset has no image, if the images do not share
            one pixel grid, or if the recipe names a band that the
            dataset does not have, a weight for only some of its
            bands or a width that is not an angle.
        """
        if not isinstance(images, MultibandImage):
            images = MultibandImage(list(images))

        if len(images.bands) == 0:
            raise ValueError("A dataset needs at least one image")

        self.name = name
        self.images = images
        self.bands = list(images.bands)

        first = images[self.bands[0]]

        _check_same_grid(list(images), tolerance)

        self.header = first.header
        self.wcs = first.wcs
        self.pixel_scale = first.pixel_scale
        self.shape = tuple(first.data.shape)

        self.zero_points = zero_points
        self.units = units
        self.filters = filters

        self._psf_fwhm = dict(psf_fwhm or {})

        self.detection = self._detection_recipe(detection or {})

    def __repr__(self) -> str:
        return f"Dataset('{self.name}', bands={self.bands}, shape={self.shape})"

    def _detection_recipe(self, detection: Dict) -> Dict:
        """Complete and check the recipe of the detection array."""
        unknown = set(detection) - {'bands', 'weights', 'sigma', 'band'}

        if unknown:
            raise ValueError(f"Unknown keys in the detection recipe: {sorted(unknown)}")

        bands = list(detection.get('bands') or self.bands)

        missing = [band for band in bands if band not in self.bands]

        if missing:
            raise ValueError(f"The dataset '{self.name}' has no band {missing}")

        weights = detection.get('weights')

        if weights is None:
            weights = {band: 1.0 for band in bands}
        elif not isinstance(weights, dict):
            if len(weights) != len(bands):
                raise ValueError("The detection recipe needs one weight per band")

            weights = dict(zip(bands, weights))
        elif set(weights) != set(bands):
            raise ValueError("The detection recipe needs one weight per band")

        sigma = detection.get('sigma')

        if sigma is not None:
            try:
                sigma = u.Quantity(sigma).to(u.arcsec)
            except u.UnitConversionError:
                raise ValueError("The width of the detection kernel must be an angle, for example 0.4 * u.arcsec")

        return {
            'bands': bands,
            'weights': {band: float(weights[band]) for band in bands},
            'sigma': sigma,
            'band': detection.get('band') or f"{self.name}:{''.join(bands)}",
        }

    @property
    def detection_band(self) -> str:
        """The name of the detection band of the dataset in a tiling."""
        return self.detection['band']

    @property
    def psf_fwhm(self) -> Dict[str, Optional[float]]:
        """
        The FWHM of the PSF of every band, in arcsec.

        The values given at construction are returned as they are.
        For the other bands the FWHM is measured on the PSF of the
        image (`Image.psf`, see `attila.field.psf.psf_fwhm`); it is
        None for the bands that have no PSF.
        """
        from attila.field.psf import psf_fwhm

        fwhm = {}

        for band in self.bands:
            image = self.images[band]

            if band in self._psf_fwhm:
                fwhm[band] = self._psf_fwhm[band]
            elif getattr(image, 'psf', None) is not None:
                scale = u.Quantity(image.pixel_scale).value / image.psf_oversampling

                fwhm[band] = float(psf_fwhm(image.psf) * scale)
            else:
                fwhm[band] = None

        return fwhm

    def sigma_pixels(self, default: Optional[float] = None) -> Optional[float]:
        """
        Return the width of the detection kernel in pixels.

        Parameters
        ----------
        default
            The value returned when the recipe gives no width, in
            pixels.

        Returns
        -------
        float or None
            The standard deviation of the kernel in pixels of the
            grid of the dataset.
        """
        sigma = self.detection['sigma']

        if sigma is None:
            return default

        return float(sigma.to_value(u.arcsec) / u.Quantity(self.pixel_scale).value)

    def signal_to_noise(self, data: Dict[str, np.ndarray], noise: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Return the signal-to-noise ratio of the weighted sum of the bands.

        This is the detection array of the dataset before smoothing:
        `sum(w_i d_i) / sqrt(sum(w_i^2 n_i^2))` over the bands of the
        recipe. Where the noise is zero or a value is not finite the
        result is not finite.

        Parameters
        ----------
        data
            The data of the bands of the recipe, on the same pixels:
            the full images or the same cutout of each.
        noise
            The RMS noise maps, as `data`.

        Returns
        -------
        numpy.ndarray
            The signal-to-noise ratio, with the shape of the inputs.
        """
        weights = self.detection['weights']

        signal, variance = None, None

        for band in self.detection['bands']:
            weight = weights[band]

            # A weight of 1 leaves the arrays as they are.
            term = data[band] if weight == 1 else weight * data[band]
            sigma = noise[band] if weight == 1 else weight * noise[band]

            signal = term if signal is None else signal + term
            variance = sigma**2 if variance is None else variance + sigma**2

        with np.errstate(divide='ignore', invalid='ignore'):
            return signal / np.sqrt(variance)


def _check_same_grid(images: List["Image"], tolerance: float = 1e-3) -> None:
    """
    Check that images share one pixel grid.

    The shapes must be equal, and the corners and the centre of the
    first image must fall on the same pixels of the others.

    Parameters
    ----------
    images
        The images to compare.
    tolerance
        The largest accepted difference, in pixels.

    Raises
    ------
    ValueError
        If an image has another shape or another grid.
    """
    first = images[0]

    ny, nx = first.data.shape

    x = np.array([0, nx - 1, 0, nx - 1, (nx - 1) / 2])
    y = np.array([0, 0, ny - 1, ny - 1, (ny - 1) / 2])

    sky = first.wcs.pixel_to_world(x, y)

    for image in images[1:]:
        if tuple(image.data.shape) != (ny, nx):
            raise ValueError(
                f"The bands '{first.band}' and '{image.band}' do not share one pixel grid: "
                f"their shapes are {(ny, nx)} and {tuple(image.data.shape)}. "
                "Images on different grids are different datasets."
            )

        x_other, y_other = image.wcs.world_to_pixel(sky)

        shift = float(np.max(np.hypot(x_other - x, y_other - y)))

        if not shift <= tolerance:
            raise ValueError(
                f"The bands '{first.band}' and '{image.band}' do not share one pixel grid: "
                f"the same sky positions are up to {shift:.3g} pixels apart. "
                "Images on different grids are different datasets."
            )
