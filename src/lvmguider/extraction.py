#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2022-08-22
# @Filename: extraction.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import pathlib
import warnings

import numpy
import polars
import seaborn
import sep
from astropy.io import fits
from astropy.modeling.fitting import LevMarLSQFitter
from astropy.modeling.models import Gaussian1D
from astropy.stats import sigma_clip
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from numpy.typing import NDArray

from lvmguider.tools import (
    dataframe_from_model,
    get_dark_subtracted_data,
    get_raw_extension,
)


__all__ = ["extract_marginal", "extract_sources", "sextractor_quick"]


seaborn.set_color_codes("deep")


def sextractor_quick(
    data: NDArray,
    threshold: float = 5.0,
    clean: bool = True,
    minarea: int = 10,
    return_background: bool = False,
) -> polars.DataFrame | tuple[polars.DataFrame, NDArray]:
    """Runs a quick extraction using SExtractor (sep).

    Parameters
    ----------
    data
        The array from which to extract sources.
    threshold
        The threshold for detections, in sigmas above the background.
    clean
        Applies some reasonable cuts to select only star-like objects
        (eccentricity greater than 0.05 and less than 0.8).
    minarea
        Minimum number of pixels in the detected regions.
    return_background
        Whether to return the background image.

    Returns
    -------
    extractions
        A data frame with the output of ``sep.extract``. If
        ``return_background=True`` a second element is returned with
        the background image.

    """

    data = data.astype("f8")

    back = sep.Background(data)
    background: NDArray[numpy.float32] = back.back()
    rms = back.globalrms

    stars = sep.extract(data - background, threshold, err=rms, minarea=minarea)

    a, b, ecc = polars.col("a"), polars.col("b"), polars.col("ecc")

    df = polars.DataFrame({name: stars[name] for name in stars.dtype.names})
    df = df.with_columns(ecc=(a**2 - b**2).sqrt() / a)

    if clean:
        df = df.filter(polars.col("cpeak") < 60000, ecc < 0.8, ecc > 0.05)

    df = df.filter(polars.col("tnpix") > minarea)

    if return_background:
        return df, background

    return df


def get_marginal(
    data: NDArray,
    x: int,
    y: int,
    box_size: int,
    axis: int = 0,
    normalise: bool | float = True,
):
    """Returns the marginal distribution around a point.

    Parameters
    ----------
    data
        The image array.
    x
        The x coordinate of the centre of the box. If not an integer, it's
        truncated.
    y
        The y coordinate of the centre of the box.
    box_size
        The size of the box around the ``x,y`` coordinates. Either an
        odd number or the closes odd number will be used.
    axis
        The axis of ``data`` along which to collapse the image.
    normalise
        Whether to normalise the marginal distribution. If a number, the
        amount by which to normalise.

    Returns
    -------
    marginal
        The normalised marginal distribution of the box around ``x,y``
        summed along axis ``axis``.

    """

    box_size = int(box_size)
    if box_size % 2 == 0:
        box_size += 1

    x = int(x)
    y = int(y)

    half = box_size // 2
    y0, x0 = max(y - half, 0), max(x - half, 0)
    region = data[y0 : y + half + 1, x0 : x + half + 1]

    # If the box extends beyond the image, the pixels outside of it are zero.
    box = numpy.zeros((box_size, box_size), dtype=data.dtype)
    y0, x0 = y0 - (y - half), x0 - (x - half)
    box[y0 : y0 + region.shape[0], x0 : x0 + region.shape[1]] = region

    marginal = box.sum(axis=axis)

    if normalise is not False:
        if normalise is True:
            marginal /= marginal[box_size // 2 - 3 : box_size // 2 + 3].max()
        else:
            marginal /= normalise

    return marginal


def fit_gaussian_to_marginal(
    data: NDArray,
    x: int,
    y: int,
    box_size: int,
    axis: int = 0,
    peak: float | None = None,
    sigma_0: float | None = None,
):
    """Fits the marginal distribution with a 1D Gaussian.

    Parameters
    ----------
    data
        The image array.
    x
        The x coordinate of the centre of the box. If not an integer, it's
        truncated.
    y
        The y coordinate of the centre of the box.
    box_size
        The size of the box around the ``x,y`` coordinates. Either an
        odd number or the closes odd number will be used.
    axis
        The axis of ``data`` along which to collapse the image.
    peak
        The peak of the detection. If passed, used for normalisation.
    sigma_0
        An initial estimate of the sigma of the Gaussian to fit.

    Returns
    -------
    fit
        A tuple containing the mean of the fitted Gaussian, the fitted sigma,
        and the RMS of the residuals between the original data and the fit.

    """

    box_size = int(box_size)
    if box_size % 2 == 0:
        box_size += 1

    x = int(x)
    y = int(y)

    marginal = get_marginal(
        data,
        x,
        y,
        box_size,
        axis=axis,
        normalise=True if peak is None else peak,
    )
    xx = numpy.arange(marginal.size)

    fitter = LevMarLSQFitter()
    model = Gaussian1D(2, box_size / 2, sigma_0)
    model.amplitude.bounds = (0.1, 1.1)

    valid = 1
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        try:
            gg = fitter(model, xx, marginal)
        except Exception:
            return (-1, -1, -1, 0)

        if fitter.fit_info["cov_x"] is None:
            valid = 0

    rms = numpy.sqrt(numpy.sum((marginal - gg(xx)) ** 2) / (len(xx) - 1))

    # Collapsing the image along the first axis returns the profile along x.
    if axis == 0:
        mean = x + gg.mean - box_size // 2
    else:
        mean = y + gg.mean - box_size // 2

    return (mean, gg.stddev.value, rms, valid)


def extract_marginal(
    data: NDArray,
    threshold: float = 3.0,
    box_size: int = 51,
    sigma_0: float | None = None,
    max_detections: int | None = None,
    exclude_border: bool = True,
    sextractor_quick_options: dict | None = None,
    plot: pathlib.Path | str | None = None,
    n_rows_plot: int = 9,
    plot_title: str | None = None,
):
    """Extracts regions from an image and fit them using the marginal distribution.

    Parameters
    ----------
    data
        The image array.
    threshold
        The threshold for detections, in sigmas above the background.
    box_size
        The size of the box around the ``x,y`` coordinates. Either an
        odd number or the closes odd number will be used.
    sigma_0
        An initial estimate of the sigma of the Gaussian to fit.
    max_detections
        If passed, the maximum number of detections to fit. If the number
        of SExtractor detections is larger than ``max_detections`` the top
        ones, sorted by flux, will be used.
    exclude_border
        Reject regions that are closer to the border of the image than
        ``box_size``.
    sextractor_quick_options
        Additional parameters to pass to `.sectractor_quick`.
    plot
        If `None`, no plots will be produced. Otherwise it must
        be the path where to write the PDF with the plot.
    n_rows_plot
        How many regions per page to plot.
    plot_title
        A title to be added to the plot.

    Returns
    -------
    extractions
        A data frame with the extracted regions. It includes all the
        usual columns from ``sep.extract`` plus ``x1``, ``xstd``, ``xrms``
        (and same for ``y``) with the mean, sigma, and RMS for the given
        axis obtained by fitting the marginal distribution (see
        `.fit_gaussian_to_marginal`).

    """

    if sextractor_quick_options is None:
        sextractor_quick_options = {}

    data = data.astype("f8")

    sextractor_quick_options.pop("threshold", None)
    sextractor_quick_options.pop("return_background", None)

    sex_detections, back = sextractor_quick(
        data,
        threshold=threshold,
        return_background=True,
        **sextractor_quick_options,
    )

    assert isinstance(sex_detections, polars.DataFrame)
    assert isinstance(back, numpy.ndarray)

    # Add all the columns of the data model, with the correct types.
    detections = dataframe_from_model("SOURCES", sex_detections)

    if exclude_border:
        x, y = polars.col("x"), polars.col("y")
        detections = detections.filter(
            x > box_size // 2,
            x < data.shape[1] - box_size // 2,
            y > box_size // 2,
            y < data.shape[0] - box_size // 2,
        )

    detections = detections.sort("flux", descending=True, maintain_order=True)
    if max_detections:
        detections = detections.head(max_detections)

    if len(detections) == 0:
        return detections

    back = sep.Background(data)

    sub = data - back.back()
    assert sub is not None

    for axis, ax in [(0, "x"), (1, "y")]:
        fits_ax = [
            fit_gaussian_to_marginal(sub, x, y, box_size, axis=axis, sigma_0=sigma_0)
            for x, y in detections.select("x", "y").iter_rows()
        ]

        names = [f"{ax}1", f"{ax}std", f"{ax}rms", f"{ax}fitvalid"]
        detections = detections.with_columns(
            polars.Series(name, numpy.array(values, float)).cast(
                detections.schema[name]
            )
            for name, values in zip(names, zip(*fits_ax))
        )

    # Calculate FWHM as average of xstd and ystd.
    fwhm = 0.5 * (detections["xstd"] + detections["ystd"]).to_numpy().astype("f4")
    fwhm = (fwhm.astype("f8") * 2.355).astype("f4")

    valid = detections.select(
        (polars.col("xfitvalid") != 0) & (polars.col("yfitvalid") != 0)
    )
    valid = valid.to_series().to_numpy().copy()

    # Reject non-stellar objects and mark them as invalid.
    valid[valid] = ~sigma_clip(fwhm[valid], sigma=2).mask

    detections = detections.with_columns(
        polars.Series("fwhm", fwhm, dtype=polars.Float32),
        polars.Series("valid", valid).cast(polars.Int8),
    )

    if plot is not None:
        if not isinstance(plot, pathlib.Path) and not isinstance(plot, str):
            raise TypeError("plot must be the path to the output file.")

        plot = pathlib.Path(plot)
        plot.parent.mkdir(exist_ok=True, parents=True)

        with plt.ioff():
            with PdfPages(str(plot)) as pdf:
                figure, ax = plt.subplots(figsize=(8.5, 8.5))
                ax.imshow(
                    sub,
                    origin="lower",
                    vmin=sub.mean() - sub.std(),
                    vmax=sub.mean() + sub.std(),
                    cmap="gray",
                )

                ax.scatter(
                    detections["x"].to_numpy(),
                    detections["y"].to_numpy(),
                    marker="x",
                    c="r",
                )

                regions = detections.with_row_index("region")
                for row in regions.iter_rows(named=True):
                    ax.annotate(
                        str(row["region"]),
                        (row["x"] + 15, row["y"] + 15),
                        fontsize=10,
                        color="k",
                    )

                ax.set_title(plot_title or "", fontsize=15, pad=20)

                pdf.savefig(figure)
                plt.close(figure)

                for sample in regions.iter_slices(n_rows_plot):
                    _plot_one_page(pdf, sub, sample, box_size, n_rows_plot)

            plt.close("all")

            plt.clf()
            plt.cla()

    return detections


def _plot_one_page(
    pdf: PdfPages,
    data: NDArray,
    df: polars.DataFrame,
    box_size: int,
    n_rows: int,
):
    """Plots one page of marginal distributions."""

    figure, ax = plt.subplots(n_rows, 2, figsize=(8.5, 11))

    for ii, row in enumerate(df.iter_rows(named=True)):
        for col_ax, axis in enumerate(["x", "y"]):
            marginal = get_marginal(
                data,
                row["x"],
                row["y"],
                box_size,
                axis=0 if axis == "x" else 1,
            )

            xx = numpy.arange(marginal.size) + int(row[axis]) - box_size // 2
            ax[ii][col_ax].plot(
                xx,
                marginal,
                color="k",
                ls="dotted",
            )

            mean = row[f"{axis}1"]
            rms = row[f"{axis}rms"]
            stddev = row[f"{axis}std"]

            model = Gaussian1D(1, mean, stddev)
            ax[ii][col_ax].plot(
                xx,
                model(xx),
                color="r",
                ls="solid",
            )

            title = ""
            if axis == "x":
                title += f"Region {row['region']}: "
            title += rf"$\overline{{{axis}}}={mean:.1f},\ $"
            title += rf"$\sigma_{axis}={stddev:.2f},\ $"
            title += f"RMS={rms:.3f}"

            ax[ii][col_ax].set_title(title, fontsize=10)
            ax[ii][col_ax].tick_params(labelsize=10)
            ax[ii][col_ax].tick_params(labelsize=10)

    for jj in range(len(df), n_rows):
        ax[jj][0].axis("off")
        ax[jj][1].axis("off")

    figure.subplots_adjust(hspace=0.6, top=0.97, bottom=0.03, left=0.05, right=0.95)

    pdf.savefig(figure)
    plt.close(figure)


def extract_sources(
    filename: str | pathlib.Path,
    dark_file: str | pathlib.Path | None = None,
):
    """High level function that performs dark subtraction and extraction.

    Parameters
    ----------
    filename
        The file from which to extract sources.
    dark_file
        The path to the dark frame to subtract before extracting the sources. If
        not provided, uses the ``DARKFILE`` in the ``PROC`` extension, if present.

    Returns
    -------
    sources
        A data frame with the extracted sources along with their full frame
        coordinates. Note that, as in ``sep``, all the pixel coordinates assume
        that the centre of the lower left pixel is ``(0, 0)``.

    """

    hdul = fits.open(filename)
    raw = get_raw_extension(hdul)
    data, _ = get_dark_subtracted_data(filename, hdul, dark_file=dark_file)

    sources = extract_marginal(
        data,
        box_size=31,
        threshold=3.0,
        max_detections=50,
        sextractor_quick_options={"minarea": 5},
    )

    camname = raw.header["CAMNAME"]
    telescope = raw.header["TELESCOP"]

    hdul.close()

    return add_camera_columns(sources, telescope, camname)


def add_camera_columns(sources: polars.DataFrame, telescope: str, camera: str):
    """Adds the telescope, the camera, and the full frame coordinates to the sources."""

    from lvmguider.transformations import ag_to_full_frame

    xy = sources.select("x", "y").to_numpy()
    ff_locs, _ = ag_to_full_frame(f"{telescope}-{camera[0]}", xy)

    return sources.with_columns(
        polars.lit(telescope).alias("telescope"),
        polars.lit(camera).alias("camera"),
        polars.Series("x_ff", ff_locs[:, 0], dtype=polars.Float32),
        polars.Series("z_ff", ff_locs[:, 1], dtype=polars.Float32),
    )
