#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2023-06-18
# @Filename: transformations.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import datetime
import pathlib
from collections.abc import Sequence

from typing import Any

import numpy
import numpy.typing as npt
import polars
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils.iers import conf
from astropy.wcs import WCS
from astropy.wcs.utils import fit_wcs_from_points
from scipy.spatial import KDTree

from lvmguider import config
from lvmguider.astrometrynet import AstrometrySolution, astrometrynet_quick
from lvmguider.extraction import extract_sources
from lvmguider.tools import nan_to_null
from lvmguider.types import ARRAY_2D_F32


# Prevent astropy from downloading data.
conf.auto_max_age = None
conf.iers_degraded_accuracy = "ignore"


def ag_to_full_frame(
    camera: str,
    in_locs: numpy.ndarray,
    rot_shift: tuple | None = None,
    verbose=False,
):
    """Rotate and shift the star locations from an AG frame to the correct locations in
    the large "full frame" (master frame) corresponding to the full focal plane.

    Adapted from Tom Herbst's code.

    Parameters
    ----------
    camera:
        Which AG camera: ``skyw-e``, ``skyw-w``, ``sci-c``, ``sci-e``, ``sci-w``,
        ``skye-e``, ``skye-w``, or ``spec-e``.
    in_locs
        Numpy 2D array of (x, y) star locations.
    rot_shift
        List of input ``[theta_deg, Sx, Sz]` to use. If `None`, use best fit values

    Returns
    -------
    rs_loc
        Array of corresponding star locations in "full frame".

    """

    camera = camera.lower()

    # Get best-fit rotation and shift, based on NonLinLSQ_Fit.py
    if rot_shift is None:  # Use Best-Fit values from Suff_AGC.docx
        # Best-fit rotations and shifts
        # Last one is Sci on-axis for 21 Feb 23 - see Doc
        met_data = {
            "skyw-w": [-89.85, -76.53, 430.64],
            "skyw-e": [90.16, 3512.90, 433.74],
            "sci-w": [-89.84, -28.26, 415.33],
            "sci-e": [89.98, 3512.74, 447.25],
            "spec-e": [89.60, 3193.11, 504.26],
            "skye-w": [-90.69, -79.54, 436.38],
            "skye-e": [89.71, 3476.00, 457.13],
            "sci-c": [-89.995, 1707.4, 426.62],
        }

        # Pull out correct best-fit rotation and shift
        bF = met_data[camera]
        th, Sx, Sz = (numpy.radians(bF[0]), bF[1], bF[2])

    else:
        # Use supplied values
        th, Sx, Sz = (numpy.radians(rot_shift[0]), rot_shift[1], rot_shift[2])

    if verbose:
        print()
        print("ag_to_full_frame: rot_shift for ", camera, numpy.degrees(th), Sx, Sz)
        print()

    # Rotation matrix
    M = numpy.array(([numpy.cos(th), -numpy.sin(th)], [numpy.sin(th), numpy.cos(th)]))

    # 2xnPts rotation offset
    rOff = numpy.tile(numpy.array([[800.0, 550.0]]).transpose(), (1, in_locs.shape[0]))

    # Make 2xnPts Sx,Sz offset matrix
    off = numpy.tile(numpy.array([[Sx, Sz]]).transpose(), (1, in_locs.shape[0]))

    # Shift to center, Rotate, shift back, and offset
    rsLoc = numpy.dot(M, in_locs.T - rOff) + rOff + off

    # Return calculated positions (need to transpose for standard layout)
    return (rsLoc.T, (th, Sx, Sz))


def full_frame_to_ag(camera: str, locs: numpy.ndarray):
    """Transforms the star locations from the full frame
    to the internal pixel locations in the AG frame.

    Adapted from Tom Herbst.

    Parameters
    ----------
    camera:
        Which AG camera: ``skyw-e``, ``skyw-w``, ``sci-c``, ``sci-e``, ``sci-w``,
        ``skye-e``, ``skye-w``, or ``spec-e``.
    locs
        Numpy 2D array of (x, y) star locations.
    Returns
    -------
    ag_loc
        Array of corresponding star locations in the AG frame.

    """

    camera = camera.lower()

    met_data = {
        "skyw-w": [-89.85, -76.53, 430.64],
        "skyw-e": [90.16, 3512.90, 433.74],
        "sci-w": [-89.84, -28.26, 415.33],
        "sci-e": [89.98, 3512.74, 447.25],
        "spec-e": [89.60, 3193.11, 504.26],
        "skye-w": [-90.69, -79.54, 436.38],
        "skye-e": [89.71, 3476.00, 457.13],
        "sci-c": [-89.995, 1707.4, 426.62],
    }

    # Pull out correct best-fit rotation and shift
    bF = met_data[camera]
    th, Sx, Sz = (numpy.radians(bF[0]), bF[1], bF[2])

    # Rotation matrix. This is the inverse of the one in ag_to_full_frame.
    M = numpy.array(([numpy.cos(th), numpy.sin(th)], [-numpy.sin(th), numpy.cos(th)]))

    # 2xnPts rotation offset
    rOff = numpy.tile(numpy.array([[800.0, 550.0]]).transpose(), (1, locs.shape[0]))

    # Make 2xnPts Sx,Sz offset matrix
    off = numpy.tile(numpy.array([[Sx, Sz]]).transpose(), (1, locs.shape[0]))

    # Transform FF --> AG. See Single_Sensor_Solve doc
    rsLoc = numpy.dot(M, (locs.T - rOff - off)) + rOff

    # Return calculated positions (need to transpose for standard layout)
    return rsLoc.T


def solve_locs(
    locs: polars.DataFrame,
    ra: float,
    dec: float,
    full_frame=True,
    index_paths: dict[int, str] | None = None,
    scales: dict[int, list[int]] | None = None,
    output_root: str | None = None,
    verbose: bool = False,
    raise_on_unsolved: bool = True,
    **astrometrynet_kwargs,
):
    """Use astrometry.net to solve field, given a series of star locations.

    Adapted from Tom Herbst's code.

    Parameters
    ----------
    locs
        A data frame of ``x``, ``y``, and ``flux`` star locations.
    ra
        The estimated RA of the field.
    dec
        The estimated Dec of the field.
    full_frame
        Whether this is a full "full frame" field, requiring a different set of
        index files.
    index_paths
        The paths to the index files to use. A dictionary of series number
        to path on disk, e.g.,
        ``{5200: "/data/astrometrynet/5200", 4100: "/data/astrometrynet/5100"}``.
    scales
        Index scales to use. Otherwise uses all index files. The format
        is a dictionary of series number to a list of scales, e.g.,
        ``{5200: [4, 5], 4100: [10, 11]}``.
    output_root
        The path where to write the astrometry.net files. If `None`, uses temporary
        files.
    verbose
        Output additional information.
    raise_on_unsolved
        Whether to raise an error if the field was not solved.
    astrometrynet_kwargs
        Arguments to pass directly to `.astrometrynet_quick`.

    Returns
    -------
    myWCS
        A WCS entity (or `None` if it fails) with appropriate location information.
    solveInfo
        A list containing information about the solve:
        solveInfo[0] - [raSlv,deSlv]  RA,Dec of central pixel
                 [1] - angSlv         Rotation of field
                 [2] - pxScl          Arcsec / pixel of solve

    """

    astronet_config = config.get("astrometrynet", {})

    lower_bound = astronet_config.get("pixel_scale_lo", 0.9)  # Pixel scale (arcsec/pix)
    upper_bound = astronet_config.get("pixel_scale_hi", 1.1)
    radius = astronet_config.get("radius", 3)  # Search radius (degrees)

    if full_frame:
        midX, midZ = config["xz_full_frame"]  # Middle of full Frame
        index_paths_default = {
            5200: "/data/astrometrynet/5200",
            4100: "/data/astrometrynet/4100",
        }
    else:
        midX, midZ = config["xz_ag_frame"]  # Middle of AG camera Frame
        index_paths_default = {5200: "/data/astrometrynet/5200"}

    index_paths = index_paths or index_paths_default
    scales = scales or {5200: [4, 5, 6]}

    if full_frame:
        locs = locs.rename({"x_full": "x", "y_full": "y"}, strict=False)

    solution = astrometrynet_quick(
        index_paths,
        locs,
        ra=ra,
        dec=dec,
        radius=radius,
        pixel_scale=1.0,  # The factors are the limits, in arcsec per pixel.
        pixel_scale_factor_hi=upper_bound,
        pixel_scale_factor_lo=lower_bound,
        width=midX * 2,
        height=midZ * 2,
        scales=scales,
        raise_on_unsolved=raise_on_unsolved,
        output_root=output_root,
        **astrometrynet_kwargs,
    )

    if verbose:
        print()
        print("Solution has match ? ", solution.solved)

    return solution


def radec2azel(raD, decD, lstD, site: EarthLocation | None = None):
    """Returns the Azimuth and Elevation for the supplied RA, Dec, and sidereal time.

    From Tom Herbst and Florian Briegel.

    Parameters
    ----------
    ra,dec
        Right Ascension and Declination in decimal degrees.
    lst
        Local Sidereal Time in decimal degrees.

    Returns
    -------
    az,el
        Azimuth and Elevation (Altitude) in decimal degrees

    """

    if site is None:
        site = EarthLocation.from_geodetic(
            lon=-70.70166667,
            lat=-29.00333333,
            height=2282.0,
        )

    assert isinstance(site, EarthLocation)

    lat_r = numpy.radians(float(site.lat.deg))

    ra, dec, lst = (
        numpy.radians(raD),
        numpy.radians(decD),
        numpy.radians(lstD),
    )  # Convert to radians

    ha = lst - ra

    el = numpy.arcsin(
        numpy.sin(dec) * numpy.sin(lat_r)
        + numpy.cos(dec) * numpy.cos(lat_r) * numpy.cos(ha)
    )

    rat = (numpy.sin(dec) - numpy.sin(el) * numpy.sin(lat_r)) / (
        numpy.cos(el) * numpy.cos(lat_r)
    )  # Ratio - need to pin [-1,1]

    rat = max(rat, -1.0)

    rat = min(rat, 1.0)

    if numpy.sin(ha) < 0.0:
        az = numpy.arccos(rat)
    else:
        az = 2.0 * numpy.pi - numpy.arccos(rat)

    return numpy.degrees(az), numpy.degrees(el)


def azel2sazsel(azD, elD):
    """Returns the siderostat coordinates (saz, Sel) for the supplied Az-El.

    From Tom Herbst and Florian Briegel.

    Parameters
    ----------
    az,el
        Azimuth and Elevation (Altitude) in decimal degrees

    Returns
    -------
    sazD,selD
        Siderostat angles in degrees

    """

    r90 = numpy.radians(90.0)  # 90 deg in radians
    az, el = numpy.radians(azD), numpy.radians(elD)  # Convert to radians
    SEl = numpy.arccos(numpy.cos(el) * numpy.cos(az)) - r90  # SEl in radians
    rat = numpy.sin(el) / numpy.cos(SEl)  # Ratio
    if azD < 180.0:
        SAz = r90 - numpy.arcsin(rat)  # saz in radians
    else:
        SAz = numpy.arcsin(rat) - r90

    return numpy.degrees(SAz), numpy.degrees(SEl)  # Return values in degrees


def delta_radec2mot_axis(
    ra_ref,
    dec_ref,
    ra_new,
    dec_new,
    date: datetime.datetime | None = None,
    site: EarthLocation | None = None,
):
    """RA/Dec offset to motor axes.

    From Tom Herbst and Florian Briegel.

    """

    if site is None:
        site = EarthLocation.from_geodetic(
            lon=-70.70166667,
            lat=-29.00333333,
            height=2282.0,
        )

    assert isinstance(site, EarthLocation)

    date = date or datetime.datetime.now(tz=datetime.UTC)
    observing_time = Time(date, scale="utc", location=site)
    lst = observing_time.sidereal_time("mean")

    ref_az_d, ref_el_d = radec2azel(ra_ref, dec_ref, lst.deg, site=site)
    new_az_d, new_el_d = radec2azel(ra_new, dec_new, lst.deg, site=site)

    ref_saz_d, ref_sel_d = azel2sazsel(ref_az_d, ref_el_d)
    new_saz_d, new_sel_d = azel2sazsel(new_az_d, new_el_d)

    saz_diff_d = ref_saz_d - new_saz_d
    sel_diff_d = ref_sel_d - new_sel_d

    # To arcsec
    saz_diff_arcsec = saz_diff_d * -3600.0
    sel_diff_arcsec = sel_diff_d * -3600.0

    return saz_diff_arcsec, sel_diff_arcsec


def solve_camera_with_astrometrynet(
    input: polars.DataFrame | pathlib.Path | str,
    ra: float,
    dec: float,
    solve_locs_kwargs: dict | None = None,
) -> AstrometrySolution:
    """Astrometrically solves a single camera using ``astrometry.net``.

    Parameters
    ----------
    input
        The input data. This is normally a data frame, the result of
        running `.extract_sources` on an image. It can also be a path to
        a file, in which case sources will be extracted here.
    ra,dec
        An initial guess of the RA and Dec of the centre of the camera.
    solve_locs_kwargs
        A dictionary of kwargs to pass to `.solve_locs`.

    Returns
    -------
    solution
       An object containing the astrometric solution.

    """

    solve_locs_kwargs = solve_locs_kwargs if solve_locs_kwargs is not None else {}

    if isinstance(input, (str, pathlib.Path)):
        input = extract_sources(input)

    # For sep the centre of the first pixel is (0, 0), but for astrometry.net it is
    # (1, 1), as in the FITS standard. With this the WCS has the same convention as
    # those from wcs_from_gaia.
    locs_i = input.select(polars.col("x", "y") + 1, "flux")

    camera_solution = solve_locs(
        locs_i,
        ra,
        dec,
        full_frame=False,
        raise_on_unsolved=False,
        **solve_locs_kwargs.copy(),
    )

    return camera_solution


def get_crota2(wcs: WCS):
    """Determines the ``CROTA2`` angle from a CD matrix, in degrees, from 0 to 360."""

    cd: ARRAY_2D_F32

    if wcs.wcs.has_crota():
        return wcs.wcs.crota[1]
    elif wcs.wcs.has_cd():
        cd = wcs.wcs.cd
    elif wcs.wcs.has_pc():
        # Each row, not column, is multiplied by the CDELT of its axis.
        cd = wcs.wcs.pc * wcs.wcs.cdelt[:, None]
    else:
        raise ValueError("WCS does not have information to determine CROTA2.")

    crota2 = numpy.degrees(numpy.arctan2(-cd[0, 1], cd[1, 1]))

    # The second modulo is for tiny negative angles, for which the first returns 360.
    return float(crota2 % 360 % 360)


def get_pixel_pa(wcs: WCS, pixel: Sequence[float] | npt.NDArray) -> float:
    """Determines the rotation of a WCS at a pixel, in degrees, from 0 to 360.

    Follows the same convention as `.get_crota2`, which returns the rotation at the
    reference coordinates of the WCS (``CRVAL``). The direction of the north changes
    with the RA so, far from the equator, both can be significantly different if the
    pixel is not close to the reference.

    Parameters
    ----------
    wcs
        The WCS object.
    pixel
        The x and y coordinates of the pixel, with the centre of the first pixel
        being zero.

    """

    coord = wcs.pixel_to_world(pixel[0], pixel[1])
    coord_up = wcs.pixel_to_world(pixel[0], pixel[1] + 1)

    # The second modulo is for tiny negative angles, for which the first returns 360.
    return float(-coord.position_angle(coord_up).deg % 360 % 360)


def match_with_gaia(
    wcs: WCS,
    sources: polars.DataFrame,
    gaia_sources: polars.DataFrame | None = None,
    max_separation: float = 2,
    db_connection_params: dict[str, Any] | None = None,
) -> tuple[polars.DataFrame, int]:
    """Match detections to Gaia sources using nearest neighbours.

    Parameters
    ----------
    wcs
        The WCS associated with the detections. Used to determine pixels on the
        image frame. It must follow the FITS standard, in which the centre of the
        first pixel is ``(1, 1)``.
    sources
        A data frame with extracted sources.
    gaia_sources
        A data frame with Gaia sources to be matched. If `None`, Gaia sources
        will be queried from the database.
    max_separation
        Maximum separation between detections and matched Gaia sources, in arcsec.
    db_connection_params
        Database connection parameters to pass to `.get_gaia_sources` if
        ``gaia_sources`` are not passed.

    Returns
    -------
    matches
        A tuple with the number of matches and, before it, the input ``sources`` with
        the columns of the matched Gaia source, its coordinates in the current epoch,
        and the separation. They are null for the sources that are not matched.

    """

    from lvmguider.tools import get_gaia_sources

    if db_connection_params is None:
        db_connection_params = {}
    PIXSCALE = 1.009  # arcsec/pix

    # Epoch difference with Gaia DR3.
    GAIA_EPOCH = 2016.0
    epoch = Time.now().jyear
    epoch_diff = epoch - GAIA_EPOCH

    if gaia_sources is None:
        gaia_sources = get_gaia_sources(wcs, db_connection_params=db_connection_params)

    # Match detections with Gaia sources. Take into account proper motions. The
    # coordinates need double precision. With single precision the error is 0.1 arcsec.
    ra_gaia, dec_gaia, pmra, pmdec = (
        gaia_sources[column].cast(polars.Float64).to_numpy()
        for column in ["ra", "dec", "pmra", "pmdec"]
    )

    pmra_gaia = numpy.nan_to_num(pmra) / 1000 / 3600  # deg/yr
    pmdec_gaia = numpy.nan_to_num(pmdec) / 1000 / 3600

    ra_epoch = ra_gaia + pmra_gaia / numpy.cos(numpy.radians(dec_gaia)) * epoch_diff
    dec_epoch = dec_gaia + pmdec_gaia * epoch_diff

    # Calculate x/y pixels of the Gaia detections. We use origin 0 because for sep the
    # centre of the lower left pixel is (0, 0).
    gaia_pixels = numpy.column_stack(wcs.wcs_world2pix(ra_epoch, dec_epoch, 0))
    pixels = sources.select("x", "y").to_numpy()

    dd, ii = KDTree(gaia_pixels).query(pixels)
    valid = dd < max_separation
    ii = ii[valid]

    dx, dy = (gaia_pixels[ii] - pixels[valid]).astype(numpy.float32).T
    match_sep = numpy.hypot(dx, dy) * PIXSCALE

    # Get the Gaia rows for the valid matches, with the row of the matching source.
    matches = gaia_sources[ii].with_columns(
        polars.Series("ra_epoch", ra_epoch[ii], dtype=polars.Float64),
        polars.Series("dec_epoch", dec_epoch[ii], dtype=polars.Float64),
        polars.Series("match_sep", match_sep, dtype=polars.Float32),
        polars.Series("row", numpy.flatnonzero(valid), dtype=polars.UInt32),
    )

    # Replace the columns in sources, keeping the order.
    matched = (
        sources.drop(matches.columns, strict=False)
        .with_row_index("row")
        .join(matches, on="row", how="left", maintain_order="left")
        .drop("row")
    )
    columns = list(dict.fromkeys([*sources.columns, *matched.columns]))

    return matched.select(columns), len(ii)


def wcs_from_gaia(sources: polars.DataFrame, xy_cols: list[str] | None = None) -> WCS:
    """Creates a WCS from Gaia-matched sources."""

    # Get useful columns. Drop NaNs.
    if xy_cols is None:
        xy_cols = ["x", "y"]
    matched_sources = sources.select(
        "ra_epoch",
        "dec_epoch",
        polars.col(*xy_cols).cast(polars.Float64),
    )
    matched_sources = nan_to_null(matched_sources).drop_nulls()

    if len(matched_sources) < 5:
        raise RuntimeError("Insufficient number of Gaia matches.")

    skycoords = SkyCoord(
        ra=matched_sources["ra_epoch"].to_numpy(),
        dec=matched_sources["dec_epoch"].to_numpy(),
        unit="deg",
        frame="icrs",
    )

    return fit_wcs_from_points(
        tuple(matched_sources[column].to_numpy() for column in xy_cols),
        skycoords,
    )
