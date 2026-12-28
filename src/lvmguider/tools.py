#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2023-03-13
# @Filename: tools.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import asyncio
import concurrent.futures
import os.path
import pathlib
import re
import warnings
from collections import defaultdict
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from functools import cache, partial
from time import time

from typing import TYPE_CHECKING, Any

import numpy
import numpy.typing as npt
import peewee
import pgpasslib
import polars
import polars.selectors as cs
import sep
from astropy.io import fits
from astropy.stats import sigma_clip
from astropy.table import Table
from astropy.time import Time, TimezoneInfo
from psycopg2 import OperationalError

from sdsstools import read_yaml_file
from sdsstools.time import get_sjd

from lvmguider import config, log
from lvmguider.types import ARRAY_1D_F32, ARRAY_2D_F32


if TYPE_CHECKING:
    from astropy.wcs import WCS

    from lvmguider.actor import GuiderCommand


_DATEOBS_CACHE: dict[str, Time | None] = {}


AnyPath = os.PathLike | str


#: Columns of the table of sources that are queried from the database.
GAIA_COLUMNS = [
    "source_id",
    "ra",
    "dec",
    "pmra",
    "pmdec",
    "phot_g_mean_mag",
    "lmag_ab",
    "lflux",
]


async def run_in_executor(fn, *args, catch_warnings=False, executor="thread", **kwargs):
    """Runs a function in an executor.

    In addition to streamlining the use of the executor, this function
    catches any warning issued during the execution and reissues them
    after the executor is done. This is important when using the
    actor log handler since inside the executor there is no loop that
    CLU can use to output the warnings.

    In general, note that the function must not try to do anything with
    the actor since they run on different loops.

    """

    fn = partial(fn, *args, **kwargs)

    if executor == "thread":
        executor = concurrent.futures.ThreadPoolExecutor
    elif executor == "process":
        executor = concurrent.futures.ProcessPoolExecutor
    else:
        raise ValueError("Invalid executor name.")

    if catch_warnings:
        with warnings.catch_warnings(record=True) as records:
            with executor() as pool:
                result = await asyncio.get_event_loop().run_in_executor(pool, fn)

        for ww in records:
            warnings.warn(ww.message, ww.category)

    else:
        with executor() as pool:
            result = await asyncio.get_running_loop().run_in_executor(pool, fn)

    return result


def create_summary_table(
    path: str | pathlib.Path = ".",
    pattern: str = "lvm.*.agcam*.fits*",
) -> Table:
    """Returns a table with a summary of agcam information for the files in a directory.

    Parameters
    ----------
    path
        The path in which to search for file.
    pattern
        A pattern to select files. Defaults to selecting all raw frames.

    Returns
    -------
    table
        A table of frame data.

    """

    path = pathlib.Path(path)
    files = path.glob(pattern)

    columns = [
        "frameno",
        "telescope",
        "camera",
        "filename",
        "date-obs",
        "exptime",
        "imagetype",
        "ra",
        "dec",
        "nsources",
    ]
    data = []
    for file_ in files:
        file_match = re.match(r"lvm\.([a-z]+)\..+?\_([0-9]+)\.fits", file_.name)

        telescope = file_match.group(1) if file_match else ""
        frameno = int(file_match.group(2)) if file_match else -1

        with fits.open(file_) as hdus:
            header = get_raw_extension(hdus).header.copy()

            sources_path = file_.with_suffix(".parquet")
            if "SOURCES" in hdus:
                nsources = len(hdus["SOURCES"].data)
            elif sources_path.exists():
                nsources = len(read_sources(sources_path))
            else:
                nsources = -1

        data.append(
            (
                frameno,
                telescope,
                header["CAMNAME"],
                file_.name,
                header["DATE-OBS"],
                header["EXPTIME"],
                header["IMAGETYP"],
                header["RA"],
                header["DEC"],
                nsources,
            )
        )

    tt = Table(rows=data, names=columns)
    tt.sort(["frameno", "telescope", "camera"])

    return tt


def get_proc_path(filename: str | pathlib.Path):
    """Returns the ``proc-`` path for a given file (DEPRECATED)."""

    path = pathlib.Path(filename).absolute()
    dirname = path.parent
    basename = path.name.replace(".east", "").replace(".west", "")
    proc_path = dirname / ("proc-" + basename)

    return proc_path


def get_guider_path(filename: str | pathlib.Path):
    """Returns the ``lvm.guider`` path for a given ``lvm.agcam`` file."""

    filename = pathlib.Path(filename).absolute()
    frameno = get_frameno(filename)

    match = re.search("(sci|spec|skye|skyw)", filename.name)
    if match is None:
        raise ValueError(f"Invalid file path {filename!s}")

    telescope = match.group()
    basename = f"lvm.{telescope}.guider_{frameno:08d}.fits"

    return filename.parent / basename


@contextmanager
def elapsed_time(command: GuiderCommand, task_name: str = "unnamed"):
    """Context manager to output the elapsed time for a task."""

    t0 = time()

    yield

    command.actor.log.debug(f"Elapsed time for task {task_name!r}: {time() - t0:.3f} s")


def get_frameno(file: os.PathLike | str) -> int:
    """Returns the frame number for a frame."""

    match = re.match(r"^.+?([0-9]+)\.fits$", str(file))

    if match is None:
        raise ValueError("Invalid file format. Cannot determine frame number.")

    return int(match.group(1))


def get_db_connection(
    profile: str = "default",
    dbname: str | None = None,
    host: str | None = None,
    port: int | None = None,
    user: str | None = None,
    password: str | None = None,
    pgpass_path: str | None = None,
):
    """Returns a connection to the LVM database.

    Any parameters not provided will default to the configuration values
    from the selected profile.

    Returns
    -------
    connection
        A ``peewee`` ``PostgresqlDatabase`` object. The connection is returned
        not connected and it's the user's responsibility to connect and check
        for errors.

    """

    PARAMS = ["host", "port", "user", "dbname", "password", "pgpass_path"]

    default_params = config.get("database", {}).get(profile, {}).copy()
    default_params = {kk: vv for kk, vv in default_params.items() if kk in PARAMS}

    call_params = {
        "dbname": dbname,
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "pgpass_path": pgpass_path,
    }
    call_params = {kk: vv for kk, vv in call_params.items() if vv is not None}

    db_params = default_params
    db_params.update(call_params)

    pgpass_path = db_params.pop("pgpass_path", None)
    password = db_params.pop("password", None)
    if password is None and pgpass_path is not None:
        password = pgpasslib.getpass(**db_params)

    log.debug(f"Connecting to database with params: {db_params!r}")

    dbname = db_params.pop("dbname")
    conn = peewee.PostgresqlDatabase(database=dbname, password=password, **db_params)

    return conn


@contextmanager
def database_connection(**connection_params) -> Generator[peewee.PostgresqlDatabase]:
    """Connects to the LVM database, and closes the connection when done.

    Parameters
    ----------
    connection_params
        Connection parameters to pass to `.get_db_connection`.

    Raises
    ------
    RuntimeError
        If it is not possible to connect to the database.

    """

    conn = get_db_connection(**connection_params)

    try:
        conn.connect()
    except (OperationalError, peewee.OperationalError) as err:
        raise RuntimeError(f"Cannot connect to database: {err}") from err

    try:
        yield conn
    finally:
        conn.close()


@cache
def read_datamodel() -> dict[str, dict[str, Any]]:
    """Reads the guider datamodel. The file is only read once."""

    return read_yaml_file(pathlib.Path(__file__).parent / "etc/datamodel.yml")


def get_model(key: str) -> dict[str, Any]:
    """Returns a key from the guider datamodel."""

    return read_datamodel()[key]


def nan_to_null(df: polars.DataFrame) -> polars.DataFrame:
    """Replaces ``NaN`` with null, which is how missing values are always stored."""

    return df.with_columns(cs.float().fill_nan(None))


def to_valid_array(column: polars.Series) -> npt.NDArray[numpy.float64]:
    """Returns the values of a column that are not null or ``NaN``.

    The array has double precision, so that it can be used to calculate statistics.

    """

    data = column.cast(polars.Float64).drop_nulls().drop_nans()

    return data.to_numpy()


def dataframe_from_model(
    model_name: str,
    data: polars.DataFrame | Sequence[Mapping[str, Any]] = (),
) -> polars.DataFrame:
    """Returns a data frame with the columns and types from a data model.

    Parameters
    ----------
    model_name
        The name of the model.
    data
        The data, as another data frame or a sequence with a dictionary for each
        row. The columns that are missing are filled with nulls, and those that are
        not in the model are ignored. By default returns an empty data frame.

    """

    schema = {
        name: getattr(polars, dtype) for name, dtype in get_model(model_name).items()
    }

    if isinstance(data, polars.DataFrame):
        df = data.select(
            polars.col(name).cast(dtype)
            if name in data.columns
            else polars.lit(None, dtype=dtype).alias(name)
            for name, dtype in schema.items()
        )
    else:
        columns = {name: [row.get(name) for row in data] for name in schema}
        df = polars.DataFrame(columns, schema=schema)

    return nan_to_null(df)


def read_sources(path: str | os.PathLike) -> polars.DataFrame:
    """Reads a table of sources."""

    return dataframe_from_model("SOURCES", polars.read_parquet(pathlib.Path(path)))


def header_from_model(model_name: str):
    """Reads a data model and returns a ``Header`` object."""

    model = get_model(model_name)
    return fits.Header([(k, *v) for k, v in model.items()])


def update_fits(
    file: str | pathlib.Path,
    ext: int | str,
    data: npt.ArrayLike | None = None,
    header: fits.Header | dict[str, Any | tuple[Any, str]] | None = None,
):
    """Updates or creates an image HDU in an existing FITS.

    Parameters
    ----------
    file
        The FITS file to update.
    ext
        The extension to update or create.
    data
        A Numpy array with new data. If defined and the extension does not
        exist, the new extension will be a compressed image HDU. If `None`, the
        current data of the extension does not change.
    header
        The header data to update the extension.

    """

    file = pathlib.Path(file)
    if not file.exists():
        raise FileNotFoundError(f"File {file!s} was not found.")

    with fits.open(str(file), mode="update") as hdul:
        name = ext if isinstance(ext, str) else None

        try:
            hdu = hdul[ext]
        except (IndexError, KeyError):
            if header is not None and not isinstance(header, fits.Header):
                cards = header
                header = fits.Header()
                for key, value in cards.items():
                    header[key] = value

            if data is not None:
                hdu = fits.CompImageHDU(data=data, header=header, name=name)
            else:
                hdu = fits.ImageHDU(data=data, header=header, name=name)

            hdul.append(hdu)
            hdul.close()
            return

        if data is not None:
            hdu.data = data

        if isinstance(header, fits.Header):
            hdu.header.update(header)
        elif header is not None:
            for key, value in header.items():
                hdu.header[key] = value


def get_gaia_sources(wcs: WCS, db_connection_params: dict[str, Any] | None = None):
    """Returns a data frame with Gaia source information from a WCS.

    Parameters
    ----------
    wcs
        A WCS associated with the image. Used to determine the centre of the
        image and perform a radial query in the database.
    db_connection_params
        A dictionary of DB connection parameters to pass to `.get_db_connection`.

    """

    if db_connection_params is None:
        db_connection_params = {}
    XZ_AG_FRAME = config["xz_ag_frame"]

    # A bit larger than reality to account for WCS imprecision.
    CAM_FOV = max(XZ_AG_FRAME) / 3600 * 1.2

    # Get RA/Dec of centre of frame.
    ra, dec = wcs.pixel_to_world_values(*XZ_AG_FRAME)

    # Query lvm_magnitude and gaia_dr3_source in a radial query around RA/Dec.
    gdr3_sch, gdr3_table = config["database"]["gaia_dr3_source_table"].split(".")
    lmag_sch, lmag_table = config["database"]["lvm_magnitude_table"].split(".")
    GDR3 = peewee.Table(gdr3_table, schema=gdr3_sch)
    LMAG = peewee.Table(lmag_table, schema=lmag_sch)

    query = (
        GDR3.select(
            GDR3.c.source_id,
            GDR3.c.ra,
            GDR3.c.dec,
            GDR3.c.pmra,
            GDR3.c.pmdec,
            GDR3.c.phot_g_mean_mag,
            LMAG.c.lmag_ab,
            LMAG.c.lflux,
        )
        .join(
            LMAG,
            on=(LMAG.c.source_id == GDR3.c.source_id),
            join_type=peewee.JOIN.LEFT_OUTER,
        )
        .where(
            peewee.fn.q3c_radial_query(
                GDR3.c.ra,
                GDR3.c.dec,
                float(ra),
                float(dec),
                CAM_FOV,
            )
        )
        .dicts()
    )

    with database_connection(**db_connection_params) as conn, conn.atomic():
        conn.execute_sql("SET LOCAL work_mem='2GB'")
        conn.execute_sql("SET LOCAL enable_seqscan=false")
        data = list(query.execute(conn))

    return dataframe_from_model("SOURCES", data).select(GAIA_COLUMNS)


def estimate_zeropoint(
    image: ARRAY_2D_F32,
    sources: polars.DataFrame,
    gain: float = 5,
    ap_radius: float = 6,
    ap_bkgann: tuple[float, float] = (6, 10),
):
    """Determines the ``lmag`` zeropoint for each source.

    Parameters
    ----------
    image
        The image on which to perform aperture photometry.
    sources
        A data frame with extracted sources. It must have been matched with
        Gaia and include an ``lmag_ab`` column with the AB magnitude of the
        sources in the LVM AG bandpass.
    gain
        The gain of the detector in e-/ADU.
    ap_radius
        The radius to use for aperture photometry, in pixels.
    ap_bkgann
        The inner and outer radii of the annulus used to determine the background
        around each source.

    Returns
    -------
    zp_data
        A data frame with the same length and order as the input ``sources`` with
        columns from the aperture photometry results and the LVM zero point.

    """

    # Do aperture photometry around the detections.
    flux_adu, fluxerr_adu, _ = sep.sum_circle(
        image,
        sources["x"].to_numpy(),
        sources["y"].to_numpy(),
        ap_radius,
        bkgann=ap_bkgann,
        gain=gain,
    )

    # Calculate zero point. By definition this is the magnitude
    # of an object that produces 1 count per second on the detector.
    # For an arbitrary object producing DT counts per second then
    # m = -2.5 x log10(DN) - ZP
    zp = numpy.full(len(sources), numpy.nan)
    valid = flux_adu > 0
    zp[valid] = -2.5 * numpy.log10(flux_adu[valid] * gain)
    zp -= sources["lmag_ab"].to_numpy()

    return nan_to_null(
        polars.DataFrame(
            {"ap_flux": flux_adu, "ap_fluxerr": fluxerr_adu, "zp": zp},
            schema_overrides=dict.fromkeys(
                ["ap_flux", "ap_fluxerr", "zp"], polars.Float32
            ),
        )
    )


def get_dark_subtracted_data(
    file: pathlib.Path | str,
    hdul: fits.HDUList | None = None,
    dark_file: pathlib.Path | str | None = None,
) -> tuple[ARRAY_2D_F32, bool]:
    """Returns a background or dark subtracted image.

    Parameters
    ----------
    file
        The path to the file with the image.
    hdul
        The open file. It will be closed.
    dark_file
        The path to the dark frame. If not provided, uses the ``DARKFILE`` in the
        ``PROC`` extension of the file.

    Returns
    -------
    data
        A tuple with the image, in counts per second, and whether the dark was
        subtracted. If there is no dark, a fit to the background is subtracted.

    """

    path = pathlib.Path(file)

    if hdul is None:
        hdul = fits.open(str(path))

    assert hdul is not None

    raw = get_raw_extension(hdul)
    exptime = raw.header["EXPTIME"]

    # Data in counts per second.
    data: ARRAY_2D_F32 = raw.data.copy().astype("f4") / exptime

    dark_path = pathlib.Path(dark_file) if dark_file else None

    if dark_path is None and "PROC" in hdul:
        dirname = hdul["PROC"].header.get("DIRNAME", path.parent)
        header_dark_file = hdul["PROC"].header.get("DARKFILE", "")

        if header_dark_file:
            dark_path = pathlib.Path(dirname) / header_dark_file

    # Subtract the dark or fit the background.
    if dark_path is not None and dark_path.exists():
        dark_raw = get_raw_extension(str(dark_path))

        dark: ARRAY_2D_F32 = dark_raw.data.astype("f4")
        dark_exptime: float = dark_raw.header["EXPTIME"]
        data = data - (dark / dark_exptime).astype("f4")

        dark_sub = True

    else:
        data = data - sep.Background(data).back()
        dark_sub = False

    hdul.close()

    return data, dark_sub


def get_files_in_time_range(
    path: pathlib.Path,
    time0: Time,
    time1: Time,
    pattern: str = "*",
):
    """Returns all files in a directory with modification time in the time range.

    Parameters
    ----------
    path
        The path on which to search for files.
    tile0,time1
        The range of times, as astropy ``Time`` objects.
    pattern
        A pattern to use to subset the files in the directory. Defaults to
        search all files.

    Returns
    -------
    files
        A list of paths to files in the directory that where last modified in the
        selected time range.

    """

    files = path.glob(pattern)

    tz = TimezoneInfo()
    dt0 = time0.to_datetime(tz).timestamp()
    dt1 = time1.to_datetime(tz).timestamp()

    return [
        file
        for file in files
        if os.path.getmtime(file) > dt0 and os.path.getmtime(file) < dt1
    ]


def get_agcam_in_time_range(
    path: pathlib.Path,
    time0: Time,
    time1: Time,
    pattern: str = "*.fits",
    use_cache: bool = True,
):
    """Similar to `.get_files_in_time_range` but uses the keyword ``DATE-OBS``."""

    files = path.glob(pattern)

    matched: list[pathlib.Path] = []
    for file in files:
        abs_path_str = str(file.absolute())

        if use_cache and abs_path_str in _DATEOBS_CACHE:
            time = _DATEOBS_CACHE[abs_path_str]
            if time is None:
                continue

        else:
            try:
                hdul = fits.open(file)
            except Exception:
                continue

            if "RAW" in hdul:
                header = hdul["RAW"].header
            else:
                header = hdul[0].header

            if "DATE-OBS" not in header:
                _DATEOBS_CACHE[abs_path_str] = None
                continue

            time = Time(header["DATE-OBS"], format="isot")
            _DATEOBS_CACHE[abs_path_str] = time

        if time > time0 and time < time1:
            matched.append(file)

    return matched


def get_guider_files_from_spec(
    spec_file: str | pathlib.Path,
    telescope: str | None = None,
    agcam_path: str | pathlib.Path = "/data/agcam",
    camera: str | None = None,
    use_time_range: bool | None = None,
    use_cache: bool = True,
):
    """Returns the AG files taken during a spectrograph exposure.

    A convenience function that reads the header of the spectrograph frame,
    extracts the guide frames range and returns a list of those frames
    filenames (missing frames are skipped).

    Parameters
    ----------
    spec_file
        The path to the spectrograph frame to use to determine the range.
    telescope
        The telescope for which to extract the range of guide/AG frames.
        Defaults to the value in the configuration file.
    agcam_path
        The ``agcam`` path where AG frames are ordered by SJD.
    camera
        The camera, east or west, for which to select frames. If not provided
        selects both cameras.
    use_time_range
        By default (``time_time_range=None``) the function will check the
        ``G{telescope}FR0`` and ``G{telescope}FRN`` keywords to determine the
        range of guider frames. If those keywords are not present, the AG
        files that were last modified in the range of the integration will
        be found. With `True`, the last modification range method will always
        be used.
    use_cache
        If it is necessary to use the file time range, whether it should
        cache the file ``DATE-OBS`` to prevent multiple access to the same
        file.

    Returns
    -------
    frames
        A list of AG file names that match the range of guide frames
        taken during the spectrograph exposure. Missing frames in the
        range are not included.

    """

    spec_file = pathlib.Path(spec_file)
    if not spec_file.exists():
        raise FileExistsError(f"Cannot find file {spec_file!s}")

    header = fits.getheader(str(spec_file))

    if telescope is None:
        telescope = config["telescope"]

    assert isinstance(telescope, str)

    sjd = get_sjd("LCO", date=Time(header["OBSTIME"], format="isot").to_datetime())

    agcam_path = pathlib.Path(agcam_path) / str(sjd)
    if not agcam_path.exists():
        raise FileExistsError(f"Cannot find agcam path {agcam_path!s}")

    frame0 = header.get(f"G{telescope.upper()}FR0", None)
    frame1 = header.get(f"G{telescope.upper()}FRN", None)

    if use_time_range is True or (frame0 is None or frame1 is None):
        log.warning(f"Matching guider frames by date for file {spec_file.name}")

        time0 = Time(header["INTSTART"])
        time1 = Time(header["INTEND"])
        files = get_agcam_in_time_range(
            agcam_path,
            time0,
            time1,
            pattern=f"lvm.{telescope}.agcam.{camera or ''}*.fits",
            use_cache=use_cache,
        )

        if len(files) == 0:
            raise ValueError(f"Cannot find guider frames for {spec_file!s}")

        return sorted(files)

    return get_frame_range(agcam_path, telescope, frame0, frame1, camera=camera)


def get_frame_range(
    path: str | pathlib.Path,
    telescope: str,
    frameno0: int,
    frameno1: int,
    camera: str | None = None,
) -> list[pathlib.Path]:
    """Returns a list of AG frames in a frame number range.

    Parameters
    ----------
    path
        The directory where the files are written to.
    telescope
        The telescope for which to select frames.
    frameno0
        The initial frame number.
    frameno1
        The final frame number.
    camera
        The camera, east or west, for which to select frames. If not provided
        selects all cameras.

    Returns
    -------
    frames
        A sorted list of frames in the desired range.

    """

    if camera is None:
        files = pathlib.Path(path).glob(f"lvm.{telescope}.agcam.*.fits")
    else:
        files = pathlib.Path(path).glob(f"lvm.{telescope}.agcam.{camera}_*.fits")

    selected: list[pathlib.Path] = []
    for file in files:
        frameno = get_frameno(file)
        if frameno >= frameno0 and frameno <= frameno1:
            selected.append(file)

    return sorted(selected)


def polyfit_with_sigclip(
    x: ARRAY_1D_F32,
    y: ARRAY_1D_F32,
    sigma: int = 3,
    deg: int = 1,
):
    """Fits a polynomial to data after sigma-clipping the dependent variable."""

    valid = ~sigma_clip(y, sigma=sigma, masked=True).mask

    return numpy.polyfit(x[valid], y[valid], deg)


def nan_or_none(value: float | None, precision: int | None = None):
    """Replaces ``NaN`` with `None`. If the value is not ``NaN``, rounds up."""

    if value is None or numpy.isnan(value):
        return None

    if precision is not None:
        return numpy.round(value, precision)

    return value


def sort_files_by_camera(files: Sequence[str | os.PathLike]):
    """Returns a dictionary of camera name to list of files."""

    camera_to_files: defaultdict[str, list[pathlib.Path]] = defaultdict(list)
    for file in files:
        for camera in ["east", "west"]:
            if camera in str(file):
                camera_to_files[camera].append(pathlib.Path(file))
                break

    return camera_to_files


def angle_difference(angle1: float, angle2: float):
    """Calculates the shorted difference between two angles."""

    diff = (angle2 - angle1 + 180) % 360 - 180
    return diff + 360 if diff < -180 else diff


def get_spec_frameno(file: AnyPath):
    """Returns the spectrograph sequence number for a spectrograph file."""

    file = pathlib.Path(file)

    return int(file.name.split("-")[-1].split(".")[0])


def get_raw_extension(file: AnyPath | fits.HDUList):
    """Returns the ``RAW`` extension from an ``agcam`` file."""

    if isinstance(file, fits.HDUList):
        hdul = file
    else:
        hdul = fits.open(str(file))

    if "RAW" in hdul:
        return hdul["RAW"]
    else:
        return hdul[0]


def get_stagger_delay(
    telescope: str,
    exposure_time: float,
    now: float | None = None,
) -> float:
    """Returns how long to wait before exposing to stagger the camera readouts.

    The AG cameras are more likely to drop off the network when several telescopes
    read out at the same time. To prevent that, each telescope is assigned a slot, an
    offset in a period that repeats continuously, and the start of the exposure is
    delayed so that it ends in that slot. Since the slots are defined with respect to
    the system time, the guiders do not need to communicate with each other, but
    their clocks must be synchronised.

    Parameters
    ----------
    telescope
        The telescope that is going to expose.
    exposure_time
        The exposure time, in seconds.
    now
        The current UNIX time. If not provided, uses the system time.

    Returns
    -------
    delay
        The time to wait, in seconds. Always smaller than the period. Zero if the
        stagger is disabled or the telescope does not have a slot.

    """

    stagger = config["exposure_stagger"]
    slot = stagger["slots"].get(telescope, None)

    if not stagger["enabled"] or slot is None:
        return 0.0

    now = time() if now is None else now

    return (slot - (now + exposure_time)) % stagger["period"]


async def wait_until_cameras_are_idle(
    command: GuiderCommand,
    timeout: float | None = 30.0,
    interval: float = 2.0,
    reconnect: bool = True,
):
    """Blocks until all the AG cameras for the telescope are idle."""

    agcam: str = f"lvm.{command.actor.telescope}.agcam"
    elapsed: float = 0.0

    while True:
        status_cmd = await command.send_command(agcam, "status", internal=True)
        if status_cmd.status.did_fail:
            raise ValueError(f"Command '{agcam} status' failed.")

        states: list[str] = []
        for reply in status_cmd.replies:
            if "status" in reply.message:
                states.append(reply.message["status"]["camera_state"])

        # If there are no replies the cameras are not connected.
        if len(states) > 0 and all(state == "idle" for state in states):
            # After the exposure is complete basecam sleeps for 0.5 seconds to
            # allow notification catchup and such. If a check happens during that
            # time the cameras would be idle but the command not done, so if we
            # try to issue an lvm.agcam expose command it will fail. So wait
            # for a bit longer.
            await asyncio.sleep(0.75)
            return True

        if elapsed == 0:
            command.warning("Waiting until cameras are idle.")
        elif timeout is not None and elapsed >= timeout:
            if not reconnect:
                raise TimeoutError("Timed out waiting for cameras to become idle.")
            else:
                command.warning(
                    "Timed out waiting for cameras to become idle. "
                    "Reconnecting cameras."
                )
                reconnect_cmd = await command.send_command(
                    agcam,
                    "reconnect",
                    internal=True,
                )
                if reconnect_cmd.status.did_fail:
                    raise ValueError(f"Command '{agcam} reconnect' failed.")
                return True

        await asyncio.sleep(interval)
        elapsed += interval


def isot_to_sjd(isot: str):
    """Converts ISOT format to SJD."""

    return get_sjd("LCO", Time(isot, format="isot").to_datetime())


def dataframe_to_database(
    df: polars.DataFrame,
    table_name: str,
    delete_columns: str | list[str] | None = None,
    raise_on_error: bool = True,
    **connection_params,
):
    """Loads a data frame to a database table.

    Parameters
    ----------
    df
        The data frame to load to the database. It is expected that all the columns
        in the data frame have matching columns in the database table and that the
        types are compatible.
    table_name
        The table in the database where to insert the data. Can be in the format
        ``schema.table_name``.
    delete_columns
        If set, a column or list of columns in the data frame for removing existing
        entries in the database table. For each unique value in the column, or unique
        combination of values if there are several columns, entries with those values
        on the database are removed before inserting. If the insertion fails, the
        existing entries are not removed.
    raise_on_error
        If `True`, raises an error if the connection to the database fails or the
        ingestion produces an error. If `False`, logs the error and returns.
    connection_params
        Connection parameters to pass to `.get_db_connection`.

    """

    schema, _, name = table_name.rpartition(".")
    table = peewee.Table(name, schema=schema or None, columns=df.columns)

    if isinstance(delete_columns, str):
        delete_columns = [delete_columns]

    try:
        # Use a transaction to keep the existing rows if the new ones are not inserted.
        with database_connection(**connection_params) as conn, conn.atomic():
            if delete_columns is not None:
                for row in df.select(delete_columns).unique().iter_rows(named=True):
                    query = table.delete()
                    for column, value in row.items():
                        query = query.where(getattr(table, column) == value)
                    query.execute(conn)

            table.insert(nan_to_null(df).to_dicts()).execute(conn)

    except Exception as err:
        if raise_on_error:
            raise

        log.error(f"Error inserting data into database: {err}")
