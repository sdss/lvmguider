#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-27
# @Filename: test_tools.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import pathlib
import warnings

from typing import TYPE_CHECKING, Any

import numpy
import peewee
import polars
import pytest
from astropy.io import fits
from astropy.time import Time

from lvmguider import tools
from lvmguider.extraction import extract_sources


if TYPE_CHECKING:
    from .simulation import SimulatedDatabase, SimulatedLVM, Sky


def write_fits(path: pathlib.Path, **header) -> pathlib.Path:
    """Writes a file with an empty primary HDU and a ``RAW`` extension."""

    raw = fits.ImageHDU(numpy.ones((10, 10), "f4"), fits.Header(header), name="RAW")
    fits.HDUList([fits.PrimaryHDU(), raw]).writeto(path)

    return path


def fail_to_connect(monkeypatch: pytest.MonkeyPatch):
    def connect(*args, **kwargs):
        raise peewee.OperationalError("connection refused")

    monkeypatch.setattr(peewee.SqliteDatabase, "connect", connect)


@pytest.mark.parametrize("executor", ["thread", "process"])
async def test_run_in_executor(executor: str):
    assert await tools.run_in_executor(divmod, 7, 2, executor=executor) == (3, 1)


async def test_run_in_executor_bad_name():
    with pytest.raises(ValueError):
        await tools.run_in_executor(divmod, 7, 2, executor="other")


async def test_run_in_executor_warnings():
    def warn():
        warnings.warn("careful", UserWarning)
        return 1

    with pytest.warns(UserWarning, match="careful"):
        assert await tools.run_in_executor(warn, catch_warnings=True) == 1


@pytest.mark.parametrize(
    "name,frameno",
    [
        ("lvm.sci.agcam.east_00000123.fits", 123),
        ("/data/agcam/61055/lvm.spec.guider_00000001.fits", 1),
    ],
)
def test_get_frameno(name: str, frameno: int):
    assert tools.get_frameno(name) == frameno
    assert tools.get_frameno(pathlib.Path(name)) == frameno


def test_get_frameno_fails():
    with pytest.raises(ValueError):
        tools.get_frameno("lvm.sci.agcam.east.fits")


@pytest.mark.parametrize("telescope", ["sci", "spec", "skye", "skyw"])
def test_get_guider_path(telescope: str, tmp_path: pathlib.Path):
    file = tmp_path / f"lvm.{telescope}.agcam.east_00000012.fits"

    name = tools.get_guider_path(file).name
    assert name == f"lvm.{telescope}.guider_00000012.fits"


def test_get_guider_path_fails():
    with pytest.raises(ValueError):
        tools.get_guider_path("/data/lvm.other.agcam.east_00000012.fits")


def test_get_guider_path_directory():
    path = tools.get_guider_path("/science/lvm.spec.agcam.east_00000012.fits")

    assert path.name == "lvm.spec.guider_00000012.fits"


def test_get_proc_path():
    path = tools.get_proc_path("/a/lvm.sci.agcam.east_00000012.fits")

    assert path == pathlib.Path("/a/proc-lvm.sci.agcam_00000012.fits")


def test_get_spec_frameno():
    assert tools.get_spec_frameno("/a-1/sdR-s-b1-00012345.fits.gz") == 12345


def test_models():
    frame = tools.dataframe_from_model("GUIDERDATA_FRAME")
    assert len(frame) == 0
    assert list(frame.columns) == list(tools.get_model("GUIDERDATA_FRAME"))

    header = tools.header_from_model("PROC")
    assert list(header) == list(tools.get_model("PROC"))
    assert all(header.comments[key] for key in ["DARKFILE", "WCSMODE"])


def test_update_fits(tmp_path: pathlib.Path):
    file = write_fits(tmp_path / "a.fits", CAMNAME="east")

    tools.update_fits(file, "PROC", header=fits.Header({"A": 1}))
    tools.update_fits(file, "PROC", header={"A": 3, "B": (2, "Comment")})
    tools.update_fits(file, "PROC", header=fits.Header({"C": 4}))

    header = fits.getheader(file, "PROC")
    assert (header["A"], header["B"], header["C"]) == (3, 2, 4)
    assert header.comments["B"] == "Comment"

    # Adds a compressed image.
    data = numpy.arange(100, dtype="f4").reshape(10, 10)
    tools.update_fits(file, "DATA", data=data)
    with fits.open(file) as hdul:
        assert [hdu.name for hdu in hdul] == ["PRIMARY", "RAW", "PROC", "DATA"]
        assert isinstance(hdul["DATA"], fits.CompImageHDU)

    tools.update_fits(file, "RAW", data=data)
    numpy.testing.assert_array_equal(fits.getdata(file, "RAW"), data)

    with pytest.raises(FileNotFoundError):
        tools.update_fits(tmp_path / "b.fits", "PROC")


def test_update_fits_new_extension_dictionary(tmp_path: pathlib.Path):
    file = write_fits(tmp_path / "a.fits")
    tools.update_fits(file, "PROC", header={"A": 1, "B": (2, "Comment")})

    header = fits.getheader(file, "PROC")
    assert (header["A"], header["B"], header.comments["B"]) == (1, 2, "Comment")


def test_update_fits_keeps_data(tmp_path: pathlib.Path):
    file = write_fits(tmp_path / "a.fits")
    data = fits.getdata(file, "RAW")
    tools.update_fits(file, "RAW", header={"A": 1})

    numpy.testing.assert_array_equal(fits.getdata(file, "RAW"), data)
    assert fits.getval(file, "A", "RAW") == 1


def test_create_summary_table(tmp_path: pathlib.Path):
    # Files in the original format, with the data in the primary HDU.
    keywords = {
        "DATE-OBS": "2026-01-15T03:00:00",
        "EXPTIME": 5.0,
        "IMAGETYP": "object",
        "RA": 85.0,
        "DEC": -50.0,
    }
    for frameno in [2, 1]:
        for camera in ["west", "east"]:
            header = fits.Header({"CAMNAME": camera, **keywords})
            name = f"lvm.sci.agcam.{camera}_{frameno:08d}.fits"
            fits.PrimaryHDU(header=header).writeto(tmp_path / name)

    table = tools.create_summary_table(tmp_path)
    assert list(table["frameno"]) == [1, 1, 2, 2]
    assert list(table["camera"]) == ["east", "west"] * 2
    assert set(table["nsources"]) == {-1}


def test_create_summary_table_raw(lvm: SimulatedLVM):
    lvm.write_frame("west", 1)
    file = lvm.write_frame("east", 1)
    sources = extract_sources(file)
    sources.write_parquet(file.with_suffix(".parquet"))

    table = tools.create_summary_table(lvm.path)
    assert list(table["camera"]) == ["east", "west"]
    assert list(table["nsources"]) == [len(sources), -1]


def test_get_db_connection(database: SimulatedDatabase):
    tools.get_db_connection()
    tools.get_db_connection(profile="utah", user="other", password="1234")

    assert database.connections == [
        {
            "database": "lvmdb",
            "password": None,
            "host": "lvm-webapp.lco.cl",
            "port": 5432,
            "user": "sdss",
        },
        {
            "database": "sdss5db",
            "password": "1234",
            "host": "operations.sdss.org",
            "port": 5432,
            "user": "other",
        },
    ]


def test_get_db_connection_pgpass(
    database: SimulatedDatabase, monkeypatch: pytest.MonkeyPatch
):
    def getpass(host, port, dbname, user):
        return f"{user}@{host}:{port}/{dbname}"

    monkeypatch.setattr("lvmguider.tools.pgpasslib.getpass", getpass)

    # With this pgpasslib, the path is only used to decide whether to read it.
    tools.get_db_connection(pgpass_path="~/.pgpass")

    password = database.connections[0]["password"]
    assert password == "sdss@lvm-webapp.lco.cl:5432/lvmdb"


def test_get_gaia_sources(database: SimulatedDatabase, sky: Sky):
    sources = tools.get_gaia_sources(sky.camera_wcs("east"))

    expected = set(sky.stars["source_id"][:20])
    assert expected <= set(sources["source_id"])
    assert {"ra", "dec", "pmra", "pmdec", "lmag_ab", "lflux"} <= set(sources.columns)


def test_get_gaia_sources_closes_connection(database: SimulatedDatabase, sky: Sky):
    tools.get_gaia_sources(sky.camera_wcs("east"))

    assert all(connection.is_closed() for connection in database.databases)


def test_get_gaia_sources_empty(database: SimulatedDatabase, sky: Sky):
    sky.field = (180, 0, 0)

    assert len(tools.get_gaia_sources(sky.camera_wcs("east"))) == 0


def test_get_gaia_sources_no_connection(database, sky: Sky, monkeypatch):
    fail_to_connect(monkeypatch)

    with pytest.raises(RuntimeError, match="Cannot connect to database"):
        tools.get_gaia_sources(sky.camera_wcs("east"))


FRAMES = polars.DataFrame({"frameno": [1, 2], "telescope": ["sci", "sci"]})
TABLE = "lvmopsdb.agcam_frame"


def test_dataframe_to_database(database: SimulatedDatabase):
    tools.dataframe_to_database(FRAMES, TABLE)
    assert len(database.table(TABLE)) == 2

    # Without a column to delete, it adds the rows.
    tools.dataframe_to_database(FRAMES, TABLE)
    assert len(database.table(TABLE)) == 4

    tools.dataframe_to_database(FRAMES, TABLE, delete_columns="frameno")
    assert list(database.table(TABLE)["frameno"]) == [1, 2]
    assert all(connection.is_closed() for connection in database.databases)


def test_dataframe_to_database_several_columns(database: SimulatedDatabase):
    for _ in range(2):
        tools.dataframe_to_database(
            FRAMES, TABLE, delete_columns=["frameno", "telescope"]
        )

    assert len(database.table(TABLE)) == 2


def test_dataframe_to_database_only_combinations(database: SimulatedDatabase):
    """Only the combinations in the data are deleted, not all the possible ones."""

    data = polars.DataFrame({"frameno": [1, 1, 2, 2], "telescope": ["sci", "spec"] * 2})
    tools.dataframe_to_database(data, TABLE)

    # Replace (1, sci) and (2, spec). The types are those of the real tables.
    new = data[[0, 3]].with_columns(polars.col("frameno").cast(polars.Int16))
    new = new.with_columns(camera=polars.lit("new"))
    tools.dataframe_to_database(new, TABLE, delete_columns=["frameno", "telescope"])

    table = database.table(TABLE).sort("frameno", "telescope")
    assert table["camera"].to_list() == ["new", None, None, "new"]


def test_dataframe_to_database_bad_column(database: SimulatedDatabase, logs: list[str]):
    data = polars.DataFrame({"bad": [1]})

    with pytest.raises(peewee.OperationalError):
        tools.dataframe_to_database(data, TABLE)

    tools.dataframe_to_database(data, TABLE, raise_on_error=False)
    assert "Error inserting data into database" in logs[-1]


def test_dataframe_to_database_atomic(database: SimulatedDatabase):
    tools.dataframe_to_database(FRAMES, TABLE)
    tools.dataframe_to_database(
        FRAMES.with_columns(bad=1),
        TABLE,
        delete_columns="frameno",
        raise_on_error=False,
    )

    assert len(database.table(TABLE)) == 2


def test_dataframe_to_database_closes_connection(database: SimulatedDatabase):
    data = polars.DataFrame({"bad": [1]})
    tools.dataframe_to_database(data, TABLE, raise_on_error=False)

    assert all(connection.is_closed() for connection in database.databases)


def test_dataframe_to_database_no_connection(database, monkeypatch, logs: list[str]):
    fail_to_connect(monkeypatch)
    tools.dataframe_to_database(FRAMES, TABLE, raise_on_error=False)

    assert "Cannot connect to database" in logs[-1]


def test_estimate_zeropoint():
    """The flux of a Gaussian star is recovered with aperture photometry."""

    yy, xx = numpy.mgrid[:200, :200]
    image = numpy.zeros((200, 200), "f4")
    for x, y, flux in [(50.0, 60.0, 1000.0), (120.3, 90.7, 5000.0)]:
        r2 = (xx - x) ** 2 + (yy - y) ** 2
        image += (
            flux * numpy.exp(-0.5 * r2 / 1.5**2) / (2 * numpy.pi * 1.5**2)
        ).astype("f4")

    # The last two do not have flux and magnitude, respectively.
    sources = polars.DataFrame(
        {
            "x": [50.0, 120.3, 180.0, 50.0],
            "y": [60.0, 90.7, 20.0, 60.0],
            "lmag_ab": [15.0, 13.0, 14.0, None],
        }
    )
    result = tools.estimate_zeropoint(image, sources, gain=5)

    assert set(result.dtypes) == {polars.Float32}
    assert result["ap_flux"].to_list() == pytest.approx([1000, 5000, 0, 1000], rel=2e-3)

    zp = [-2.5 * numpy.log10(1000 * 5) - 15, -2.5 * numpy.log10(5000 * 5) - 13]
    assert result["zp"][:2].to_list() == pytest.approx(zp, abs=3e-3)
    assert result["zp"][2:].to_list() == [None, None]

    # It also works for a single source.
    single = tools.estimate_zeropoint(image, sources.head(1), gain=5)
    assert single["zp"].to_list() == pytest.approx(zp[:1], abs=3e-3)


def test_background_subtracted_data(lvm: SimulatedLVM):
    data, dark_subtracted = tools.get_dark_subtracted_data(lvm.write_frame("east", 1))

    assert not dark_subtracted
    assert numpy.median(data) == pytest.approx(0, abs=0.1)


@pytest.fixture()
def spec_file(lvm: SimulatedLVM, sky: Sky, clock) -> pathlib.Path:
    """Three frames, the last two during an exposure of the spectrograph."""

    sky.cloudy = True
    for seqno in [1, 2, 3]:
        clock.START = clock.START.replace(minute=seqno)
        for camera in ["east", "west"]:
            lvm.write_frame(camera, seqno)

    header = fits.Header(
        {
            "OBSTIME": "2026-01-15T03:01:30",
            "INTSTART": "2026-01-15T03:01:30",
            "INTEND": "2026-01-15T03:03:30",
            "GSCIFR0": 1,
            "GSCIFRN": 2,
        }
    )
    file = lvm.path / "sdR-s-b1-00000010.fits.gz"
    fits.PrimaryHDU(header=header).writeto(file)

    return file


def frame_numbers(files: Any) -> list[int]:
    return [tools.get_frameno(file) for file in files]


def test_guider_files_from_spec(spec_file: pathlib.Path, lvm: SimulatedLVM):
    kwargs: dict[str, Any] = {"agcam_path": lvm.path.parent}

    files = tools.get_guider_files_from_spec(spec_file, **kwargs)
    assert frame_numbers(files) == [1, 2, 1, 2]

    files = tools.get_guider_files_from_spec(spec_file, camera="west", **kwargs)
    assert frame_numbers(files) == [1, 2]
    assert all("west" in file.name for file in files)

    # The second time uses the cache.
    for _ in range(2):
        files = tools.get_guider_files_from_spec(
            spec_file, use_time_range=True, **kwargs
        )
        assert frame_numbers(files) == [2, 3, 2, 3]

    # The keywords for this telescope are not in the header.
    with pytest.raises(ValueError, match="Cannot find guider frames"):
        tools.get_guider_files_from_spec(spec_file, telescope="skye", **kwargs)


def test_guider_files_from_spec_camera_time(spec_file: pathlib.Path, lvm: SimulatedLVM):
    files = tools.get_guider_files_from_spec(
        spec_file, camera="west", use_time_range=True, agcam_path=lvm.path.parent
    )

    assert len(files) > 0
    assert all("west" in file.name for file in files)


def test_guider_files_from_spec_missing(spec_file: pathlib.Path, tmp_path):
    with pytest.raises(FileExistsError, match="Cannot find file"):
        tools.get_guider_files_from_spec(tmp_path / "other.fits")

    with pytest.raises(FileExistsError, match="Cannot find agcam path"):
        tools.get_guider_files_from_spec(spec_file, agcam_path=tmp_path)


def test_files_in_time_range(tmp_path: pathlib.Path):
    import os

    for name, time in [("a.fits", 1000), ("b.fits", 2000), ("c.txt", 2000)]:
        (tmp_path / name).touch()
        os.utime(tmp_path / name, (time, time))

    time0, time1 = Time(1500, format="unix"), Time(2500, format="unix")
    files = tools.get_files_in_time_range(tmp_path, time0, time1, pattern="*.fits")

    assert [file.name for file in files] == ["b.fits"]


def test_agcam_in_time_range_bad_files(tmp_path: pathlib.Path):
    (tmp_path / "bad.fits").write_text("Not a FITS file")
    write_fits(tmp_path / "nodate.fits")

    time0, time1 = Time(0, format="unix"), Time.now()
    for _ in range(2):
        assert tools.get_agcam_in_time_range(tmp_path, time0, time1) == []


def test_polyfit_with_sigclip():
    x = numpy.arange(50, dtype="f4")
    y = numpy.random.default_rng(1).normal(3, 0.01, 50).astype("f4")
    y[10] = 1000

    slope, intercept = tools.polyfit_with_sigclip(x, y)

    assert slope == pytest.approx(0, abs=1e-3)
    assert intercept == pytest.approx(3, abs=0.02)


@pytest.mark.parametrize(
    "value,precision,expected",
    [(None, 1, None), (numpy.nan, 1, None), (1.234, 1, 1.2), (1.234, None, 1.234)],
)
def test_nan_or_none(value, precision, expected):
    assert tools.nan_or_none(value, precision) == expected


def test_sort_files_by_camera():
    files = ["lvm.sci.agcam.east_1.fits", "lvm.sci.agcam.west_1.fits", "other"]

    assert tools.sort_files_by_camera(files) == {
        "east": [pathlib.Path(files[0])],
        "west": [pathlib.Path(files[1])],
    }


@pytest.mark.parametrize(
    "angle1,angle2,expected",
    [(10, 20, 10), (20, 10, -10), (359, 1, 2), (1, 359, -2), (0, 180, -180)],
)
def test_angle_difference(angle1: float, angle2: float, expected: float):
    assert tools.angle_difference(angle1, angle2) == expected


def test_isot_to_sjd():
    # At LCO, the SJD changes at 14:24 UTC.
    assert tools.isot_to_sjd("2026-01-15T03:00:00") == 61055
    assert tools.isot_to_sjd("2026-01-15T14:00:00") == 61055
    assert tools.isot_to_sjd("2026-01-15T15:00:00") == 61056
