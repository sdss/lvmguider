#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-27
# @Filename: test_coadd.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests of the co-adds, their plots, and the process that creates them."""

from __future__ import annotations

import pathlib
from multiprocessing.pool import ThreadPool
from types import SimpleNamespace

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy
import polars
import pytest
from astropy.io import fits
from watchdog.events import FileCreatedEvent, FileModifiedEvent, FileMovedEvent

from lvmguider import coadd, plotting
from lvmguider.dataclasses import CoAdd_CameraSolution, GlobalSolution
from lvmguider.tools import get_dark_subtracted_data

from .simulation import SJD, Sky


if TYPE_CHECKING:
    from .simulation import SimulatedDatabase, SolveField


# The data for these tests takes time to create. Use the same worker for all of them.
pytestmark = pytest.mark.xdist_group("coadd")

COADD = "lvm.sci.coadd_s00012345"
KWARGS: dict[str, Any] = {"telescopes": ["spec"], "multiprocess_mode": None}


@pytest.fixture()
def agcam(exposure: pathlib.Path, data_path: pathlib.Path) -> pathlib.Path:
    """The directory with a copy of the AG frames."""

    return data_path / "agcam" / str(SJD)


@pytest.fixture()
def camera(agcam: pathlib.Path, exposure_database) -> CoAdd_CameraSolution:
    """The co-add of a camera, not written to disk."""

    return coadd.coadd_camera(sorted(agcam.glob("lvm.sci.agcam.east_*.fits")), None)


def header(coadded: tuple[pathlib.Path, Any], name: str, ext: str) -> fits.Header:
    return fits.getheader(coadded[0] / f"{name}.fits", ext)


def test_files(coadded):
    names = {file.name for file in coadded[0].iterdir()}

    for telescope in ["sci", "spec"]:
        name = f"lvm.{telescope}.coadd_s00012345"
        assert {
            f"{name}.fits",
            f"{name}_frames.parquet",
            f"{name}_guiderdata.parquet",
            f"{name}_sources.parquet",
        } <= names

    with fits.open(coadded[0] / f"{COADD}.fits") as hdul:
        extensions = [hdu.name for hdu in hdul]
    assert extensions == ["PRIMARY", "GLOBAL", "COADD_EAST", "COADD_WEST"]


def test_global_header(coadded):
    head = header(coadded, COADD, "GLOBAL")

    assert head["TELESCOP"] == "sci"
    assert head["MJD"] == SJD
    assert (head["FRAME0"], head["FRAMEN"], head["NFRAMES"]) == (1, 6, 6)
    assert head["OBSTIME0"] < head["OBSTIMEN"]
    assert head["AIRMASS"] == pytest.approx(1.07)
    assert head["SOLVED"] is True
    assert head["NCAMSOL"] == 2
    assert (head["XFFPIX"], head["ZFFPIX"]) == (2500, 1000)
    assert (head["RAFIELD"], head["DECFIELD"], head["PAFIELD"]) == (85, -50, 0)

    # The telescope converged to the centre of the field.
    assert head["RAMEAS"] == pytest.approx(85, abs=1e-4)
    assert head["DECMEAS"] == pytest.approx(-50, abs=1e-4)
    assert head["PAMEAS"] == pytest.approx(180, abs=0.012)
    assert head["PADRIFT"] < 0.005
    assert head["ZEROPT"] == pytest.approx(-23, abs=0.01)
    assert head["FWHMMED"] == pytest.approx(3.5, abs=0.2)
    assert (head["BENTEMPI"], head["BENTEMPO"]) == (10, 8)

    warnings = [head[f"WARN{name}"] for name in ["PADR", "TRAN", "MATC", "FWHM"]]
    assert warnings == [False] * 4


def test_global_header_pa_warning(coadded):
    assert header(coadded, COADD, "GLOBAL")["WARNPA"] is False


def test_camera_header(coadded):
    for camera in ["east", "west"]:
        head = header(coadded, COADD, f"COADD_{camera.upper()}")

        assert (head["TELESCOP"], head["CAMNAME"]) == ("sci", camera)
        assert (head["FRAME0"], head["FRAMEN"], head["NFRAMES"]) == (1, 6, 6)

        # Only the frames taken while guiding are combined.
        assert (head["STACK0"], head["STACKN"], head["NSTACKED"]) == (3, 6, 4)
        assert head["COESTIM"] == "median"
        assert head["SIGCLIP"] is False
        assert head["COFWHM"] == pytest.approx(3.5, abs=0.2)
        assert head["ZEROPT"] == pytest.approx(-23, abs=0.02)
        assert head["SOLVED"] is True


def test_image(coadded):
    path = coadded[0].parent
    frames = [
        get_dark_subtracted_data(path / f"lvm.sci.agcam.east_{frameno:08d}.fits")[0]
        for frameno in [3, 4, 5, 6]
    ]

    image = fits.getdata(coadded[0] / f"{COADD}.fits", "COADD_EAST")
    assert image is not None

    # The image is compressed, with losses that are smaller than the noise.
    difference = image - numpy.median(frames, axis=0)
    assert numpy.abs(difference).max() < 0.5 * image.std()
    assert difference.mean() == pytest.approx(0, abs=1e-3)


def test_spec_header(coadded):
    head = header(coadded, "lvm.spec.coadd_s00012345", "GLOBAL")

    # The field and the full frame are not defined for spec.
    assert head["TELESCOP"] == "spec"
    assert head["SOLVED"] is False
    assert head["NCAMSOL"] == 1
    assert head["RAFIELD"] is None or not isinstance(head["RAFIELD"], float)
    assert not any(value for key, value in head.items() if key.startswith("WARN"))


def test_tables(coadded):
    frames = polars.read_parquet(coadded[0] / f"{COADD}_frames.parquet")
    assert frames["frameno"].to_list() == numpy.repeat(range(1, 7), 2).tolist()
    assert frames["camera"].to_list() == ["east", "west"] * 6
    assert frames["stacked"].to_list() == [False] * 4 + [True] * 8

    guider = polars.read_parquet(coadded[0] / f"{COADD}_guiderdata.parquet")
    assert guider["frameno"].to_list() == [1, 2, 3, 4, 5, 6]
    assert guider["solved"].all() and guider["applied"].all()
    assert guider["ra_off"][0] == pytest.approx(-10, abs=0.05)
    assert guider["dec_off"][0] == pytest.approx(-5, abs=0.05)

    sources = polars.read_parquet(coadded[0] / f"{COADD}_sources.parquet")
    assert set(sources["camera"]) == {"east", "west"}
    assert sources["source_id"].count() / len(sources) > 0.9


def test_database(coadded):
    _, database = coadded

    coadds = database.table("lvmopsdb.guider_coadd")
    assert coadds["telescope"].to_list() == ["sci", "spec"]
    assert set(coadds["exposure_no"]) == {12345}
    assert coadds["framen"].to_list() == [6, 6]

    frames = database.table("lvmopsdb.guider_frame")
    assert frames["telescope"].to_list() == ["sci"] * 6 + ["spec"] * 6
    assert set(frames["exposure_no"]) == {12345}
    assert frames["solve_time"].null_count() == 0


def test_plots(coadded):
    names = {
        str(file.relative_to(coadded[0] / "qa"))
        for file in (coadded[0] / "qa").rglob(f"{COADD}*")
    }

    for name in ["pa", "zp", "fwhm", "guide_offsets"]:
        assert f"{COADD}_{name}.pdf" in names
        assert f"subplots/{COADD}_{name}.png" in names
    for name in ["pa", "zp", "fwhm"]:
        assert f"subplots/{COADD}_{name}_east.png" in names
        assert f"subplots/{COADD}_{name}_west.png" in names


def test_coadd_camera_sigmaclip(agcam: pathlib.Path, exposure_database):
    files = sorted(agcam.glob("lvm.sci.agcam.east_*.fits"))
    solution = coadd.coadd_camera(files, use_sigmaclip=True)

    path = agcam / "coadds/lvm.sci.coadd.east_00000001_00000006.fits"
    assert solution.path == path

    head = fits.getheader(path, "COADD")
    assert (head["SIGCLIP"], head["SIGMA"]) == (True, 3)
    assert path.with_name(f"{path.stem}_sources.parquet").exists()
    assert len(polars.read_parquet(path.with_name(f"{path.stem}_frames.parquet"))) == 6


def test_number_of_stacked_frames(agcam: pathlib.Path, exposure_database):
    # A frame that could not be solved in the middle of the sequence.
    file = agcam / "lvm.sci.agcam.east_00000004.fits"
    fits.setval(file, "WCSMODE", value="none", extname="PROC")

    solution = coadd.coadd_camera(sorted(agcam.glob("lvm.sci.agcam.east_*.fits")), None)
    assert coadd.create_coadd_header(solution)["NSTACKED"] == 3


def test_pa_drift(camera: CoAdd_CameraSolution, monkeypatch: pytest.MonkeyPatch):
    frames = camera.frame_data()
    frames = frames.with_columns(pa=90 + 0.01 * polars.col("frameno"))
    monkeypatch.setattr(camera, "frame_data", lambda: frames)

    head = coadd.create_coadd_header(camera)

    assert head["PACOEFFA"] == pytest.approx(0.01, abs=1e-4)
    assert (head["PAMIN"], head["PAMAX"]) == pytest.approx((90.03, 90.06), abs=1e-3)
    assert head["PADRIFT"] == pytest.approx(0.03, abs=1e-3)
    assert head["WARNPADR"]


def test_pa_drift_wrap(camera: CoAdd_CameraSolution, monkeypatch: pytest.MonkeyPatch):
    frames = camera.frame_data()
    frames = frames.with_columns(pa=(359.96 + 0.01 * polars.col("frameno")) % 360)
    monkeypatch.setattr(camera, "frame_data", lambda: frames)

    head = coadd.create_coadd_header(camera)
    assert head["PADRIFT"] == pytest.approx(0.03, abs=1e-3)


def test_bad_temperature(camera: CoAdd_CameraSolution, monkeypatch):
    frames = camera.frame_data()
    frames = frames.with_columns(bentempo=-999.0, bentempi=-999.0)
    monkeypatch.setattr(camera, "frame_data", lambda: frames)

    head = coadd.create_coadd_header(camera)
    assert head["BENTEMPO"] is None and head["BENTEMPI"] is None


def unstack(agcam: pathlib.Path, pattern: str):
    for file in agcam.glob(pattern):
        fits.setval(file, "WCSMODE", value="none", extname="PROC")


def test_nothing_to_stack(
    exposure: pathlib.Path, agcam: pathlib.Path, exposure_database, logs: list[str]
):
    unstack(agcam, "lvm.spec.agcam.*.fits")

    assert coadd.coadd_from_spec_frame(exposure, **KWARGS) == []
    assert any("No data to stack for 'spec'" in message for message in logs)
    assert any(message.startswith("critical: Failed generating") for message in logs)


def test_one_camera_not_stacked(
    exposure: pathlib.Path, agcam: pathlib.Path, exposure_database
):
    unstack(agcam, "lvm.sci.agcam.west_*.fits")

    paths = coadd.coadd_from_spec_frame(
        exposure, telescopes=["sci"], multiprocess_mode=None
    )
    assert len(paths) == 1

    with fits.open(paths[0]) as hdul:
        assert [hdu.name for hdu in hdul] == ["PRIMARY", "GLOBAL", "COADD_EAST"]
        assert hdul["GLOBAL"].header["NCAMSOL"] == 1

    # The frames of the other camera are in the table, but were not stacked.
    frames = polars.read_parquet(paths[0].with_name(paths[0].stem + "_frames.parquet"))
    stacked = frames.group_by("camera").agg(polars.col("stacked").any())
    assert dict(stacked.iter_rows()) == {"east": True, "west": False}


def test_few_frames(exposure: pathlib.Path, agcam: pathlib.Path, logs: list[str]):
    for frameno in [4, 5, 6]:
        (agcam / f"lvm.spec.agcam.east_{frameno:08d}.fits").unlink()

    # There is no data for skye.
    paths = coadd.coadd_from_spec_frame(
        exposure, telescopes=["spec", "skye"], multiprocess_mode=None
    )
    assert paths == []
    assert any("No guider frames found for 'spec'" in message for message in logs)
    assert any("Cannot process 'skye'" in message for message in logs)


def test_missing_file(tmp_path: pathlib.Path):
    with pytest.raises(FileExistsError):
        coadd.coadd_from_spec_frame(tmp_path / "sdR-s-b1-00000001.fits.gz")


def test_missing_frames(agcam: pathlib.Path, logs: list[str]):
    assert coadd.create_framedata(agcam / "lvm.sci.agcam.east_00000099.fits") is None
    assert coadd.get_guider_solutions(agcam, "sci", 99) is None
    assert "failed retrieving guider solution" in logs[-1]


@pytest.mark.parametrize("mode", ["telescopes", "cameras", "frames"])
def test_multiprocess(
    exposure: pathlib.Path, exposure_database, monkeypatch, mode: Any
):
    # Use threads. The simulation is not available in other processes.
    monkeypatch.setattr(coadd, "create_pool", ThreadPool)

    paths = coadd.coadd_from_spec_frame(
        exposure, telescopes=["spec"], multiprocess_mode=mode, generate_qa=False
    )

    assert [path.name for path in paths] == ["lvm.spec.coadd_s00012345.fits"]


def _use_pool(value: int) -> int:
    """Uses a data frame and the log in a different process."""

    data = polars.DataFrame({"key": [0, 1] * 1000, "value": value})
    coadd.log.info(f"Value {value}")

    return data.group_by("key").agg(polars.sum("value"))["value"][0]


def test_create_pool(tmp_path: pathlib.Path):
    """Data frames can be used in the processes, which log to the same file."""

    _use_pool(0)  # Starts the polars threads, which do not exist after a fork.

    log_file = tmp_path / "coadds.log"
    coadd.log.start_file_logger(str(log_file), rotating=False)
    handler = coadd.log.fh
    assert handler is not None

    try:
        with coadd.create_pool(2) as pool:
            assert pool.map_async(_use_pool, [1, 2, 3]).get(60) == [1000, 2000, 3000]
    finally:
        coadd.log.removeHandler(handler)
        coadd.log.log_filename = coadd.log.fh = None

    text = log_file.read_text()
    assert all(f"Value {value}" in text for value in [1, 2, 3])


def test_process_all(exposure: pathlib.Path, agcam: pathlib.Path, exposure_database):
    # A calibration, which is ignored.
    fits.PrimaryHDU(
        header=fits.Header({"IMAGETYP": "flat", "OBSTIME": "2026-01-15T02:00:00"})
    ).writeto(exposure.with_name("sdR-s-b1-00012344.fits.gz"))

    coadd.process_all_spec_frames(exposure.parent, generate_qa=False, **KWARGS)

    for table, n_rows in [("guiderdata", 6), ("frames", 6)]:
        name = f"lvm.guider.mjd_{SJD}_{table}.parquet"
        summary = polars.read_parquet(agcam / "coadds" / name)
        assert len(summary) == n_rows
        assert set(summary["spec_frameno"]) == {12345}


def test_process_all_empty(tmp_path: pathlib.Path):
    assert coadd.process_all_spec_frames(tmp_path) is None


def write_table(
    path: pathlib.Path, exposure_no: int, frameno: list[int], telescope: str = "sci"
) -> pathlib.Path:
    """Writes the table with the guider data of a co-add. Returns the co-add path."""

    file = path / f"lvm.{telescope}.coadd_s{exposure_no:08d}.fits"
    file.touch()
    for table in ["guiderdata", "frames"]:
        data = polars.DataFrame({"telescope": telescope, "frameno": frameno})
        data.write_parquet(file.with_name(f"{file.stem}_{table}.parquet"))

    return file


def test_process_all_missing_table(tmp_path: pathlib.Path, monkeypatch):
    for exposure_no in [1, 2]:
        write_table(tmp_path, exposure_no, [exposure_no])
        fits.PrimaryHDU(
            header=fits.Header({"IMAGETYP": "object", "OBSTIME": "2026-01-15T02:00:00"})
        ).writeto(tmp_path / f"sdR-s-b1-{exposure_no:08d}.fits.gz")
    (tmp_path / "lvm.sci.coadd_s00000001_guiderdata.parquet").unlink()

    def coadd_file(file: pathlib.Path, **kwargs):
        exposure_no = coadd.get_spec_frameno(file)
        return [tmp_path / f"lvm.sci.coadd_s{exposure_no:08d}.fits"]

    monkeypatch.setattr(coadd, "coadd_from_spec_frame", coadd_file)
    coadd.process_all_spec_frames(tmp_path)

    summary = polars.read_parquet(tmp_path / f"lvm.guider.mjd_{SJD}_guiderdata.parquet")
    assert summary["spec_frameno"].to_list() == [2]


def summarise(tmp_path: pathlib.Path, exposures: dict[int, list[int]]):
    files = [
        write_table(tmp_path, number, frames).with_name(
            f"lvm.sci.coadd_s{number:08d}_frames.parquet"
        )
        for number, frames in exposures.items()
    ]
    return coadd.create_summary_file(files, tmp_path / "a/b.parquet", list(exposures))


def test_summary_file(tmp_path: pathlib.Path):
    summary = summarise(tmp_path, {10: [1, 2], 11: [3]})

    assert summary["frameno"].to_list() == [1, 2, 3]
    assert summary["spec_frameno"].to_list() == [10, 10, 11]
    assert len(polars.read_parquet(tmp_path / "a/b.parquet")) == 3


def test_summary_file_large_exposure_number(tmp_path: pathlib.Path):
    assert summarise(tmp_path, {66934: [1]})["spec_frameno"].to_list() == [66934]

    # The number is also correct in the file.
    summary = polars.read_parquet(tmp_path / "a/b.parquet")
    assert summary["spec_frameno"].to_list() == [66934]
    assert summary["spec_frameno"].dtype == polars.Int32


def test_summary_file_sorted(tmp_path: pathlib.Path):
    assert summarise(tmp_path, {11: [3], 10: [1, 2]})["frameno"].to_list() == [1, 2, 3]


def test_summary_file_other_columns(tmp_path: pathlib.Path):
    """The tables may have been created with a version with other columns."""

    files = [tmp_path / "a.parquet", tmp_path / "b.parquet"]
    data = polars.DataFrame({"telescope": ["sci"], "frameno": [1]})
    data.write_parquet(files[0])
    data.with_columns(new=1.0, frameno=polars.lit(2)).write_parquet(files[1])

    summary = coadd.create_summary_file(files, tmp_path / "summary.parquet")

    assert summary["frameno"].to_list() == [1, 2]
    assert summary["new"].to_list() == [None, 1.0]


def test_coadd_to_database_errors(coadded, tmp_path, database, logs: list[str]):
    with pytest.raises(RuntimeError, match="Cannot find co-add file"):
        coadd.coadd_to_database(tmp_path / "a.fits")

    # The errors loading the tables are only logged.
    file = tmp_path / f"{COADD}.fits"
    file.write_bytes((coadded[0] / file.name).read_bytes())
    fits.delval(file, "PAMIN", extname="GLOBAL")
    coadd.coadd_to_database(file, exposure_no=1)

    assert any("Failed loading frames to database" in message for message in logs)
    assert "Cannot find guider frames file" in logs[-1]


def test_coadd_to_database_no_exposure(coadded, database: SimulatedDatabase):
    file = coadded[0] / f"{COADD}.fits"
    coadd.coadd_to_database(file, exposure_no=1)
    coadd.coadd_to_database(file)

    # The number is in the name of the file.
    coadds = database.table("lvmopsdb.guider_coadd")
    assert sorted(coadds["exposure_no"]) == [1, 12345]
    frames = database.table("lvmopsdb.guider_frame")
    assert set(frames["exposure_no"]) == {1, 12345}


def test_coadd_to_database_unknown_exposure(database, tmp_path: pathlib.Path):
    file = tmp_path / "lvm.sci.coadd_00000001_00000006.fits"
    file.touch()

    with pytest.raises(ValueError, match="Cannot determine the exposure number"):
        coadd.coadd_to_database(file)

    assert database.connections == []


def make_old(file: pathlib.Path):
    """Changes a file to look as if it was created by an old version."""

    fits.setval(file, "GUIDERV", value="0.3.0", extname="PROC")


def test_reprocess_agcam(
    agcam: pathlib.Path, exposure_database, solve_field: SolveField
):
    file = agcam / "lvm.sci.agcam.east_00000006.fits"
    make_old(file)
    solve_field.set_default(Sky("sci").camera_wcs("east"))

    frame = coadd.create_framedata(file)

    assert frame is not None and frame.reprocessed and frame.stacked
    assert frame.data is not None
    assert frame.solution.pointing == pytest.approx(
        Sky("sci").camera_wcs("east").wcs_pix2world([[800, 550]], 0)[0], abs=1e-3
    )

    path = agcam / "reprocessed" / file.name
    head = fits.getheader(path, "PROC")
    assert head["GUIDERV"] == "0.99.0"
    assert head["ORIGFILE"] == file.name
    assert head["REPROC"] is True
    assert head["WCSMODE"] == "astrometrynet"
    assert head["ZEROPT"] == pytest.approx(-23, abs=0.05)
    assert path.with_suffix(".parquet").exists()

    # The original file does not change, and the new one is used the next time.
    assert fits.getval(file, "GUIDERV", "PROC") == "0.3.0"
    n_calls = len(solve_field.calls)
    assert coadd.reprocess_agcam(file) == path
    assert len(solve_field.calls) == n_calls


def test_reprocess_agcam_unsolved(agcam: pathlib.Path, solve_field: SolveField):
    file = agcam / "lvm.sci.agcam.east_00000006.fits"
    solve_field.fail()

    path = coadd.reprocess_agcam(file)
    assert fits.getval(path, "WCSMODE", "PROC") == "none"
    assert fits.getval(path, "SOLVED", "PROC") is False


def test_reprocess_agcam_no_proc(tmp_path: pathlib.Path):
    file = tmp_path / "lvm.sci.agcam.east_00000006.fits"
    raw = fits.Header(
        {"TELESCOP": "sci", "CAMNAME": "east", "DATE-OBS": "2026-01-15T03:00:00"}
    )
    fits.PrimaryHDU(header=raw).writeto(file)

    assert coadd.reprocess_agcam(file) is None
    assert coadd.create_framedata(file) is None


@pytest.fixture()
def legacy(agcam: pathlib.Path) -> pathlib.Path:
    """A directory with a guider frame in the format used before 0.4.0."""

    (agcam / "lvm.sci.guider_00000006.fits").unlink()

    proc = fits.Header(
        {
            "FILE0": str(agcam / "lvm.sci.agcam.east_00000006.fits"),
            "FILE1": str(agcam / "lvm.sci.agcam.west_00000006.fits"),
            "ACQUISIT": False,
            "TELESCOP": "sci",
            "FRAMENO": 6,
            "RAFIELD": 85.0,
            "DECFIELD": -50.0,
        }
    )
    fits.HDUList(
        [fits.PrimaryHDU(), fits.ImageHDU(header=proc, name="ASTROMETRY")]
    ).writeto(agcam / "proc-lvm.sci.agcam_00000006.fits")

    return agcam


def test_reprocess_legacy_guider_frame(legacy: pathlib.Path):
    (legacy / "reprocessed").mkdir()

    path = coadd.reprocess_legacy_guider_frame(legacy, 6, "sci")
    assert path == legacy / "reprocessed/lvm.sci.guider_00000006.fits"

    head = fits.getheader(path, "GUIDERDATA")
    assert head["GUIDERV"] == "0.99.0"
    assert head["GUIDMODE"] == "guide"
    assert head["NCAMSOL"] == 2
    assert head["SOLVED"] is True
    assert head["PAMEAS"] == pytest.approx(180, abs=0.012)
    assert head["FILEWEST"] == "lvm.sci.agcam.west_00000006.fits"
    assert path.with_suffix(".parquet").exists()

    # The next time it does not need to be created.
    assert coadd.reprocess_legacy_guider_frame(legacy, 6, "sci") == path


def test_reprocess_legacy_guider_frame_directory(legacy: pathlib.Path):
    coadd.reprocess_legacy_guider_frame(legacy, 6, "sci")


def test_reprocess_legacy_guider_frame_no_sources(legacy: pathlib.Path):
    for camera in ["east", "west"]:
        (legacy / f"lvm.sci.agcam.{camera}_00000006.parquet").unlink()

    with pytest.raises(RuntimeError, match="No sources found"):
        coadd.reprocess_legacy_guider_frame(legacy, 6, "sci")


class FakeObserver:
    """Replaces the observer of the file system."""

    def __init__(self, timeout: float):
        self.schedules: list[str] = []
        self.stopped = False
        self.joined = False

    def schedule(self, handler: Any, path: str):
        self.schedules.append(path)

    def start(self):
        pass

    def unschedule_all(self):
        self.schedules.clear()

    def stop(self):
        self.stopped = True

    def join(self):
        self.joined = True


@pytest.fixture()
def watch(data_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """Runs the watcher until an exception is raised in the third iteration."""

    observer = FakeObserver(5)
    monkeypatch.setattr(coadd, "PollingObserver", lambda timeout: observer)
    monkeypatch.setattr(coadd.log, "start_file_logger", lambda *_, **__: None)

    def run(error: type[BaseException]) -> FakeObserver:
        n_sleeps = 0

        def sleep(seconds: float):
            nonlocal n_sleeps
            n_sleeps += 1
            if n_sleeps == 2:
                (data_path / "spectro" / str(SJD)).mkdir(parents=True)
            elif n_sleeps == 4:
                raise error

        monkeypatch.setattr(coadd, "time", SimpleNamespace(sleep=sleep))
        coadd.watch_for_files(str(data_path / "spectro"))

        return observer

    return run


def test_watch_for_files(watch, data_path: pathlib.Path):
    observer = watch(KeyboardInterrupt)

    assert observer.schedules == [str(data_path / "spectro" / str(SJD))]
    assert observer.stopped and observer.joined
    assert (data_path / "agcam" / str(SJD) / "coadds").exists()


def test_watch_for_files_error(watch, logs: list[str]):
    with pytest.raises(RuntimeError):
        watch(RuntimeError("bad directory"))

    observer: Any = coadd.PollingObserver(timeout=5)
    assert observer.stopped and observer.joined
    assert any("bad directory" in message for message in logs)


@pytest.fixture()
def processed(tmp_path: pathlib.Path, monkeypatch) -> list[pathlib.Path]:
    """The files processed by the event handler, instead of co-adding them."""

    files: list[pathlib.Path] = []

    def coadd_file(file: pathlib.Path, **kwargs):
        files.append(file)
        return [write_table(tmp_path, coadd.get_spec_frameno(file), [1, 2])]

    monkeypatch.setattr(coadd, "coadd_from_spec_frame", coadd_file)

    return files


def write_spec(path: pathlib.Path, exposure_no: int = 5, image_type: str = "object"):
    file = path / f"sdR-s-b1-{exposure_no:08d}.fits.gz"
    fits.PrimaryHDU(header=fits.Header({"IMAGETYP": image_type})).writeto(file)

    return file


@pytest.mark.parametrize("moved", [True, False])
def test_event_handler(tmp_path: pathlib.Path, processed: list, moved: bool):
    file = write_spec(tmp_path)
    event = FileMovedEvent("tmp", str(file)) if moved else FileCreatedEvent(str(file))

    coadd.SpecPatternEventHandler().dispatch(event)

    assert processed == [file]
    for table in ["frames", "guiderdata"]:
        summary = polars.read_parquet(
            tmp_path / f"lvm.guider.mjd_{SJD}_{table}.parquet"
        )
        assert summary["spec_frameno"].to_list() == [5, 5]


def test_event_handler_ignored(tmp_path: pathlib.Path, processed: list):
    handler = coadd.SpecPatternEventHandler()

    handler.dispatch(FileModifiedEvent(str(write_spec(tmp_path))))
    handler.dispatch(FileCreatedEvent(str(write_spec(tmp_path, 6, "flat"))))
    handler.dispatch(FileCreatedEvent(str(tmp_path / "sdR-s-b1-00000007.fits.gz")))
    handler.dispatch(FileCreatedEvent(str(tmp_path / "sdR-s-r1-00000005.fits.gz")))

    assert processed == []
    assert not handler.lock.locked()


def test_event_handler_error(tmp_path: pathlib.Path, monkeypatch, logs: list[str]):
    def fail(*args, **kwargs):
        raise ValueError("bad file")

    monkeypatch.setattr(coadd, "coadd_from_spec_frame", fail)

    handler = coadd.SpecPatternEventHandler()
    handler.dispatch(FileCreatedEvent(str(write_spec(tmp_path))))

    assert logs[-1] == "error: Error found while processing file: bad file"
    assert not handler.lock.locked()


def test_event_handler_missing_table(tmp_path: pathlib.Path, processed: list):
    write_table(tmp_path, 4, [1]).with_name(
        "lvm.sci.coadd_s00000004_frames.parquet"
    ).unlink()

    coadd.SpecPatternEventHandler().dispatch(
        FileCreatedEvent(str(write_spec(tmp_path)))
    )

    assert (tmp_path / f"lvm.guider.mjd_{SJD}_frames.parquet").exists()


def test_save_camera_not_stacked(agcam: pathlib.Path, exposure_database):
    unstack(agcam, "lvm.sci.agcam.west_*.fits")

    files = sorted(agcam.glob("lvm.sci.agcam.*.fits"))
    coadd.create_global_coadd(files, "sci", save_camera_coadded=True, generate_qa=False)

    assert len(list(agcam.glob("coadds/lvm.sci.coadd.east_*.fits"))) == 1
    assert len(list(agcam.glob("coadds/lvm.sci.coadd.west_*.fits"))) == 0


@pytest.fixture()
def solution(
    camera: CoAdd_CameraSolution, agcam: pathlib.Path, tmp_path: pathlib.Path
) -> GlobalSolution:
    """A solution to plot, with a single camera."""

    guider_solutions = [
        coadd.get_guider_solutions(agcam, "sci", frameno) for frameno in range(1, 7)
    ]
    return GlobalSolution(
        telescope="sci",
        coadd_solutions=[camera],
        guider_solutions=[gs for gs in guider_solutions if gs is not None],
        path=tmp_path / "test.fits",
    )


def test_plot_without_subplots(solution: GlobalSolution, tmp_path: pathlib.Path):
    plotting.plot_qa(solution, tmp_path / "plots", save_subplots=False)

    assert len(list((tmp_path / "plots").glob("*.pdf"))) == 4
    assert not (tmp_path / "plots/subplots").exists()


def test_plot_closes_figures(solution: GlobalSolution, tmp_path: pathlib.Path):
    plotting.plot_qa(solution, tmp_path / "plots", save_subplots=False)

    assert plt.get_fignums() == []


def test_plot_guider_offsets_pa(
    solution: GlobalSolution, tmp_path: pathlib.Path, monkeypatch
):
    data = solution.guider_data()
    data = data.with_columns(pa_field=180.0, pa=0.01)
    monkeypatch.setattr(solution, "guider_data", lambda: data)

    # Keep the figure to check it.
    with monkeypatch.context() as context:
        context.setattr(plotting.plt, "close", lambda *_: None)
        plotting.plot_guider_offsets(tmp_path / "offsets.pdf", solution)

    # The line in the right axis of the top panel.
    lines = [
        numpy.asarray(line.get_ydata(), float)
        for ax in plt.gcf().axes
        if ax.get_ylabel().startswith("Position angle error")
        for line in ax.lines
    ]
    assert numpy.abs(lines[0]).max() < 1

    plt.close("all")


def test_plot_pa_wrap(solution: GlobalSolution):
    data = solution.guider_data().with_columns(
        pa=polars.Series([359.99, None, 0.01] * 2)
    )

    figure, ax = plt.subplots()
    plotting._plot_pa_axes(ax, data)

    # The other axis has the error.
    error = numpy.asarray(figure.axes[1].lines[0].get_ydata(), float)
    assert numpy.nanmax(numpy.abs(error)) < 0.1

    plt.close(figure)


def test_save_subplot(tmp_path: pathlib.Path):
    figure, axes = plt.subplots(1, 2)

    plotting.save_subplot(figure, axes[0], tmp_path / "a/one.png")
    plotting.save_subplot(figure, list(axes), tmp_path / "a/two.png", pad=0.1)

    one, two = (plt.imread(tmp_path / f"a/{name}.png") for name in ["one", "two"])
    assert one.shape[1] < two.shape[1]
