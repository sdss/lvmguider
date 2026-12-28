#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-27
# @Filename: test_cameras.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import asyncio
import pathlib

from typing import TYPE_CHECKING, Any

import numpy
import polars
import pytest
from astropy.io import fits

from lvmguider.cameras import Cameras
from lvmguider.extraction import extract_sources
from lvmguider.maskbits import GuiderStatus
from lvmguider.tools import get_dark_subtracted_data, wait_until_cameras_are_idle

from .simulation import AG_SHAPE


if TYPE_CHECKING:
    from .simulation import SimulatedDatabase, SimulatedLVM


@pytest.fixture()
def cameras(command: Any) -> Cameras:
    return command.actor.cameras


async def run(actor: Any, command_string: str):
    command = await actor.invoke_mock_command(command_string)
    await command

    return command


async def test_expose(cameras: Cameras, command: Any, lvm: SimulatedLVM):
    filenames, frameno, sources = await cameras.expose(command, extract_sources=True)

    assert frameno == 1
    assert {file.name for file in filenames} == {
        "lvm.sci.agcam.east_00000001.fits",
        "lvm.sci.agcam.west_00000001.fits",
    }
    assert lvm.commands("agcam") == ["expose -n 1 --object 5.0"]

    assert sources is not None and len(sources) == 2
    for file in filenames:
        table = polars.read_parquet(file.with_suffix(".parquet"))
        assert table["valid"].sum() >= 10

        proc = fits.getheader(file, "PROC")
        assert proc["SOURCESF"] == file.with_suffix(".parquet").name
        assert proc["DIRNAME"] == str(lvm.path)
        assert proc["WCSMODE"] == "none"

        # A Gaussian with a sigma of 1.5 pixels.
        assert proc["FWHM"] == pytest.approx(1.5 * 2.355 * 1.009, rel=0.1)

    frame = command.get("frame")[0]
    assert frame["seqno"] == 1
    assert frame["flavour"] == "object"
    assert frame["focus_position"] == 35.0
    assert frame["n_sources"] >= 20
    assert command.actor.status == GuiderStatus.IDLE


async def test_expose_without_sources(cameras: Cameras, command: Any):
    filenames, _, sources = await cameras.expose(command)

    assert sources is None
    assert not any(file.with_suffix(".parquet").exists() for file in filenames)
    assert command.get("frame")[0]["fwhm"] == -999.0


async def test_header_keywords(cameras: Cameras, command: Any):
    filenames, *_ = await cameras.expose(command, header_keywords={"ISFSWEEP": True})

    assert all(fits.getval(file, "ISFSWEEP", "PROC") for file in filenames)


async def test_header_keywords_retry(cameras: Cameras, command: Any, lvm: SimulatedLVM):
    lvm.failures["agcam expose"] = 1
    filenames, *_ = await cameras.expose(command, header_keywords={"ISFSWEEP": True})

    assert all(fits.getval(file, "ISFSWEEP", "PROC") for file in filenames)


async def test_expose_retries(cameras: Cameras, command: Any, lvm: SimulatedLVM):
    lvm.failures["agcam expose"] = 3

    filenames, *_ = await cameras.expose(command)

    assert len(filenames) == 2
    assert len(lvm.commands("agcam")) == 4
    assert command.actor.status == GuiderStatus.IDLE
    assert sum("Retrying" in text for text in command.text("warning")) == 3


async def test_expose_fails(cameras: Cameras, command: Any, lvm: SimulatedLVM):
    lvm.failures["agcam expose"] = 4

    with pytest.raises(RuntimeError, match="Failed while exposing cameras"):
        await cameras.expose(command)

    assert command.actor.status == GuiderStatus.IDLE | GuiderStatus.FAILED


@pytest.mark.parametrize("n_images,fails", [(1, False), (3, False), (4, True)])
async def test_shifted_images(
    cameras: Cameras, command: Any, lvm: SimulatedLVM, n_images: int, fails: bool
):
    lvm.empty_images = n_images

    if fails:
        with pytest.raises(RuntimeError, match="Run out of retries"):
            await cameras.expose(command)
    else:
        _, frameno, _ = await cameras.expose(command)
        assert frameno == n_images + 1
        assert "Found shifted images. Retrying." in command.text("warning")


def test_is_shifted(cameras: Cameras):
    data = numpy.full((100, 100), 500, "uint16")
    assert not cameras.is_shifted(data)

    data[:10] = 40000
    assert not cameras.is_shifted(data)

    data[10, 0] = 40000
    assert cameras.is_shifted(data)

    assert cameras.is_shifted(numpy.zeros((100, 100)))


async def test_seqno(cameras: Cameras, command: Any, lvm: SimulatedLVM):
    (lvm.path / "lvm.sci.agcam.east_00000041.fits").touch()
    (lvm.path / "lvm.skye.agcam.east_00000099.fits").touch()

    assert cameras.get_next_seqno() == 42

    # The value is cached until it is reset.
    (lvm.path / "lvm.sci.agcam.east_00000050.fits").touch()
    assert cameras.get_next_seqno() == 42

    cameras.reset_seqno()
    assert cameras.get_next_seqno() == 51


async def test_seqno_new_night(cameras: Cameras, command: Any, lvm: SimulatedLVM):
    (lvm.path / "lvm.sci.agcam.east_00000041.fits").touch()
    assert cameras.get_next_seqno() == 42

    await asyncio.sleep(86400)
    assert cameras.get_next_seqno() == 1


async def test_dark(cameras: Cameras, command: Any, lvm: SimulatedLVM):
    await cameras.expose(command)
    warnings = command.text("warning")
    assert "No dark frame found for camera east." in warnings

    dark_files, *_ = await cameras.expose(command, flavour="dark")
    for camera in ["east", "west"]:
        file = lvm.path / f"lvm.sci.agcam.{camera}_00000002.fits"
        info = lvm.path / f"lvm.sci.agcam.{camera}.dark.dat"
        assert file in dark_files
        assert info.read_text().strip() == str(file)

    filenames, *_ = await cameras.expose(command)
    for file in filenames:
        camera = fits.getval(file, "CAMNAME", "RAW")
        assert fits.getval(file, "DARKFILE", "PROC") == (
            f"lvm.sci.agcam.{camera}_00000002.fits"
        )

        data, dark_subtracted = get_dark_subtracted_data(file)
        raw = fits.getdata(file, "RAW")

        assert dark_subtracted
        assert data.shape == AG_SHAPE
        numpy.testing.assert_allclose(data, raw / 5 - 400 / 5, atol=1e-3)


async def test_dark_used_to_extract_sources(
    cameras: Cameras, command: Any, lvm: SimulatedLVM
):
    lvm.hot_spots = [(400, 300)]
    await cameras.expose(command, flavour="dark")
    (filename, *_), *_ = await cameras.expose(command, extract_sources=True)

    def is_detected(sources: polars.DataFrame) -> bool:
        x, y = sources.select("x", "y").to_numpy().T
        return bool((numpy.hypot(x - 400, y - 300) < 2).any())

    sources = polars.read_parquet(filename.with_suffix(".parquet"))
    assert len(sources) > 10
    assert not is_detected(sources)

    # The dark in the header is the same.
    assert extract_sources(filename)["flux"].equals(sources["flux"])

    # Without a dark the spot is detected as a source.
    fits.delval(filename, "DARKFILE", extname="PROC")
    assert is_detected(extract_sources(filename))


async def test_dark_after_restart(cameras: Cameras, command: Any):
    await cameras.expose(command, flavour="dark")

    # A new instance reads the path to the dark from disk.
    filenames, *_ = await Cameras("sci").expose(command)

    assert all("00000001" in fits.getval(fn, "DARKFILE", "PROC") for fn in filenames)


async def test_dark_from_previous_night(
    cameras: Cameras, command: Any, lvm: SimulatedLVM
):
    dark_files, *_ = await cameras.expose(command, flavour="dark")

    await asyncio.sleep(86400)
    lvm.path = lvm.path.with_name("61056")
    lvm.path.mkdir()
    (filename, *_), *_ = await cameras.expose(command)

    # The level is 500 counts in the image and 400 in the dark, in 5 seconds. Since the
    # frame numbers restart, the image may be subtracted from itself.
    data, dark_subtracted = get_dark_subtracted_data(filename)
    assert dark_subtracted
    assert numpy.median(data) == pytest.approx(20, abs=0.5)

    # The path is complete, since the dark is in other directory.
    dark_file = fits.getval(filename, "DARKFILE", "PROC")
    assert pathlib.Path(dark_file) in dark_files


async def test_focus_position_not_available(
    cameras: Cameras, command: Any, lvm: SimulatedLVM
):
    lvm.failures["foc status"] = 1

    await cameras.expose(command)

    assert command.get("frame")[0]["focus_position"] == -999
    assert any("Failed getting sci focuser" in msg for msg in command.text("warning"))


async def test_source_extraction_fails(
    cameras: Cameras, command: Any, monkeypatch: pytest.MonkeyPatch
):
    def fail(file: pathlib.Path, dark_file: Any = None):
        raise ValueError("bad image")

    monkeypatch.setattr("lvmguider.cameras.extract_sources_func", fail)

    filenames, _, sources = await cameras.expose(command, extract_sources=True)

    assert len(filenames) == 2
    assert sources is None
    assert "Failed extracting sources: bad image" in command.text("warning")


async def test_stagger(cameras: Cameras, command: Any, lvm: SimulatedLVM):
    await asyncio.sleep(0.3)
    await cameras.expose(command, exposure_time=1.5)

    # The slot of sci is zero, with a period of two seconds.
    assert lvm.exposure_ends[0] % 2 == pytest.approx(0, abs=1e-3)


async def test_database(
    cameras: Cameras, command: Any, database: SimulatedDatabase, lvm: SimulatedLVM
):
    await cameras.expose(command, extract_sources=True)

    frames = database.table("lvmopsdb.agcam_frame")
    assert sorted(frames["camera"]) == ["east", "west"]
    assert set(frames["telescope"]) == {"sci"}
    assert (frames["exptime"] == 5).all()
    assert (frames["fwhm"] > 3).all()


async def test_database_keeps_other_nights(
    cameras: Cameras, command: Any, database: SimulatedDatabase, lvm: SimulatedLVM
):
    await cameras.expose(command)

    await asyncio.sleep(86400)
    lvm.path = lvm.path.with_name("61056")
    lvm.path.mkdir()
    await cameras.expose(command)

    frames = database.table("lvmopsdb.agcam_frame")
    assert sorted(frames["mjd"]) == [61055, 61055, 61056, 61056]


async def test_database_not_available(cameras: Cameras, command: Any, monkeypatch):
    import peewee

    def connect(*args, **kwargs):
        raise peewee.OperationalError("connection refused")

    monkeypatch.setattr(peewee.SqliteDatabase, "connect", connect)

    filenames, *_ = await cameras.expose(command)
    assert len(filenames) == 2


async def test_expose_command(actor, lvm: SimulatedLVM):
    command = await run(actor, "expose -t 2 --flavour dark")

    assert command.status.did_succeed
    assert lvm.commands("agcam") == ["status", "expose -n 1 --dark 2.0"]
    assert actor.status == GuiderStatus.IDLE


async def test_expose_command_bad_flavour(actor):
    command = await run(actor, "expose --flavour flat")

    assert command.status.did_fail


async def test_expose_command_fails(actor, lvm: SimulatedLVM):
    lvm.failures["agcam expose"] = 4

    command = await run(actor, "expose")

    assert command.status.did_fail


@pytest.mark.parametrize("stop", ["stop", "stop --soft"])
async def test_expose_command_loop(actor, lvm: SimulatedLVM, stop: str):
    command = await actor.invoke_mock_command("expose -t 2 --loop")
    while len(lvm.exposure_ends) < 2:
        await asyncio.sleep(0.1)

    try:
        await run(actor, stop)
        await asyncio.wait([command], timeout=30)
        assert command.done()
        assert command.status.did_succeed
        assert actor.status == GuiderStatus.IDLE

        n_exposures = len(lvm.exposure_ends)
        await asyncio.sleep(30)
        assert len(lvm.exposure_ends) == n_exposures
    finally:
        # Stop the loop so that it does not affect other tests.
        lvm.failures["agcam expose"] = 4
        await command


async def test_expose_command_loop_while_guiding(actor, lvm: SimulatedLVM):
    guide = await actor.invoke_mock_command("guide 85 -50")
    while len(lvm.exposure_ends) < 1:
        await asyncio.sleep(0.1)

    task = actor.guide_task
    assert (await run(actor, "expose --loop")).status.did_fail
    assert actor.guide_task is task or task.done()

    await run(actor, "stop")
    await guide


async def test_wait_until_idle(command: Any, lvm: SimulatedLVM):
    lvm.camera_states = ["exposing", "reading", "idle"]

    now = asyncio.get_running_loop().time()
    assert await wait_until_cameras_are_idle(command)

    assert asyncio.get_running_loop().time() - now == pytest.approx(4.75)
    assert command.text("warning") == ["Waiting until cameras are idle."]


async def test_wait_until_idle_reconnects(command: Any, lvm: SimulatedLVM):
    lvm.camera_states = ["exposing"]

    assert await wait_until_cameras_are_idle(command)
    assert lvm.commands("agcam")[-1] == "reconnect"
    assert asyncio.get_running_loop().time() >= 30


async def test_wait_until_idle_timeout(command: Any, lvm: SimulatedLVM):
    lvm.camera_states = ["exposing"]

    with pytest.raises(TimeoutError):
        await wait_until_cameras_are_idle(command, reconnect=False)


@pytest.mark.parametrize("failure", ["agcam status", "agcam reconnect"])
async def test_wait_until_idle_fails(command: Any, lvm: SimulatedLVM, failure: str):
    lvm.camera_states = ["exposing"]
    lvm.failures[failure] = 1

    with pytest.raises(ValueError, match=f"{failure.split()[1]}' failed"):
        await wait_until_cameras_are_idle(command)


async def test_wait_until_idle_no_cameras(command: Any, monkeypatch):
    from .simulation import Sky

    monkeypatch.setattr(Sky, "cameras", [])

    with pytest.raises(TimeoutError):
        await wait_until_cameras_are_idle(command, reconnect=False)
