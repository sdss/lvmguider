#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-27
# @Filename: test_guide.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests of the guide loop and the commands that control it, using the actor."""

from __future__ import annotations

import asyncio

from typing import TYPE_CHECKING, Any

import numpy
import polars
import pytest
from astropy.io import fits

from lvmguider.cameras import Cameras
from lvmguider.guider import CriticalGuiderError, Guider
from lvmguider.maskbits import GuiderStatus


if TYPE_CHECKING:
    from .simulation import SimulatedDatabase, SimulatedLVM, Sky, SolveField


GUIDE = "guide 85 -50"

#: Duration of the simulated slow updates, in seconds.
SLOW_UPDATE = 1.5


async def run(actor: Any, command_string: str):
    """Runs a command until it finishes."""

    command = await actor.invoke_mock_command(command_string)
    await command

    return command


def values(command: Any, keyword: str) -> list[Any]:
    """The values of a keyword in the replies to a command."""

    return [rep.message[keyword] for rep in command.replies if keyword in rep.message]


def texts(command: Any) -> str:
    """All the text messages output by a command."""

    return "\n".join(
        str(value) for key in ["text", "error"] for value in values(command, key)
    )


async def wait_for(condition, timeout: float = 300):
    """Waits, in simulated time, until a condition is true."""

    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.1)


async def start_loop(actor: Any, n_corrections: int = 1, options: str = ""):
    """Starts the guide loop and waits until a number of iterations are complete."""

    command = await actor.invoke_mock_command(f"{GUIDE} {options}")
    await wait_for(lambda: len(values(command, "correction_applied")) >= n_corrections)

    return command


async def test_one_iteration_measures_and_corrects(actor, sky: Sky, lvm: SimulatedLVM):
    sky.ra_error, sky.dec_error = 20, -10

    command = await run(actor, f"{GUIDE} --one")
    assert command.status.did_succeed

    # The offset is what needs to be added to the pointing to reach the field.
    pointing = values(command, "measured_pointing")[0]
    assert pointing["frameno"] == 1
    assert pointing["mode"] == "acquisition"
    assert pointing["radec_offset"] == pytest.approx([-20, 10], abs=0.05)
    assert pointing["separation"] == pytest.approx(numpy.hypot(20, 10), abs=0.05)
    assert pointing["dec"] == pytest.approx(-50 - 10 / 3600, abs=1e-5)
    assert pointing["pa"] == pytest.approx(180, abs=0.02)
    assert pointing["zero_point"] == pytest.approx(-23, abs=0.02)

    # Both cameras were solved.
    cameras = values(command, "camera_solution")
    assert {camera["camera"] for camera in cameras} == {"east", "west"}
    assert all(camera["solved"] for camera in cameras)
    assert all(camera["wcs_mode"] == "astrometrynet" for camera in cameras)

    # The proportional term is 0.99, so 1% of the error remains.
    assert len(lvm.commands("pwi")) == 1
    assert sky.ra_error == pytest.approx(0.2, abs=0.05)
    assert sky.dec_error == pytest.approx(-0.1, abs=0.05)
    assert lvm.commands("km") == []

    assert actor.status == GuiderStatus.IDLE
    assert actor.guider is None


async def test_offset_command(actor, sky: Sky, lvm: SimulatedLVM):
    sky.ra_error = 20

    command = await run(actor, f"{GUIDE} --one")

    applied = values(command, "correction_applied")[0]
    options = lvm.commands("pwi")[0].split()

    assert options[0] == "offset"
    assert options[1::2] == [
        "--axis0_add_arcsec",
        "--axis1_add_arcsec",
        "--axis_error",
        "--timeout",
    ]
    offsets = [float(options[2]), float(options[4])]
    assert offsets == pytest.approx(applied["motax_applied"], abs=0.001)
    assert options[6] == "1.0"
    assert options[8] == "10.0"


async def test_loop_acquires_and_guides(
    actor, sky: Sky, lvm: SimulatedLVM, solve_field: SolveField
):
    sky.ra_error, sky.dec_error = 20, -10

    command = await start_loop(actor, n_corrections=3)
    assert actor.status & GuiderStatus.GUIDING
    assert not actor.status & (GuiderStatus.ACQUIRING | GuiderStatus.DRIFTING)

    stop = await run(actor, "stop")
    await command
    assert stop.status.did_succeed
    assert command.status.did_succeed

    modes = [value["mode"] for value in values(command, "measured_pointing")[:3]]
    assert modes == ["acquisition", "acquisition", "guide"]

    # The first iteration leaves the telescope within the tolerance, which is measured
    # in the second one. After that, astrometry.net is not used.
    assert len(solve_field.calls) == 4
    wcs_modes = [value["wcs_mode"] for value in values(command, "camera_solution")[:6]]
    assert wcs_modes == ["astrometrynet"] * 4 + ["gaia"] * 2

    # The timeout is shorter when guiding.
    timeouts = [cmd.split()[-1] for cmd in lvm.commands("pwi")[:3]]
    assert timeouts == ["10.0", "10.0", "5.0"]

    assert abs(sky.ra_error) < 0.05
    assert abs(sky.dec_error) < 0.05
    assert actor.status == GuiderStatus.IDLE
    assert actor.guider is None


async def test_loop_reverts_to_acquisition(actor, sky: Sky):
    command = await start_loop(actor, n_corrections=2)
    assert actor.status & GuiderStatus.GUIDING

    sky.ra_error += 30
    await wait_for(lambda: actor.status & GuiderStatus.ACQUIRING)
    assert "Measured offset exceeds guide tolerance." in texts(command)

    await wait_for(lambda: actor.status & GuiderStatus.GUIDING)
    assert abs(sky.ra_error) < 1

    await run(actor, "stop")


async def test_status_while_guiding(actor):
    command = await start_loop(actor)

    labels = {
        label
        for value in values(await run(actor, "status"), "status_labels")
        for label in value.split(",")
    }
    assert "GUIDING" in labels
    assert "IDLE" not in labels

    await run(actor, "stop")
    await command

    status = await run(actor, "status")
    assert values(status, "status") == ["0x1"]
    assert values(status, "status_labels") == ["IDLE"]


async def test_files(actor, sky: Sky, lvm: SimulatedLVM):
    sky.ra_error, sky.dec_error = 20, -10
    await run(actor, f"{GUIDE} --one")

    header = fits.getheader(lvm.path / "lvm.sci.guider_00000001.fits", "GUIDERDATA")
    assert header["TELESCOP"] == "sci"
    assert header["FRAMENO"] == 1
    assert header["MJD"] == 61055
    assert header["FILEEAST"] == "lvm.sci.agcam.east_00000001.fits"
    assert header["FILEWEST"] == "lvm.sci.agcam.west_00000001.fits"
    assert header["DIRNAME"] == str(lvm.path)
    assert (header["RAFIELD"], header["DECFIELD"], header["PAFIELD"]) == (85, -50, 0)
    assert (header["XFFPIX"], header["ZFFPIX"]) == (2500, 1000)
    assert header["SOLVED"] is True
    assert header["NCAMSOL"] == 2
    assert header["OFFRAMEA"] == pytest.approx(-20, abs=0.05)
    assert header["OFFDEMEA"] == pytest.approx(10, abs=0.05)
    assert header["CORRAPPL"] is True
    assert header["AX0CORR"] == pytest.approx(0.99 * header["OFFA0MEA"], abs=0.002)
    assert header["AX1CORR"] == pytest.approx(0.99 * header["OFFA1MEA"], abs=0.002)
    assert header["ZEROPT"] == pytest.approx(-23, abs=0.02)
    assert header["CTYPE1"] == "RA---TAN"

    for camera in ["east", "west"]:
        file = lvm.path / f"lvm.sci.agcam.{camera}_00000001.fits"
        assert [hdu.name for hdu in fits.open(file)] == ["PRIMARY", "RAW", "PROC"]

        proc = fits.getheader(file, "PROC")
        assert proc["SOLVED"] is True
        assert proc["WCSMODE"] == "astrometrynet"
        assert proc["SOURCESF"] == file.with_suffix(".parquet").name
        assert proc["ZEROPT"] == pytest.approx(-23, abs=0.05)
        assert proc["CTYPE1"] == "RA---TAN"

    sources = polars.read_parquet(lvm.path / "lvm.sci.guider_00000001.parquet")
    assert set(sources["camera"]) == {"east", "west"}
    assert sources["source_id"].count() >= 30


async def test_database(actor, database: SimulatedDatabase):
    await run(actor, f"{GUIDE} --one")

    frames = database.table("lvmopsdb.agcam_frame")
    assert set(frames["camera"]) == {"east", "west"}
    assert set(frames["frameno"]) == {1}
    assert all(frames["solved"][-2:])

    assert {connection["database"] for connection in database.connections} == {"lvmdb"}


async def test_database_no_duplicates(actor, database: SimulatedDatabase):
    await run(actor, f"{GUIDE} --one")

    frames = database.table("lvmopsdb.agcam_frame")
    assert sorted(frames["camera"]) == ["east", "west"]


async def test_no_apply_corrections(actor, sky: Sky, lvm: SimulatedLVM):
    sky.ra_error = 20

    command = await run(actor, f"{GUIDE} --one --no-apply-corrections")

    assert command.status.did_succeed
    assert values(command, "correction_applied")[0]["motax_applied"] == [0.0, 0.0]
    assert lvm.commands("pwi") == []
    assert sky.ra_error == 20

    header = fits.getheader(lvm.path / "lvm.sci.guider_00000001.fits", "GUIDERDATA")
    assert header["CORRAPPL"] is False


async def test_apply_guider_corrections_disabled(actor, sky: Sky, lvm: SimulatedLVM):
    actor.config["apply_guider_corrections"] = False
    sky.ra_error = 20

    await start_loop(actor, n_corrections=4)
    await run(actor, "stop")

    # Only corrects while acquiring.
    assert len(lvm.commands("pwi")) == 2


async def test_corrections(actor, lvm: SimulatedLVM):
    command = await start_loop(actor)

    assert (await run(actor, "corrections disable")).status.did_succeed
    assert actor.guider.apply_corrections is False

    # Skip the iteration in progress.
    n_corrections = len(values(command, "correction_applied"))
    await wait_for(
        lambda: len(values(command, "correction_applied")) > n_corrections + 1
    )
    assert values(command, "correction_applied")[-1]["motax_applied"] == [0.0, 0.0]

    assert (await run(actor, "corrections enable")).status.did_succeed
    assert actor.guider.apply_corrections is True

    await run(actor, "stop")


@pytest.mark.parametrize(
    "command_string", ["corrections enable", "set-pixel 100 200", "reset-pixel"]
)
async def test_commands_fail_if_not_guiding(actor, command_string: str):
    command = await run(actor, command_string)

    assert command.status.did_fail
    assert "Guider is not" in texts(command)


async def test_set_pixel(actor, sky: Sky):
    command = await start_loop(actor, n_corrections=2)
    assert actor.status & GuiderStatus.GUIDING

    set_pixel = await run(actor, "set-pixel 2600 1000")
    assert "Guide pixel is now (2600.00, 1000.00)." in texts(set_pixel)
    assert actor.status & GuiderStatus.ACQUIRING

    await wait_for(lambda: actor.status & GuiderStatus.GUIDING)

    # The field is now 100 pixels away from the centre of the full frame.
    assert numpy.hypot(sky.ra_error, sky.dec_error) == pytest.approx(100.9, abs=0.5)

    reset = await run(actor, "reset-pixel")
    assert "Guide pixel is now (2500.00, 1000.00)." in texts(reset)

    await run(actor, "stop")
    await command


async def test_reference_pixel_option(actor, sky: Sky):
    await run(actor, f"{GUIDE} --one --reference-pixel 2500 1100")

    assert numpy.hypot(sky.ra_error, sky.dec_error) == pytest.approx(99.9, abs=0.5)


async def test_guide_tolerance_option(actor, sky: Sky):
    sky.ra_error = 20

    command = await run(actor, f"{GUIDE} --one --guide-tolerance 30")

    assert "Guide tolerance reached. Starting to guide." in texts(command)


async def test_guide_when_not_idle(actor):
    command = await start_loop(actor)

    second = await run(actor, "guide 10 -30")

    assert second.status.did_fail
    assert second.replies.get("error") == "Guider is not idle. Stop the guide loop."

    # The first command is still running.
    assert not command.done()

    await run(actor, "stop")


async def test_guide_when_not_idle_keeps_guider(actor):
    await start_loop(actor)
    guider = actor.guider

    try:
        await run(actor, "guide 10 -30")
        assert actor.guider is guider
    finally:
        await run(actor, "stop")


async def test_guide_fails_to_start(actor, lvm: SimulatedLVM):
    lvm.failures["agcam status"] = 1

    command = await run(actor, GUIDE)
    assert command.status.did_fail

    assert (await run(actor, "corrections enable")).status.did_fail


async def test_stop_when_idle(actor):
    command = await run(actor, "stop")

    assert command.status.did_succeed
    assert "Guider is not active." in texts(command)


async def test_stop_soft(actor):
    command = await start_loop(actor)

    stop = await run(actor, "stop --soft")
    assert "Stopping the guide loop." in texts(stop)
    assert actor.status & GuiderStatus.STOPPING

    again = await run(actor, "stop --soft")
    assert again.status.did_fail
    assert "already stopping" in texts(again)

    # Finishes the iteration in progress.
    n_corrections = len(values(command, "correction_applied"))
    await command
    assert len(values(command, "correction_applied")) == n_corrections + 1
    assert actor.status == GuiderStatus.IDLE


@pytest.mark.parametrize("options", ["", "--soft"])
async def test_stop_while_sleeping(actor, options: str):
    command = await start_loop(actor, options="--sleep 1000")
    await wait_for(lambda: actor.status & GuiderStatus.WAITING)

    now = asyncio.get_running_loop().time()
    await run(actor, f"stop {options}")
    await command

    assert asyncio.get_running_loop().time() - now < 1
    assert actor.status == GuiderStatus.IDLE


async def test_sleep_between_exposures(actor, lvm: SimulatedLVM):
    await start_loop(actor, n_corrections=2, options="--sleep 60")
    await run(actor, "stop")

    assert lvm.exposure_ends[1] - lvm.exposure_ends[0] >= 65


async def test_cloudy(actor, sky: Sky, lvm: SimulatedLVM):
    sky.cloudy = True

    command = await run(actor, f"{GUIDE} --one")

    assert lvm.commands("pwi") == []
    assert actor.status == GuiderStatus.IDLE
    assert values(command, "correction_applied") == []


async def test_astrometrynet_fails(
    actor, sky: Sky, lvm: SimulatedLVM, solve_field: SolveField
):
    solve_field.fail()
    sky.ra_error = 20

    command = await run(actor, f"{GUIDE} --one")

    assert "No astrometric solutions found." in texts(command)
    assert "Failed solving camera east with astrometry.net." in texts(command)
    assert lvm.commands("pwi") == []

    header = fits.getheader(lvm.path / "lvm.sci.guider_00000001.fits", "GUIDERDATA")
    assert header["SOLVED"] is False
    assert header["NCAMSOL"] == 0
    assert header["RAMEAS"] is None


def get_exposure_times(lvm: SimulatedLVM) -> list[float]:
    return [
        float(command.split()[-1])
        for command in lvm.commands("agcam")
        if command.startswith("expose")
    ]


async def test_exposure_time_increases_without_solutions(
    actor, lvm: SimulatedLVM, solve_field: SolveField
):
    solve_field.fail()

    await actor.invoke_mock_command(GUIDE)
    await wait_for(lambda: len(lvm.exposure_ends) >= 6)
    await run(actor, "stop")

    first = get_exposure_times(lvm)[0]
    assert get_exposure_times(lvm)[1] == pytest.approx(first * 1.5, abs=0.1)
    assert get_exposure_times(lvm)[-1] == 18


async def test_exposure_time_restored(actor, lvm: SimulatedLVM, sky: Sky):
    sky.cloudy = True

    command = await actor.invoke_mock_command(f"{GUIDE} -t 4")
    await wait_for(lambda: len(lvm.exposure_ends) >= 3)
    sky.cloudy = False
    await wait_for(lambda: "Exposure time restored to 4.0 s" in texts(command))
    n_exposures = len(get_exposure_times(lvm))
    await wait_for(lambda: len(get_exposure_times(lvm)) > n_exposures)
    await run(actor, "stop")

    assert get_exposure_times(lvm)[:3] == [4, 6, 9]
    assert get_exposure_times(lvm)[-1] == 4


async def test_status_after_unsolved_frame(actor, solve_field: SolveField):
    solve_field.fail()

    command = await actor.invoke_mock_command(f"{GUIDE} --sleep 1000")
    await wait_for(lambda: actor.status & GuiderStatus.WAITING)
    status = actor.status
    await run(actor, "stop")
    await command

    assert not status & GuiderStatus.PROCESSING


async def test_gaia_matching_falls_back_to_astrometrynet(
    actor, sky: Sky, solve_field: SolveField
):
    command = await start_loop(actor, n_corrections=2)
    n_calls = len(solve_field.calls)

    # Too far from the previous frame to match with a maximum separation of 5 pixels.
    sky.ra_error += 60
    await wait_for(lambda: len(solve_field.calls) >= n_calls + 2)
    await wait_for(lambda: actor.status & GuiderStatus.ACQUIRING)
    await run(actor, "stop")

    assert "insufficient number of Gaia matches" in texts(command)


async def test_correction_too_big(actor, sky: Sky, lvm: SimulatedLVM):
    actor.config["max_ax_correction"] = 10
    sky.ra_error = 20

    command = await run(actor, f"{GUIDE} --one")

    assert "Requested correction is too big. Not applying it." in texts(command)
    assert lvm.commands("pwi") == []
    assert values(command, "correction_applied")[0]["motax_applied"] == [0.0, 0.0]


async def test_offset_fails(actor, lvm: SimulatedLVM):
    lvm.failures["pwi offset"] = 1

    command = await run(actor, f"{GUIDE} --one")

    assert "Failed offsetting telescope sci." in texts(command)
    assert values(command, "correction_applied")[0]["motax_applied"] == [0.0, 0.0]

    header = fits.getheader(lvm.path / "lvm.sci.guider_00000001.fits", "GUIDERDATA")
    assert header["CORRAPPL"] is False


async def test_loop_continues_after_failure(actor, lvm: SimulatedLVM):
    lvm.failures["agcam expose"] = 4  # The exposure is retried three times.

    command = await start_loop(actor)
    await run(actor, "stop")

    assert "Failed guiding with error: Failed while exposing cameras" in texts(command)


@pytest.mark.parametrize("pa_error", [-0.5, -4])
async def test_acquire_in_rotation(actor, sky: Sky, lvm: SimulatedLVM, pa_error: float):
    actor.config["acquire_in_rot"] = True
    sky.ra_error, sky.pa_error = 20, pa_error

    await start_loop(actor, n_corrections=4)
    await run(actor, "stop")

    # The first iteration corrects everything at the same time.
    names = [name.split(".")[-1] for name, _ in lvm.sent]
    assert [name for name in names if name in ["km", "pwi"]][:2] == ["km", "pwi"]

    assert abs(sky.pa_error) < 0.012
    assert abs(sky.ra_error) < 0.5


async def test_acquire_in_rotation_negative(actor, sky: Sky, lvm: SimulatedLVM):
    actor.config["acquire_in_rot"] = True
    sky.ra_error, sky.pa_error = 20, 0.5

    command = await start_loop(actor, n_corrections=4)
    await run(actor, "stop")

    assert "Cannot apply negative rotator correction (-0.4" in texts(command)
    assert not any(name.endswith(".km") for name, _ in lvm.sent)

    # It does not prevent guiding.
    assert sky.pa_error == 0.5
    assert abs(sky.ra_error) < 0.5


@pytest.mark.parametrize("covered", ["east", "west"])
async def test_pa_one_camera_solved(actor, sky: Sky, covered: str):
    sky.covered = {covered}
    sky.pa_error = -0.5

    command = await run(actor, f"{GUIDE} --one")

    solutions = values(command, "camera_solution")
    assert {sol["camera"]: sol["solved"] for sol in solutions} == {
        camera: camera != covered for camera in ["east", "west"]
    }

    pointing = values(command, "measured_pointing")[0]
    assert pointing["pa"] == pytest.approx(179.5, abs=0.05)
    assert pointing["pa_offset"] == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("telescope", ["spec"])
async def test_single_camera(actor, sky: Sky):
    sky.ra_error, sky.dec_error = 20, -10

    command = await run(actor, f"{GUIDE} --one")

    offset = values(command, "measured_pointing")[0]["radec_offset"]
    assert len(values(command, "camera_solution")) == 1

    # With only one camera there is an error in the position of the full frame.
    assert numpy.hypot(*(numpy.array(offset) - [-20, 10])) < 1


async def test_field_pa(actor, sky: Sky):
    sky.pa_error = 10

    command = await run(actor, "guide 85 -50 10 --one")

    pointing = values(command, "measured_pointing")[0]
    assert pointing["pa"] == pytest.approx(190, abs=0.02)
    assert pointing["pa_offset"] == pytest.approx(0, abs=0.02)


@pytest.fixture()
def slow_updates(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Makes the updates of the database wait. Returns a list with what happened."""

    events: list[str] = []
    store = Cameras._store_frames
    update_fits = Guider.update_fits

    async def slow_store(self, command, files):
        await asyncio.sleep(SLOW_UPDATE)
        await store(self, command, files)
        events.append("stored")

    async def slow_update_fits(self, guider_solution):
        events.append(f"start {guider_solution.frameno}")
        await asyncio.sleep(SLOW_UPDATE)
        await update_fits(self, guider_solution)
        events.append(f"end {guider_solution.frameno}")

    monkeypatch.setattr(Cameras, "_store_frames", slow_store)
    monkeypatch.setattr(Guider, "update_fits", slow_update_fits)

    return events


async def test_updates_during_next_exposure(
    actor, lvm: SimulatedLVM, slow_updates: list[str]
):
    command = await start_loop(actor, n_corrections=3)

    # The updates do not delay the exposures: five seconds plus the stagger.
    assert numpy.diff(lvm.exposure_ends[:3]) == pytest.approx([6, 6], abs=0.01)

    # The updates of a frame are done in order, and before processing the next one.
    events = " ".join(slow_updates)
    assert events.startswith("stored start 1 end 1 stored start 2 end 2")

    await run(actor, "stop")
    await command


async def test_updates_do_not_accumulate(
    actor, lvm: SimulatedLVM, monkeypatch: pytest.MonkeyPatch
):
    guide_one, update_fits = Guider.guide_one, Guider.update_fits
    finished: list[int] = []
    n_finished: list[int] = []

    async def slow_update_fits(self, guider_solution):
        await asyncio.sleep(60)
        await update_fits(self, guider_solution)
        finished.append(guider_solution.frameno)

    async def count_finished(self, *args, **kwargs):
        n_finished.append(len(finished))
        return await guide_one(self, *args, **kwargs)

    monkeypatch.setattr(Guider, "update_fits", slow_update_fits)
    monkeypatch.setattr(Guider, "guide_one", count_finished)

    await start_loop(actor, n_corrections=3)
    await run(actor, "stop")

    # When an iteration starts only the updates of the previous one are pending.
    assert n_finished[:3] == [0, 0, 1]
    assert lvm.exposure_ends[2] - lvm.exposure_ends[1] >= 55


@pytest.mark.parametrize("options", ["", "--soft"])
async def test_stop_waits_for_updates(
    actor,
    lvm: SimulatedLVM,
    database: SimulatedDatabase,
    slow_updates: list[str],
    options: str,
):
    command = await start_loop(actor)

    stop = await run(actor, f"stop {options}")
    if not options:
        # The updates have finished when the stop command does.
        assert slow_updates[-1] == "end 1"
        assert actor.status == GuiderStatus.IDLE
    await command

    assert stop.status.did_succeed
    assert command.status.did_succeed
    assert actor.status == GuiderStatus.IDLE

    n_frames = len(values(command, "correction_applied"))
    assert slow_updates[-1] == f"end {n_frames}"
    assert (lvm.path / f"lvm.sci.guider_{n_frames:08d}.parquet").exists()

    frames = database.table("lvmopsdb.agcam_frame")
    assert sorted(frames["frameno"]) == sorted([*range(1, n_frames + 1)] * 2)
    assert all(frames["solved"])


async def test_stop_again_waits_for_updates(actor, slow_updates: list[str]):
    command = await start_loop(actor)

    first = await actor.invoke_mock_command("stop")
    await wait_for(lambda: actor.guide_task is None or actor.guide_task.done())
    assert "end 1" not in slow_updates

    # The guider is not idle, and cannot be started, until the files are updated.
    assert actor.status & GuiderStatus.NON_IDLE
    assert (await run(actor, GUIDE)).status.did_fail

    await run(actor, "stop")
    assert slow_updates[-1] == "end 1"

    await first
    await command


async def test_background_update_fails(
    actor, lvm: SimulatedLVM, monkeypatch: pytest.MonkeyPatch
):
    update_fits = Guider.update_fits

    async def fail_first(self, guider_solution):
        if guider_solution.frameno == 1:
            raise OSError("disk is full")
        await update_fits(self, guider_solution)

    monkeypatch.setattr(Guider, "update_fits", fail_first)

    command = await start_loop(actor)
    await wait_for(lambda: "Failed updating files: disk is full" in texts(command))
    assert actor.status & GuiderStatus.FAILED

    # The loop continues and the next frames are saved.
    await wait_for(lambda: len(values(command, "correction_applied")) >= 2)
    await run(actor, "stop")
    await command

    assert not (lvm.path / "lvm.sci.guider_00000001.fits").exists()
    assert (lvm.path / "lvm.sci.guider_00000002.fits").exists()


async def test_critical_error_waits_for_updates(
    actor, slow_updates: list[str], monkeypatch: pytest.MonkeyPatch
):
    guide_one = Guider.guide_one

    async def fail_second(self, *args, **kwargs):
        if self.n_iteration > 1:
            raise CriticalGuiderError("broken")
        return await guide_one(self, *args, **kwargs)

    monkeypatch.setattr(Guider, "guide_one", fail_second)

    command = await run(actor, GUIDE)

    assert command.status.did_fail
    assert slow_updates[-1] == "end 1"
    assert actor.status == GuiderStatus.IDLE | GuiderStatus.FAILED
