#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-27
# @Filename: test_focus.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import asyncio
import subprocess
import sys

from typing import TYPE_CHECKING, Any

import numpy
import polars
import pytest
from astropy.io import fits

from lvmguider.focus import Focuser


if TYPE_CHECKING:
    from .simulation import SimulatedLVM, Sky


@pytest.fixture()
def command(command: Any, config: Any) -> Any:
    config["focus"] = {"model": {"a": 0.1225, "b": 34.435}}
    return command


async def run(actor: Any, command_string: str):
    command = await actor.invoke_mock_command(command_string)
    await command

    return command


def values(command: Any, keyword: str) -> list[Any]:
    return [rep.message[keyword] for rep in command.replies if keyword in rep.message]


async def wait_for_plots():
    """Waits for the plots, which are created in the background."""

    current = asyncio.current_task()
    await asyncio.gather(*(task for task in asyncio.all_tasks() if task is not current))


def positions(lvm: SimulatedLVM) -> list[float]:
    """The positions to which the focuser was commanded."""

    return [float(cmd.split()[1]) for cmd in lvm.commands("foc") if "move" in cmd]


def create_data(
    focus: list[float], fwhm: list[float], n_sources: int = 5
) -> polars.DataFrame:
    """The sources from a focus sweep, with a small scatter in the FWHM."""

    scatter = numpy.linspace(-0.01, 0.01, n_sources) if n_sources > 1 else [0]
    return polars.DataFrame(
        [
            {"dt": dt, "fwhm": value + delta, "yrms": 0.1, "valid": 1}
            for dt, value in zip(focus, fwhm, strict=True)
            for delta in scatter
        ]
    )


@pytest.mark.parametrize("fit_method", ["binned-parabola", "spline", "parabola"])
async def test_focus(command: Any, lvm: SimulatedLVM, sky: Sky, fit_method: str):
    sky.best_focus = 35.12

    sources, fit = await Focuser("sci").focus(
        command, initial_guess=35, fit_method=fit_method, exposure_time=2
    )

    assert positions(lvm)[:7] == pytest.approx([34.4, 34.6, 34.8, 35, 35.2, 35.4, 35.6])
    assert fit["xmin"] == pytest.approx(35.12, abs=0.1)
    assert sky.focus == positions(lvm)[-1] == round(fit["xmin"], 2)
    assert sources["dt"].n_unique() == 7

    assert len(command.get("focus_point")) == 7
    best = command.get("best_focus")[0]
    assert best["focus"] == sky.focus
    assert best["initial_guess"] == 35
    assert best["bench_temperature"] == 10
    assert best["fit_method"] == fit_method

    reference = command.actor._reference_focus
    assert reference.focus == fit["xmin"]
    assert reference.temperature == 10
    assert "temperature=10.00" in str(reference)

    # The frames are marked as part of a sweep.
    file = lvm.path / "lvm.sci.agcam.east_00000001.fits"
    assert fits.getval(file, "ISFSWEEP", "PROC") is True

    await wait_for_plots()
    assert (lvm.path / "qa/focus/focus_sci_1_7.pdf").exists()


async def test_focus_uses_temperature(command: Any, lvm: SimulatedLVM, sky: Sky):
    lvm.temperature = 8
    sky.best_focus = 35.4

    await Focuser("sci").focus(command, steps=4, plot=False)

    # An even number of steps is rounded up. 0.1225 * 8 + 34.435 = 35.415
    sweep = positions(lvm)[:-1]
    assert len(sweep) == 5
    assert numpy.mean(sweep) == pytest.approx(35.415, abs=0.01)


@pytest.mark.parametrize("guess", [20])
async def test_focus_number_of_steps(command: Any, lvm: SimulatedLVM, guess: float):
    lvm.sky.best_focus = guess
    await Focuser("sci").focus(command, initial_guess=guess, plot=False)

    assert len(command.get("focus_point")) == 7


@pytest.mark.parametrize("fit_method", ["binned-parabola", "spline", "parabola"])
async def test_focus_outside_range(
    command: Any, lvm: SimulatedLVM, sky: Sky, fit_method: str
):
    sky.best_focus = 35.9

    await Focuser("sci").focus(
        command, initial_guess=35, fit_method=fit_method, plot=False
    )

    # Repeats the sweep with a step twice as large.
    assert "Best focus is outside the range of the focus sweep." in command.text(
        "warning"
    )
    assert positions(lvm)[7:14] == pytest.approx(numpy.arange(33.8, 36.3, 0.4))

    # The FWHM is not a parabola, so if the data is not symmetric around the best focus
    # the result of that fit is not accurate.
    tolerance = 0.05 if fit_method == "spline" else 0.5
    assert sky.focus == pytest.approx(35.9, abs=tolerance)


async def test_focus_bad_range(command: Any, lvm: SimulatedLVM):
    with pytest.raises(ValueError, match="Focus values out of range"):
        await Focuser("sci").focus(command, initial_guess=0.5)

    assert positions(lvm) == []


async def test_focus_cloudy(command: Any, lvm: SimulatedLVM, sky: Sky):
    sky.cloudy = True
    sky.focus = 34.92

    with pytest.raises(ValueError, match="Insufficient number of focus points"):
        await Focuser("sci").focus(command, initial_guess=35)

    # The focuser goes back to the position before the sweep.
    assert len(positions(lvm)) == 8
    assert sky.focus == 34.92
    assert "Moving the focuser back to 34.92 DT" in " ".join(command.text("warning"))


async def test_focus_exposure_fails(command: Any, lvm: SimulatedLVM, sky: Sky):
    sky.focus = 34.92
    lvm.failures["agcam expose"] = 4

    with pytest.raises(RuntimeError, match="Failed while exposing cameras"):
        await Focuser("sci").focus(command, initial_guess=35)

    assert positions(lvm) == pytest.approx([34.4, 34.92])


async def test_focus_repeated_sweep_fails(command: Any, lvm: SimulatedLVM, sky: Sky):
    """If the sweep is repeated, returns to the position before the first one."""

    sky.focus = 34.92
    sky.best_focus = 35.9

    focuser = Focuser("sci")
    fit_focus = focuser.fit_focus

    def fit_and_cover(*args: Any, **kwargs: Any):
        sky.cloudy = True
        return fit_focus(*args, **kwargs)

    focuser.fit_focus = fit_and_cover  # ty: ignore[invalid-assignment]

    with pytest.raises(ValueError, match="Insufficient number of focus points"):
        await focuser.focus(command, initial_guess=35, fit_method="parabola")

    # The second sweep has steps twice as large.
    assert positions(lvm)[7:10] == pytest.approx([33.8, 34.2, 34.6])
    assert positions(lvm).count(34.92) == 1
    assert sky.focus == 34.92


async def test_focus_repeated_sweep_out_of_range(
    command: Any, lvm: SimulatedLVM, sky: Sky
):
    sky.focus, sky.best_focus = 1.5, 1.9

    with pytest.raises(ValueError, match="Focus values out of range"):
        await Focuser("sci").focus(command, initial_guess=1, fit_method="parabola")

    assert len(positions(lvm)) == 8
    assert sky.focus == 1.5


async def test_focus_cancelled(
    command: Any, lvm: SimulatedLVM, sky: Sky, monkeypatch: pytest.MonkeyPatch
):
    sky.focus = 34.92

    async def expose(*args: Any, **kwargs: Any):
        raise asyncio.CancelledError()

    monkeypatch.setattr(command.actor.cameras, "expose", expose)

    with pytest.raises(asyncio.CancelledError):
        await Focuser("sci").focus(command, initial_guess=35)

    assert sky.focus == 34.92


async def test_focus_cannot_return(command: Any, lvm: SimulatedLVM, sky: Sky):
    """The original error is reported if the focuser cannot go back."""

    lvm.failures["foc moveAbsolute"] = 2

    with pytest.raises(RuntimeError, match="Failed reaching focus 34.400 DT"):
        await Focuser("sci").focus(command, initial_guess=35)

    assert "Failed moving the focuser back" in " ".join(command.text("warning"))


async def test_focus_unknown_position(command: Any, lvm: SimulatedLVM):
    """The sweep does not start if the current position cannot be read."""

    lvm.failures["foc getPosition"] = 1

    with pytest.raises(RuntimeError, match="Failed retrieving position"):
        await Focuser("sci").focus(command, initial_guess=35)

    assert positions(lvm) == []


async def test_focus_fails_after_sweep(command: Any, lvm: SimulatedLVM, sky: Sky):
    """The best focus is kept if there is an error after finding it."""

    sky.focus, sky.best_focus = 34, 35.12
    lvm.failures["telemetry status"] = 1

    with pytest.raises(RuntimeError, match="Failed retrieving temperature"):
        await Focuser("sci").focus(command, initial_guess=35)

    assert sky.focus == pytest.approx(35.12, abs=0.1)


async def test_focuser_errors(command: Any, lvm: SimulatedLVM):
    focuser = Focuser("sci")

    lvm.failures = {
        "foc moveAbsolute": 1,
        "foc getPosition": 1,
        "telemetry status": 1,
    }
    with pytest.raises(RuntimeError, match="Failed reaching focus"):
        await focuser.goto_focus_position(command, 30)
    with pytest.raises(RuntimeError, match="Failed retrieving position"):
        await focuser.get_focus_position(command)
    with pytest.raises(RuntimeError, match="Failed retrieving temperature"):
        await focuser.get_bench_temperature(command)

    lvm.at_limit = True
    with pytest.raises(RuntimeError, match="Hit a limit"):
        await focuser.goto_focus_position(command, 30)


async def test_get_from_temperature(command: Any):
    focuser = Focuser("sci")

    assert await focuser.get_from_temperature(command) == 35.66
    assert await focuser.get_from_temperature(command, 0, offset=1) == 35.44


FOCUS = [34.4, 34.6, 34.8, 35.0, 35.2, 35.4, 35.6]


@pytest.mark.parametrize("fit_method", ["binned-parabola", "spline", "parabola"])
def test_fit_focus(fit_method: str):
    fwhm = [2 * (focus - 35.1) ** 2 + 1.2 for focus in FOCUS]
    fit = Focuser("sci").fit_focus(create_data(FOCUS, fwhm), fit_method)

    assert fit["xmin"] == pytest.approx(35.1, abs=0.03)
    assert fit["ymin"] == pytest.approx(1.2, abs=0.03)
    assert fit["R2"] > 0.99
    assert fit["in_range"]


@pytest.mark.parametrize("best", [34.0, 36.0])
@pytest.mark.parametrize("fit_method", ["binned-parabola", "spline", "parabola"])
def test_fit_focus_out_of_range(fit_method: str, best: float):
    fwhm = [2 * (focus - best) ** 2 + 1.2 for focus in FOCUS]
    fit = Focuser("sci").fit_focus(create_data(FOCUS, fwhm), fit_method)

    assert not fit["in_range"]


def test_fit_focus_bad_method():
    with pytest.raises(ValueError):
        Focuser("sci").fit_focus(create_data(FOCUS, FOCUS), "other")


def test_fit_focus_inverted_parabola():
    fwhm = [5 - 2 * (focus - 35.1) ** 2 for focus in FOCUS]

    with pytest.raises(ValueError):
        Focuser("sci").fit_focus(create_data(FOCUS, fwhm), "parabola")


def test_fit_focus_binned_parabola_uses_percentile():
    """The fit uses the 25th percentile of the FWHM at each focus position."""

    fwhm = [2 * (focus - 35.1) ** 2 + 1.2 for focus in FOCUS]
    data = polars.concat(
        [
            create_data(FOCUS, fwhm, n_sources=8),
            create_data(FOCUS[-1:], [30.0], n_sources=1),  # An outlier
        ]
    )

    fit = Focuser("sci").fit_focus(data, "binned-parabola")

    assert fit["xmin"] == pytest.approx(35.1, abs=0.03)
    assert fit["ymin"] == pytest.approx(1.2, abs=0.03)


@pytest.mark.parametrize("best, end", [(34.0, FOCUS[0]), (36.0, FOCUS[-1])])
@pytest.mark.parametrize("curvature", [2, -0.5])
def test_fit_focus_binned_parabola_does_not_extrapolate(
    best: float, end: float, curvature: float
):
    """The focuser may move to this position, so it cannot be out of the sweep."""

    if curvature > 0:
        fwhm = [curvature * (focus - best) ** 2 + 1.2 for focus in FOCUS]
    else:  # One side of a curve without a minimum, lowest towards the best focus.
        peak = 70 - best
        fwhm = [curvature * (focus - peak) ** 2 + 5 for focus in FOCUS]

    fit = Focuser("sci").fit_focus(create_data(FOCUS, fwhm), "binned-parabola")

    assert fit["xmin"] == pytest.approx(end)
    assert not fit["in_range"]


def test_fit_focus_binned_parabola_two_points():
    with pytest.raises(ValueError, match="Insufficient number of focus points"):
        Focuser("sci").fit_focus(create_data([35, 35.2], [1.5, 1.2]), "binned-parabola")


@pytest.mark.parametrize("fit_method", ["binned-parabola", "spline"])
def test_fit_focus_three_points(fit_method: str):
    data = create_data([34.8, 35, 35.2], [1.5, 1.2, 1.5])
    fit = Focuser("sci").fit_focus(data, fit_method)

    assert fit["xmin"] == pytest.approx(35, abs=0.05)


@pytest.mark.parametrize("fit_method", ["binned-parabola", "spline"])
def test_fit_focus_one_star(fit_method: str):
    fwhm = [2 * (focus - 35.1) ** 2 + 1.2 for focus in FOCUS]
    data = create_data(FOCUS, fwhm, n_sources=1)
    fit = Focuser("sci").fit_focus(data, fit_method)

    assert fit["xmin"] == pytest.approx(35.1, abs=0.05)


@pytest.mark.parametrize("fit_method", ["binned-parabola", "spline"])
def test_fit_focus_one_star_last_point(fit_method: str):
    """The points with a single star do not have a standard deviation."""

    fwhm = [2 * (focus - 35.1) ** 2 + 1.2 for focus in FOCUS]
    data = create_data(FOCUS, fwhm)
    last = data.filter(polars.col("dt") == FOCUS[-1]).head(1)
    data = polars.concat([data.filter(polars.col("dt") < FOCUS[-1]), last])

    fit = Focuser("sci").fit_focus(data, fit_method)

    assert fit["xmin"] == pytest.approx(35.1, abs=0.05)
    assert fit["R2"] > 0.99


async def test_reprocess(command: Any, lvm: SimulatedLVM):
    focuser = Focuser("sci")
    await focuser.focus(command, initial_guess=35, steps=5, plot=False)

    files = sorted(lvm.path.glob("lvm.sci.agcam.*.fits"))
    focuser.reprocess(files, plot_dir="qa/reprocessed")

    assert (lvm.path / "qa/reprocessed/focus_sci_1_5.pdf").exists()


@pytest.mark.parametrize(
    "module",
    [
        "lvmguider.actor.actor",
        "lvmguider.cameras",
        "lvmguider.coadd",
        "lvmguider.guider",
        "lvmguider.focus",
    ],
)
def test_import(module: str):
    process = subprocess.run([sys.executable, "-c", f"import {module}"], check=False)

    assert process.returncode == 0


async def test_focus_command(actor, lvm: SimulatedLVM, sky: Sky):
    sky.best_focus = 35.1

    command = await run(actor, "focus --guess 35 --step-size 0.3 --steps 5 -t 2")

    assert command.status.did_succeed
    assert positions(lvm)[:5] == pytest.approx([34.4, 34.7, 35, 35.3, 35.6])
    assert values(command, "best_focus")[0]["focus"] == pytest.approx(35.1, abs=0.1)
    assert values(command, "best_focus")[0]["fit_method"] == "binned-parabola"
    await wait_for_plots()


async def test_focus_command_fit_method(actor, lvm: SimulatedLVM, sky: Sky):
    """The default method is in the configuration, but the option has priority."""

    actor.config["focus"]["fit_method"] = "spline"

    command = await run(actor, "focus --guess 35 -t 2")
    assert values(command, "best_focus")[0]["fit_method"] == "spline"

    command = await run(actor, "focus --guess 35 -t 2 --fit-method parabola")
    assert values(command, "best_focus")[0]["fit_method"] == "parabola"

    await wait_for_plots()


async def test_focus_command_bad_config(actor, lvm: SimulatedLVM):
    actor.config["focus"]["fit_method"] = "other"

    command = await run(actor, "focus --guess 35")

    assert command.status.did_fail
    assert positions(lvm) == []


async def test_focus_command_fails(actor, lvm: SimulatedLVM):
    lvm.at_limit = True

    command = await run(actor, "focus")

    assert command.status.did_fail


async def test_adjust_focus(actor, lvm: SimulatedLVM, sky: Sky):
    command = await run(actor, "adjust-focus 34.5")
    assert command.status.did_succeed
    assert sky.focus == 34.5
    assert actor._reference_focus is None

    await run(actor, "adjust-focus --relative -- -0.2")
    assert sky.focus == pytest.approx(34.3)

    # Without a value it uses the temperature, and it becomes the reference.
    await run(actor, "adjust-focus --relative")
    assert sky.focus == 35.66
    assert actor._reference_focus.focus == 35.66
    assert actor._reference_focus.temperature == 10

    # Now it is relative to the change in temperature: 2 * 0.1225
    lvm.temperature = 12
    await run(actor, "adjust-focus")
    assert sky.focus == pytest.approx(35.66 + 0.245, abs=0.001)

    n_moves = len(positions(lvm))
    command = await run(actor, "adjust-focus")
    assert command.status.did_succeed
    assert len(positions(lvm)) == n_moves


async def test_adjust_focus_reference(actor, lvm: SimulatedLVM, sky: Sky):
    await run(actor, "adjust-focus 34.5 --reference")
    assert actor._reference_focus.focus == 34.5

    lvm.temperature = 11
    await run(actor, "adjust-focus")
    assert sky.focus == pytest.approx(34.5 + 0.1225, abs=0.001)


async def test_adjust_focus_message(actor, lvm: SimulatedLVM):
    await run(actor, "adjust-focus --reference 35")

    lvm.temperature = 12
    command = await run(actor, "adjust-focus")

    assert any("Reference temperature: 10.00" in txt for txt in values(command, "text"))


async def test_adjust_focus_fails(actor, lvm: SimulatedLVM):
    lvm.failures["foc moveAbsolute"] = 1

    command = await run(actor, "adjust-focus 35")

    assert command.status.did_fail


async def test_focus_info(actor, sky: Sky, lvm: SimulatedLVM):
    command = await run(actor, "focus-info")
    assert values(command, "reference_focus")[0]["focus"] is None
    assert values(command, "current_focus")[0]["delta_temperature"] is None

    await run(actor, "adjust-focus 34.5 --reference")
    lvm.temperature = 12

    command = await run(actor, "focus-info")
    reference = values(command, "reference_focus")[0]
    assert reference["focus"] == 34.5
    assert reference["timestamp"].startswith("2026-01-15T03:00")

    current = values(command, "current_focus")[0]
    assert current["focus"] == 34.5
    assert current["temperature"] == 12
    assert current["delta_temperature"] == 2
