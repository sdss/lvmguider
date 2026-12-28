#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-27
# @Filename: test_dataclasses.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import pathlib

from typing import TYPE_CHECKING, Any

import numpy
import pandas
import pytest
from astropy.io import fits

from lvmguider.dataclasses import (
    CameraSolution,
    CoAdd_CameraSolution,
    GlobalSolution,
    GuiderSolution,
)
from lvmguider.guider import Guider

from .markers import bug
from .simulation import tan_wcs


if TYPE_CHECKING:
    from .simulation import SimulatedLVM, Sky


GUIDER_FILE = "lvm.sci.guider_00000001.fits"
EAST_FILE = "lvm.sci.agcam.east_00000001.fits"


@pytest.fixture()
async def guided(command: Any, sky: Sky, lvm: SimulatedLVM) -> GuiderSolution:
    """The solution from one iteration of the guider. The files are on disk."""

    sky.ra_error, sky.dec_error = 20, -10

    guider = Guider(command, sky.field)
    guider.revert_to_acquisition()
    await guider.guide_one()

    assert guider.last is not None
    return guider.last


def sources(**kwargs) -> pandas.DataFrame:
    data = {"fwhm": [2.0, 3.0, 4.0], "valid": [1, 1, 1], "zp": [-23.0, -23.2, -23.1]}
    return pandas.DataFrame({**data, **kwargs})


def coadd_solution(**kwargs) -> CoAdd_CameraSolution:
    options: dict[str, Any] = {
        "frameno": -1,
        "camera": "east",
        "telescope": "sci",
        "sources": sources(),
    }
    options.update(kwargs)

    return CoAdd_CameraSolution(**options)


async def test_open_camera(guided: GuiderSolution, lvm: SimulatedLVM):
    solution = CameraSolution.open(lvm.path / EAST_FILE)
    expected = guided["east"]

    assert solution.solved and solution.matched
    assert (solution.telescope, solution.camera, solution.frameno) == ("sci", "east", 1)
    assert solution.wcs_mode == "astrometrynet"
    assert solution.pa == pytest.approx(expected.pa, abs=1e-6)
    assert solution.pointing == pytest.approx(expected.pointing, abs=1e-7)
    assert solution.fwhm == pytest.approx(expected.fwhm)
    assert solution.zero_point == pytest.approx(expected.zero_point)
    assert solution.ref_frame is None
    assert not solution.is_focus_sweep


async def test_open_guider(guided: GuiderSolution, lvm: SimulatedLVM):
    solution = GuiderSolution.open(lvm.path / GUIDER_FILE)

    assert solution.solved
    assert solution.all_cameras_solved()
    assert solution.n_cameras_solved == 2
    assert solution.cameras == ["east", "west"]
    assert solution.guide_pixel.tolist() == [2500, 1000]
    assert solution.pointing == pytest.approx(guided.pointing, abs=1e-7)
    assert solution.pixel_pointing == pytest.approx(guided.pointing, abs=1e-7)
    assert solution.pa == pytest.approx(guided.pa, abs=1e-6)
    assert solution.separation == pytest.approx(guided.separation, abs=2e-3)
    assert solution.correction == pytest.approx(guided.correction, abs=2e-3)
    assert solution.correction_applied is True

    with pytest.raises(KeyError):
        solution["north"]


@bug("the field and the guide mode are not read from the file")
async def test_open_guider_field(guided: GuiderSolution, lvm: SimulatedLVM):
    solution = GuiderSolution.open(lvm.path / GUIDER_FILE)

    assert (solution.ra_field, solution.dec_field, solution.pa_field) == (85, -50, 0)
    assert solution.guide_mode == "acquisition"


@bug("offsets that are exactly zero are read as NaN")
async def test_open_guider_zero_offset(guided: GuiderSolution, lvm: SimulatedLVM):
    fits.setval(lvm.path / GUIDER_FILE, "OFFDEMEA", value=0.0, extname="GUIDERDATA")

    assert GuiderSolution.open(lvm.path / GUIDER_FILE).dec_off == 0


@bug("the time to solve is not written to the lvm.agcam files")
async def test_open_guider_solve_time(guided: GuiderSolution, lvm: SimulatedLVM):
    assert guided.solve_time is not None

    solution = GuiderSolution.open(lvm.path / GUIDER_FILE)
    assert solution.solve_time == pytest.approx(guided.solve_time)


@bug("the mode in the file is the one after the frame, not the one used to solve it")
async def test_guide_mode_in_file(command: Any, lvm: SimulatedLVM):
    guider = Guider(command, (85, -50, 0))
    guider.revert_to_acquisition()
    await guider.guide_one()

    assert command.get("measured_pointing")[0]["mode"] == "acquisition"
    assert fits.getval(lvm.path / GUIDER_FILE, "GUIDMODE", "GUIDERDATA") == (
        "acquisition"
    )


async def test_open_guider_old_files(
    guided: GuiderSolution, lvm: SimulatedLVM, logs: list[str]
):
    file = lvm.path / GUIDER_FILE

    with fits.open(file, mode="update") as hdul:
        header = hdul["GUIDERDATA"].header
        header.rename_keyword("XFFPIX", "XMFPIX")
        header.rename_keyword("ZFFPIX", "ZMFPIX")
    assert GuiderSolution.open(file).guide_pixel.tolist() == [2500, 1000]

    fits.delval(file, "XMFPIX", extname="GUIDERDATA")
    assert list(GuiderSolution.open(file).guide_pixel) == [2500, 1000]
    assert "Missing pixel information" in logs[-1]


@pytest.mark.parametrize("version,error", [("0.3.0", "unsupported"), (None, "found")])
async def test_open_unsupported(
    guided: GuiderSolution, lvm: SimulatedLVM, version: str | None, error: str
):
    for cls, name, ext in [
        (GuiderSolution, GUIDER_FILE, "GUIDERDATA"),
        (CameraSolution, EAST_FILE, "PROC"),
    ]:
        if version is None:
            fits.delval(lvm.path / name, "GUIDERV", extname=ext)
        else:
            fits.setval(lvm.path / name, "GUIDERV", value=version, extname=ext)

        with pytest.raises(ValueError, match=error):
            cls.open(lvm.path / name)


def test_open_camera_no_proc(tmp_path: pathlib.Path):
    file = tmp_path / EAST_FILE
    fits.PrimaryHDU().writeto(file)

    with pytest.raises(ValueError, match="PROC"):
        CameraSolution.open(file)


async def test_open_camera_bad_wcs(
    guided: GuiderSolution, lvm: SimulatedLVM, logs: list[str]
):
    fits.setval(lvm.path / EAST_FILE, "CTYPE1", value="", extname="PROC")
    fits.setval(lvm.path / EAST_FILE, "CTYPE2", value="", extname="PROC")

    assert CameraSolution.open(lvm.path / EAST_FILE).wcs is None
    assert "Invalid WCS found" in logs[-1]


async def test_to_framedata(guided: GuiderSolution, lvm: SimulatedLVM):
    solution = CameraSolution.open(lvm.path / EAST_FILE)
    frame = solution.to_framedata()

    assert frame.sources is solution.sources
    assert frame.data is not None and frame.data.shape == (1100, 1600)

    row = frame.to_dataframe().iloc[0]
    assert (row.frameno, row.mjd, row.camera) == (1, 61055, "east")
    assert row.date_obs.startswith("2026-01-15T03:00")
    assert (row.exptime, row.focusdt, row.bentempi, row.bentempo) == (5, 35, 10, 8)
    assert row.airmass == pytest.approx(1.07)
    assert row.solved and not row.stacked and not row.is_focus_sweep


def test_unsolved():
    solution = CameraSolution(
        frameno=1, camera="east", telescope="sci", path=pathlib.Path("a.fits")
    )

    assert not solution.solved
    assert solution.sources is not None and len(solution.sources) == 0
    assert numpy.isnan([solution.pa, solution.fwhm, solution.zero_point]).all()
    assert numpy.isnan(solution.pointing).all()
    assert not solution.is_focus_sweep

    frame = solution.to_framedata()
    assert frame.data is None
    assert numpy.isnan(frame.exptime)


def test_statistics():
    solution = coadd_solution(sources=sources(valid=[1, 1, 0]))

    # The first quartile of the valid sources, and the median of all of them.
    assert solution.fwhm == pytest.approx(2.25)
    assert solution.zero_point == pytest.approx(-23.1)


@pytest.mark.parametrize(
    "zero_point,expected", [(-23.0, False), (-21.8, False), (-21.7, True), (None, True)]
)
def test_transparency_warning(zero_point: float | None, expected: bool):
    # The nominal value is -23.25 and the warning is raised 1.5 magnitudes above it.
    solution = coadd_solution(sources=sources(zp=[zero_point or numpy.nan] * 3))

    assert solution.transp_warning() is expected


def test_fwhm_warning():
    assert not coadd_solution().fwhm_warning()
    assert not coadd_solution(sources=sources(fwhm=numpy.nan)).fwhm_warning()


@bug("the FWHM of the co-add is compared with itself, so the warning is never raised")
async def test_fwhm_warning_raised(guided: GuiderSolution, lvm: SimulatedLVM):
    frames = [CameraSolution.open(lvm.path / EAST_FILE).to_framedata()]
    solution = coadd_solution(frames=frames, sources=sources(fwhm=[20.0] * 3))

    assert solution.fwhm_warning()


@bug("checks the zero point instead of the FWHM")
def test_fwhm_warning_no_zero_point():
    assert not coadd_solution(sources=sources(zp=numpy.nan)).fwhm_warning()


async def test_global_solution(guided: GuiderSolution, lvm: SimulatedLVM):
    solutions = []
    for camera in ["west", "east"]:
        file = lvm.path / EAST_FILE.replace("east", camera)
        frames = [CameraSolution.open(file).to_framedata()]
        solutions.append(coadd_solution(camera=camera, frames=frames))

    solution = GlobalSolution(
        telescope="sci",
        coadd_solutions=solutions,
        guider_solutions=[guided],
        wcs=tan_wcs(85, -50, 180, (2500, 1000)),
    )

    assert solution.n_cameras_solved == 0
    assert len(solution.sources) == 6
    assert solution.pointing == pytest.approx([85, -50])
    assert solution.airmass() == pytest.approx(1.07)
    assert solutions[0].airmass() == pytest.approx(1.07)
    assert solution.frame_data().camera.tolist() == ["east", "west"]

    row = solution.guider_data().iloc[0]
    assert (row.frameno, row.telescope, row.mjd) == (1, "sci", 61055)
    assert (row.ra_field, row.dec_field, row.pa_field) == (85, -50, 0)
    assert row.guide_mode == "acquisition"
    assert row.ra_off == pytest.approx(-20, abs=0.05)
    assert row.applied

    solution.wcs = None
    assert numpy.isnan(solution.pointing).all()


def test_frame_data_empty():
    assert len(coadd_solution().frame_data()) == 0


@bug("fails if a guider solution does not have cameras")
def test_guider_data_without_cameras():
    guider = GuiderSolution(
        frameno=1, telescope="sci", solutions=[], guide_pixel=numpy.array([1, 1])
    )
    solution = GlobalSolution(
        telescope="sci", coadd_solutions=[coadd_solution()], guider_solutions=[guider]
    )

    assert len(solution.guider_data()) == 1
