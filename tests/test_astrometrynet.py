#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-27
# @Filename: test_astrometrynet.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import pathlib
import subprocess

from typing import Any

import polars
import pytest
from astropy.table import Table

from lvmguider.astrometrynet import (
    AstrometryNet,
    AstrometrySolution,
    astrometrynet_quick,
)

from .markers import bug
from .simulation import SolveField, tan_wcs


@pytest.fixture()
def regions() -> polars.DataFrame:
    return polars.DataFrame({"x": [10.0, 20.0, 30.0], "y": [5.0, 50.0, 40.0]})


@pytest.fixture()
def index_path(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "5200"
    path.mkdir()
    for name in ["index-5204-00.fits", "index-5204-01.fits", "index-5205-00.fits"]:
        (path / name).touch()

    return path


def quick(
    index_path: pathlib.Path, regions: polars.DataFrame, **kwargs
) -> AstrometrySolution:
    return astrometrynet_quick({5200: str(index_path)}, regions, 85, -50, 1, **kwargs)


def test_command(solve_field: SolveField):
    astrometry = AstrometryNet(width=100, no_plots=True, radius=2, cpulimit=10)

    process, elapsed = astrometry.run_sync(["a.xyls"], ra=85, dec=-50)

    assert process.returncode == 0
    assert elapsed >= 0
    assert len(solve_field.calls) == 1
    assert solve_field.calls[0] == (
        "--width 100 --no-plots --ra 85 --dec -50 --radius 2 --overwrite "
        "--no-tweak --tweak-order 0 --cpulimit 10 a.xyls"
    )


@pytest.mark.parametrize("shell", [True, False])
async def test_run_async(solve_field: SolveField, tmp_path: pathlib.Path, shell: bool):
    stdout, stderr = tmp_path / "stdout", tmp_path / "stderr"
    solve_field.fail()

    process, _ = await AstrometryNet().run_async(
        pathlib.Path("a.xyls"), shell=shell, stdout=stdout, stderr=stderr
    )

    assert process.returncode == 0
    assert stdout.read_text().splitlines()[0].endswith("a.xyls")
    assert stderr.read_text() == "Did not solve\n"


def test_run_sync_without_shell(solve_field: SolveField, tmp_path: pathlib.Path):
    stdout = tmp_path / "stdout"
    AstrometryNet().run_sync(tmp_path / "a b.xyls", shell=False, stdout=stdout)

    assert stdout.read_text().splitlines()[1] == "Field solved"


def test_command_not_found(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    with pytest.raises(subprocess.CalledProcessError):
        AstrometryNet()


def test_quick(
    index_path: pathlib.Path, regions: polars.DataFrame, tmp_path: pathlib.Path
):
    root = tmp_path / "astrometry" / "test"
    SolveField.save_solution(tmp_path, "test", tan_wcs(85, -50, 30, (800, 550)))

    solution = quick(index_path, regions, output_root=str(root), scales={5200: [4]})

    assert solution.solved
    assert "solved=True" in repr(solution)
    assert "Field solved" in solution.stdout
    assert solution.stars is None

    coords: Any = solution.pixel_to_world(798.5, 548.5)
    assert (coords.ra.deg, coords.dec.deg) == pytest.approx((85, -50), abs=1e-6)

    backend = root.with_suffix(".cfg").read_text().splitlines()
    assert backend[:3] == ["inparallel", "cpulimit 30", f"add_path {index_path}"]
    assert sorted(backend[3:]) == [
        "index index-5204-00.fits",
        "index index-5204-01.fits",
    ]

    # The input is the table of regions, with the same flux for all of them.
    table = Table.read(root.with_suffix(".xyls"))
    assert list(table["x"]) == [10, 20, 30]
    assert list(table["flux"]) == [1, 1, 1]


def test_quick_all_scales(
    index_path: pathlib.Path, regions: polars.DataFrame, tmp_path: pathlib.Path
):
    root = tmp_path / "astrometry" / "test"
    solution = quick(index_path, regions, output_root=str(root))

    assert not solution.solved
    assert root.with_suffix(".cfg").read_text().count("index index-") == 3


def test_quick_missing_scale(
    index_path: pathlib.Path, regions: polars.DataFrame, solve_field: SolveField
):
    with pytest.warns(UserWarning, match="No indices found for scale 5206"):
        quick(index_path, regions, scales={5200: [6]})


def test_quick_removes_previous_solution(
    index_path: pathlib.Path, regions: polars.DataFrame, tmp_path: pathlib.Path
):
    root = tmp_path / "astrometry" / "test"
    root.parent.mkdir()
    root.with_suffix(".wcs").write_text("Old solution")

    assert not quick(index_path, regions, output_root=str(root)).solved


def test_quick_raises(
    index_path: pathlib.Path, regions: polars.DataFrame, solve_field: SolveField
):
    solve_field.fail()

    with pytest.raises(RuntimeError, match="Did not solve"):
        quick(index_path, regions, raise_on_unsolved=True)


@bug("the output of astrometry.net is not returned if the field is not solved")
def test_quick_unsolved_output(
    index_path: pathlib.Path, regions: polars.DataFrame, solve_field: SolveField
):
    solve_field.fail()

    assert "Did not solve" in quick(index_path, regions).stderr


def test_unsolved_solution(regions: polars.DataFrame):
    solution = AstrometrySolution(None, regions, "", "")

    assert not solution.solved
    for attribute in ["transformation_matrix", "rotation", "pixel_scale"]:
        with pytest.raises(RuntimeError, match="No solution found"):
            getattr(solution, attribute)
    with pytest.raises(RuntimeError, match="No solution found"):
        solution.pixel_to_world(1, 1)


@pytest.mark.parametrize(
    "angle",
    [0, pytest.param(60, marks=bug("the pixel scale depends on the rotation"))],
)
def test_pixel_scale(regions: polars.DataFrame, angle: float):
    wcs = tan_wcs(85, -50, angle, (800, 550))
    solution = AstrometrySolution(wcs, regions, "", "")

    assert solution.pixel_scale == pytest.approx(1.009)
