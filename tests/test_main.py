#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-27
# @Filename: test_main.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests of the command line interface and of the creation of the actor."""

from __future__ import annotations

import pathlib

from typing import TYPE_CHECKING

import pytest
import yaml
from click.testing import CliRunner

import lvmguider
from lvmguider.__main__ import lvmguider as cli
from lvmguider.actor.actor import LVMGuiderActor
from lvmguider.coadd import MULTIPROCESS_NCORES
from lvmguider.maskbits import GuiderStatus

from .conftest import ACTOR_CONFIG


if TYPE_CHECKING:
    from typing import Any


@pytest.fixture()
def started(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Prevents the actor from connecting. Returns the actors that were started."""

    actors: list[Any] = []

    async def start(self):
        actors.append(self)

    async def run_forever(self):
        pass

    monkeypatch.setattr(LVMGuiderActor, "start", start)
    monkeypatch.setattr(LVMGuiderActor, "run_forever", run_forever)

    return actors


def test_version():
    result = CliRunner().invoke(cli, ["--version"])

    assert result.exit_code == 0
    assert result.output.strip() == lvmguider.__version__


def test_actor(started: list[Any], tmp_path: pathlib.Path):
    config_file = tmp_path / "config.yml"
    config = {**ACTOR_CONFIG, "telescope": "skye", "guide_tolerance": 7}
    config_file.write_text(str(yaml.dump(config)))

    result = CliRunner().invoke(
        cli, ["-c", str(config_file), "actor", "start", "--debug"]
    )

    assert result.exit_code == 0, result.output
    assert started[0].telescope == "skye"
    assert started[0].status == GuiderStatus.IDLE

    # The configuration is merged with the default one, also in the package.
    assert started[0].config["guide_tolerance"] == 7
    assert lvmguider.config["guide_tolerance"] == 7
    assert lvmguider.config["pa_tolerance"] == 0.012


def test_actor_environment_variable(started: list[Any], tmp_path: pathlib.Path):
    """The Docker image does not use the option."""

    config_file = tmp_path / "config.yml"
    config_file.write_text(str(yaml.dump({**ACTOR_CONFIG, "telescope": "skye"})))

    result = CliRunner().invoke(
        cli,
        ["actor", "start", "--debug"],
        auto_envvar_prefix="LVMGUIDER",
        env={"LVMGUIDER_CONFIG_FILE": str(config_file)},
    )

    assert result.exit_code == 0, result.output
    assert started[0].telescope == "skye"


def test_actor_without_configuration(started: list[Any]):
    result = CliRunner().invoke(cli, ["actor", "start", "--debug"])

    assert result.exit_code != 0
    assert "A configuration file is required" in result.output
    assert len(started) == 0


def test_coadds_watch(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    watched: list[str] = []
    monkeypatch.setattr("lvmguider.__main__.watch_for_files", watched.append)
    monkeypatch.setitem(MULTIPROCESS_NCORES, "telescopes", 1)

    args = ["coadds-watch", "--root", str(tmp_path), "--n-cores", "3"]
    result = CliRunner().invoke(cli, args)

    assert result.exit_code == 0
    assert watched == [str(tmp_path)]
    assert MULTIPROCESS_NCORES["telescopes"] == 3


def test_actor_needs_configuration():
    with pytest.raises(RuntimeError, match="must be initialised"):
        LVMGuiderActor("lvm.sci.guider")

    with pytest.raises(RuntimeError, match="does not have an actor section"):
        LVMGuiderActor("lvm.sci.guider", config={"telescope": "sci"})


def test_status_names():
    status = GuiderStatus.GUIDING | GuiderStatus.EXPOSING

    assert status.get_names() == ["GUIDING", "EXPOSING"]
    assert repr(status) == "GUIDING | EXPOSING"

    # lvmgort depends on these values.
    assert {bit.name: bit.value for bit in GuiderStatus} == {
        "IDLE": 1,
        "ACQUIRING": 2,
        "GUIDING": 4,
        "EXPOSING": 8,
        "PROCESSING": 16,
        "CORRECTING": 32,
        "STOPPING": 64,
        "FAILED": 128,
        "WAITING": 256,
        "DRIFTING": 512,
    }
    assert not GuiderStatus.NON_IDLE & (GuiderStatus.IDLE | GuiderStatus.FAILED)
