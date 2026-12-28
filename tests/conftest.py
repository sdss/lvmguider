#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2023-01-17
# @Filename: conftest.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import copy
import pathlib
import shutil
import socket

from typing import TYPE_CHECKING, Any

import astropy.utils.iers
import matplotlib.pyplot as plt
import pandas
import psycopg2
import pytest
from astropy.io import fits

from clu.testing import setup_test_actor

from lvmguider import config as lvmguider_config
from lvmguider import log
from lvmguider.actor.actor import LVMGuiderActor

from .simulation import (
    SJD,
    Clock,
    FakeCommand,
    SimulatedDatabase,
    SimulatedLoop,
    SimulatedLVM,
    Sky,
    SolveField,
    create_exposure,
    patch_data_path,
    patch_database,
    patch_solve_field,
    patch_time,
)


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Generator


DEFAULT_CONFIG = copy.deepcopy(lvmguider_config.to_dict())

ACTOR_CONFIG: dict[str, Any] = {
    "telescope": "sci",
    "has_kmirror": True,
    "focus": {
        "model": {
            "a": 0.1225,
            "b": 34.435,
        }
    },
    "actor": {
        "name": "lvm.sci.guider",
        "host": "localhost",
        "port": 5672,
    },
}


def pytest_asyncio_loop_factories(config: pytest.Config, item: pytest.Item):
    """Runs all the tests in an event loop with simulated time."""

    return {"simulated": SimulatedLoop}


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch):
    """Prevents any connection to other computers or to a real database."""

    socket_connect = socket.socket.connect

    def connect(self, address):
        # Local sockets are used by multiprocessing to start processes.
        if self.family == socket.AF_UNIX:
            return socket_connect(self, address)
        raise RuntimeError(f"A test tried to connect to {address!r}.")

    def connect_database(*args, **kwargs):
        raise psycopg2.OperationalError("A test tried to connect to PostgreSQL.")

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(psycopg2, "connect", connect_database)
    monkeypatch.setattr(astropy.utils.iers.conf, "auto_download", False)


@pytest.fixture(autouse=True)
def config() -> Generator[Any]:
    """The package configuration, which can be modified by the test."""

    lvmguider_config.clear()
    lvmguider_config.update(copy.deepcopy(DEFAULT_CONFIG))
    lvmguider_config["telescope"] = "sci"

    yield lvmguider_config

    lvmguider_config.clear()
    lvmguider_config.update(copy.deepcopy(DEFAULT_CONFIG))


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    """The simulated time."""

    clock = Clock()

    patch_time(monkeypatch, clock)

    return clock


@pytest.fixture(autouse=True)
def data_path(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """The directory that replaces ``/data``."""

    path = tmp_path / "data"
    path.mkdir()

    patch_data_path(monkeypatch, path)

    return path


@pytest.fixture(autouse=True)
def close_figures() -> Generator[None]:
    """Closes the figures that the test left open."""

    yield
    plt.close("all")


@pytest.fixture()
def telescope() -> str:
    """The telescope to simulate. Can be parametrised."""

    return "sci"


@pytest.fixture()
def sky(telescope: str) -> Sky:
    """The simulated sky and telescope."""

    return Sky(telescope)


@pytest.fixture()
def lvm(sky: Sky, data_path: pathlib.Path, clock: Clock) -> SimulatedLVM:
    """The simulated actors."""

    return SimulatedLVM(sky, data_path, clock)


@pytest.fixture(autouse=True)
def solve_field(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> SolveField:
    """The simulated astrometry.net."""

    return patch_solve_field(monkeypatch, tmp_path / "bin")


@pytest.fixture()
def database(
    sky: Sky, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> SimulatedDatabase:
    """The simulated database."""

    return patch_database(monkeypatch, tmp_path / "database", sky.stars)


@pytest.fixture()
def command(telescope: str, lvm: SimulatedLVM, database: SimulatedDatabase) -> Any:
    """A command to use without an actor. It keeps the messages that it receives."""

    return FakeCommand(telescope, lvm)


@pytest.fixture()
async def actor(
    telescope: str,
    lvm: SimulatedLVM,
    database: SimulatedDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncGenerator[Any]:
    """A guider actor connected to the simulation."""

    actor_config = copy.deepcopy(ACTOR_CONFIG)
    actor_config["telescope"] = telescope
    actor_config["actor"]["name"] = f"lvm.{telescope}.guider"

    # clu types this argument as an actor that implements all the protocols.
    _actor = await setup_test_actor(
        LVMGuiderActor.from_config(actor_config)  # ty: ignore[invalid-argument-type]
    )
    monkeypatch.setattr(_actor, "send_command", lvm.send_command)

    yield _actor

    _actor.mock_replies.clear()
    await _actor.stop()


@pytest.fixture()
def logs(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The messages in the log of the package, as ``level: message``."""

    messages: list[str] = []

    def record(level: str):
        return lambda message, *_, **__: messages.append(f"{level}: {message}")

    for level in ["debug", "info", "warning", "error", "critical"]:
        monkeypatch.setattr(log, level, record(level))

    return messages


@pytest.fixture(scope="session")
def _exposure(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Data from an exposure during which the telescope was guiding.

    It takes some time to create, so it is only done once.

    """

    path = tmp_path_factory.mktemp("exposure") / "data"
    create_exposure(path)

    return path


def _copy_exposure(source: pathlib.Path, data_path: pathlib.Path) -> pathlib.Path:
    """Copies the exposure to a different directory."""

    shutil.copytree(source, data_path, dirs_exist_ok=True)

    # The PROC extension includes the full path to the files.
    agcam_path = data_path / "agcam" / str(SJD)
    for file in agcam_path.glob("*.fits"):
        ext = "GUIDERDATA" if ".guider_" in file.name else "PROC"
        fits.setval(file, "DIRNAME", value=str(agcam_path), extname=ext)

    return data_path / "spectro" / str(SJD) / "sdR-s-b1-00012345.fits.gz"


@pytest.fixture()
def exposure(_exposure: pathlib.Path, data_path: pathlib.Path) -> pathlib.Path:
    """Path to a spectrograph file. The AG frames taken during it are also available."""

    return _copy_exposure(_exposure, data_path)


@pytest.fixture()
def exposure_database(
    exposure: pathlib.Path,
    data_path: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> SimulatedDatabase:
    """A database with the stars in the fields of the exposure."""

    stars = pandas.read_csv(data_path / "stars.csv")
    return patch_database(monkeypatch, tmp_path / "exposure_database", stars)


@pytest.fixture(scope="session")
def coadded(
    _exposure: pathlib.Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[pathlib.Path, SimulatedDatabase]:
    """The path to the co-adds of the exposure, and the database. Do not modify them."""

    from lvmguider.coadd import coadd_from_spec_frame

    path = tmp_path_factory.mktemp("coadded")
    with pytest.MonkeyPatch.context() as monkeypatch:
        file = _copy_exposure(_exposure, path / "data")
        patch_time(monkeypatch, Clock())
        patch_data_path(monkeypatch, path / "data")
        stars = pandas.read_csv(path / "data/stars.csv")
        database = patch_database(monkeypatch, path / "database", stars)

        coadd_from_spec_frame(file, telescopes=["sci", "spec"], multiprocess_mode=None)

    return path / "data" / "agcam" / str(SJD) / "coadds", database
