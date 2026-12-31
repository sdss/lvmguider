#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-27
# @Filename: simulation.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""A simulated telescope: the sky, the actors, astrometry.net, and the database."""

from __future__ import annotations

import abc
import asyncio
import contextlib
import datetime
import math
import os
import pathlib
import selectors
import sqlite3
from dataclasses import dataclass, field
from functools import partial
from types import SimpleNamespace

from typing import Any, ClassVar

import astropy.time
import numpy
import peewee
import polars
import pytest
from astropy.io import fits
from astropy.wcs import WCS

import sdsstools.time
from clu.command import CommandStatus, ReplyList


#: SJD of all the simulated data.
SJD = 61055

#: Rotation (deg) and shift (pixels) from the AG cameras to the full frame.
CAMERA_GEOMETRY = {
    "skyw-w": (-89.85, -76.53, 430.64),
    "skyw-e": (90.16, 3512.90, 433.74),
    "sci-w": (-89.84, -28.26, 415.33),
    "sci-e": (89.98, 3512.74, 447.25),
    "spec-e": (89.60, 3193.11, 504.26),
    "skye-w": (-90.69, -79.54, 436.38),
    "skye-e": (89.71, 3476.00, 457.13),
}

PIXEL_SCALE = 1.009  # arcsec / pixel
AG_SHAPE = (1100, 1600)
AG_CENTRE = numpy.array([800.0, 550.0])
FF_CENTRE = numpy.array([2500.0, 1000.0])
GAIN = 5.0
ZERO_POINT = -23.0


class SimulatedSelector(selectors.DefaultSelector):
    """A selector that advances a simulated clock instead of waiting."""

    def __init__(self):
        super().__init__()

        self.now: float = 0.0
        self.n_jobs: int = 0

    def select(self, timeout: float | None = None):
        events = super().select(0)
        if events or (timeout is not None and timeout <= 0):
            return events

        if self.n_jobs > 0:
            # Something is running in an executor, in real time.
            return super().select(0.01)

        if timeout is None:
            if not (events := super().select(10)):
                raise RuntimeError("Deadlock: the loop is waiting but nothing is due.")
            return events

        self.now += timeout
        return []


class SimulatedLoop(asyncio.SelectorEventLoop):
    """An event loop in which waiting takes no real time."""

    _selector: SimulatedSelector

    def __init__(self):
        super().__init__(SimulatedSelector())

    def time(self):
        return self._selector.now

    def run_in_executor(self, executor, func, *args):
        future = super().run_in_executor(executor, func, *args)

        self._selector.n_jobs += 1
        future.add_done_callback(self._job_done)

        return future

    def _job_done(self, _):
        self._selector.n_jobs -= 1


class Clock:
    """The simulated time. ``time.time()`` advances with the event loop."""

    #: Time at which all the tests start. At LCO it is midnight and RA=90 transits.
    START = datetime.datetime(2026, 1, 15, 3, tzinfo=datetime.UTC)

    def __init__(self):
        self._last: float = 0.0

    @property
    def elapsed(self) -> float:
        """Simulated seconds since the start of the test."""

        # In the threads there is no loop. Use the last time in the main one.
        with contextlib.suppress(RuntimeError):
            self._last = asyncio.get_running_loop().time()

        return self._last

    def time(self) -> float:
        """Replacement for ``time.time()``."""

        return self.START.timestamp() + self.elapsed

    def now(self, tz: datetime.tzinfo | None = datetime.UTC) -> datetime.datetime:
        """The current simulated time."""

        return datetime.datetime.fromtimestamp(self.time(), tz)


def tan_wcs(ra: float, dec: float, crota2: float, crpix: Any) -> WCS:
    """Returns a WCS in which ``crpix`` is defined with the first pixel as zero."""

    scale = PIXEL_SCALE / 3600
    cos, sin = math.cos(math.radians(crota2)), math.sin(math.radians(crota2))

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.cunit = ["deg", "deg"]
    wcs.wcs.crval = [ra, dec]
    wcs.wcs.crpix = numpy.array(crpix) + 1
    wcs.wcs.cd = scale * numpy.array([[-cos, -sin], [-sin, cos]])

    return wcs


class Sky:
    """A field with stars on each camera, and the direction of the telescope."""

    def __init__(self, telescope: str = "sci", n_stars: int = 20, seed: int = 42):
        self.telescope = telescope

        #: Where the telescope should be pointing.
        self.field = (85.0, -50.0, 0.0)

        # Actual position of the telescope with respect to the field.
        self.ra_error: float = 0.0  # arcsec on the sky
        self.dec_error: float = 0.0  # arcsec
        self.pa_error: float = 0.0  # deg

        self.focus: float = 35.0
        self.best_focus: float = 35.0

        self.rng = numpy.random.default_rng(seed)
        self.stars = self._create_stars(n_stars)

        #: Do not show any star, as when it is cloudy.
        self.cloudy: bool = False

        #: Cameras that do not show any star, even if it is not cloudy.
        self.covered: set[str] = set()

    @property
    def cameras(self) -> list[str]:
        """The cameras of the telescope."""

        return ["east"] if self.telescope == "spec" else ["east", "west"]

    @property
    def pointing(self) -> tuple[float, float, float]:
        """RA, Dec, and PA of the centre of the full frame."""

        ra, dec, pa = self.field

        return (
            ra + self.ra_error / 3600 / math.cos(math.radians(dec)),
            dec + self.dec_error / 3600,
            pa + self.pa_error,
        )

    def full_frame_wcs(self) -> WCS:
        """The WCS of the full frame. Its rotation is 180 degrees from the PA."""

        ra, dec, pa = self.pointing
        return tan_wcs(ra, dec, (pa + 180) % 360, FF_CENTRE)

    def _geometry(self, camera: str):
        theta, shift_x, shift_z = CAMERA_GEOMETRY[f"{self.telescope}-{camera[0]}"]
        cos, sin = math.cos(math.radians(theta)), math.sin(math.radians(theta))

        matrix = numpy.array([[cos, -sin], [sin, cos]])
        return matrix, AG_CENTRE + numpy.array([shift_x, shift_z])

    def camera_to_full_frame(self, camera: str, pixels: numpy.ndarray):
        """Converts pixels in a camera to the full frame."""

        matrix, centre = self._geometry(camera)
        return (pixels - AG_CENTRE) @ matrix.T + centre

    def full_frame_to_camera(self, camera: str, pixels: numpy.ndarray):
        """Converts full frame pixels to those of a camera."""

        matrix, centre = self._geometry(camera)
        return (pixels - centre) @ matrix + AG_CENTRE

    def camera_wcs(self, camera: str) -> WCS:
        """The WCS of a camera."""

        matrix, _ = self._geometry(camera)

        wcs = self.full_frame_wcs()
        wcs.wcs.cd = wcs.wcs.cd @ matrix
        wcs.wcs.crpix = self.full_frame_to_camera(camera, FF_CENTRE[None, :])[0] + 1

        return wcs

    def _create_stars(self, n_stars: int) -> polars.DataFrame:
        """Creates a catalogue with the columns that are queried from the database."""

        stars = []
        for camera in self.cameras:
            pixels: list[numpy.ndarray] = []
            while len(pixels) < n_stars:
                new = self.rng.uniform([60, 60], [1540, 1040])
                if all(numpy.hypot(*(new - pixel)) > 60 for pixel in pixels):
                    pixels.append(new)

            coords = self.camera_wcs(camera).wcs_pix2world(numpy.array(pixels), 0)
            stars.append(coords)

        ra, dec = numpy.concatenate(stars).T
        mag = self.rng.uniform(11, 14, len(ra))

        return polars.DataFrame(
            {
                "source_id": numpy.arange(len(ra)) + 1000,
                "ra": ra,
                "dec": dec,
                "pmra": numpy.zeros(len(ra)),
                "pmdec": numpy.zeros(len(ra)),
                "phot_g_mean_mag": mag,
                "lmag_ab": mag,
                "lflux": numpy.ones(len(ra)),
            }
        )

    def sigma(self) -> float:
        """Sigma of the stars, in pixels, for the current focus."""

        return math.hypot(1.5, 2 * (self.focus - self.best_focus))

    def pixels(self, camera: str) -> numpy.ndarray:
        """Pixels of the stars in a camera, with the first pixel as zero."""

        coords = self.stars.select("ra", "dec").to_numpy()
        return self.camera_wcs(camera).wcs_world2pix(coords, 0)

    def is_cloudy(self, camera: str) -> bool:
        """Whether a camera does not show any star."""

        return self.cloudy or camera in self.covered

    def flux(self) -> numpy.ndarray:
        """Counts per second of each star, for a zero point of ``ZERO_POINT``."""

        # The code defines ZP = -2.5 * log10(flux * gain) - mag.
        return 10 ** (-0.4 * (ZERO_POINT + self.stars["lmag_ab"].to_numpy())) / GAIN

    def image(self, camera: str, exposure_time: float) -> numpy.ndarray:
        """Returns the image from a camera."""

        image = 500 + self.rng.normal(0, 5, AG_SHAPE)

        if not self.is_cloudy(camera):
            sigma = self.sigma()
            half = int(6 * sigma) + 1
            for (x, y), flux in zip(self.pixels(camera), self.flux(), strict=True):
                x0, y0 = round(x), round(y)
                if not (half < x0 < 1599 - half and half < y0 < 1099 - half):
                    continue

                yy, xx = numpy.mgrid[-half : half + 1, -half : half + 1]
                r2 = (xx + x0 - x) ** 2 + (yy + y0 - y) ** 2
                star = numpy.exp(-0.5 * r2 / sigma**2) / (2 * math.pi * sigma**2)
                image[y0 - half : y0 + half + 1, x0 - half : x0 + half + 1] += (
                    star * flux * exposure_time
                )

        return numpy.clip(image, 0, 65535).astype("uint16")


@dataclass
class Reply:
    """A reply from an actor."""

    message: dict[str, Any]


@dataclass
class SentCommand:
    """The result of a command, with the attributes of a ``clu`` command."""

    status: CommandStatus = CommandStatus.DONE
    replies: ReplyList = field(default_factory=lambda: ReplyList([]))

    @classmethod
    def create(cls, *messages: dict[str, Any], failed: bool = False) -> SentCommand:
        """Creates a finished command from the messages in its replies."""

        replies: list[Any] = [Reply(message) for message in messages]
        status = CommandStatus.FAILED if failed else CommandStatus.DONE

        return cls(status, ReplyList(replies))


class SimulatedLVM:
    """The actors that the guider commands."""

    PROC: ClassVar[dict[str, Any]] = {
        "DARKFILE": None,
        "DIRNAME": None,
        "GUIDERV": "0.0.0",
        "SOURCESF": None,
        "FWHM": None,
        "RA": None,
        "DEC": None,
        "PA": None,
        "ZEROPT": None,
        "REFFILE": None,
        "SOLVED": False,
        "WCSMODE": "none",
    }

    def __init__(self, sky: Sky, data_path: pathlib.Path, clock: Clock):
        self.sky = sky
        self.clock = clock

        self.path = data_path / "agcam" / str(SJD)
        self.path.mkdir(parents=True, exist_ok=True)

        #: Commands received, as tuples of actor and command.
        self.sent: list[tuple[str, str]] = []

        #: Times at which the exposures ended.
        self.exposure_ends: list[float] = []

        #: Number of times that a command (e.g., ``"agcam expose"``) will fail.
        self.failures: dict[str, int] = {}

        #: States of the cameras for each status command. The last one is repeated.
        self.camera_states: list[str] = ["idle"]

        #: Number of exposures that will return empty images.
        self.empty_images: int = 0

        #: Pixels with a spot that is not a star, and that also appears in the darks.
        self.hot_spots: list[tuple[int, int]] = []

        self.temperature: float = 10.0
        self.at_limit: bool = False

    def commands(self, actor: str) -> list[str]:
        """The commands received by an actor (e.g., ``pwi``)."""

        return [command for name, command in self.sent if name.split(".")[-1] == actor]

    async def send_command(
        self, target: str, command_string: str, *_, **__
    ) -> SentCommand:
        """Replaces the method of the actor that sends commands."""

        self.sent.append((target, command_string))
        await asyncio.sleep(0)

        _, telescope, name = target.split(".")
        assert telescope == self.sky.telescope, f"Wrong telescope in {target}"

        verb, *args = command_string.split()

        key = f"{name} {verb}"
        if self.failures.get(key, 0) > 0:
            self.failures[key] -= 1
            return SentCommand.create({"error": f"{key} failed"}, failed=True)

        messages = await getattr(self, f"_{name}_{verb.lower()}")(*args)
        return SentCommand.create(*messages)

    async def _agcam_status(self):
        states = self.camera_states
        state = states.pop(0) if len(states) > 1 else states[0]
        return [
            {"status": {"camera": camera, "camera_state": state}}
            for camera in self.sky.cameras
        ]

    async def _agcam_reconnect(self):
        self.camera_states = ["idle"]
        return []

    async def _agcam_expose(self, _, seqno: str, flavour: str, exposure_time: str):
        await asyncio.sleep(float(exposure_time))
        self.exposure_ends.append(self.clock.time())

        messages = []
        for camera in self.sky.cameras:
            file = self.write_frame(
                camera,
                int(seqno),
                float(exposure_time),
                flavour.strip("-"),
                empty=self.empty_images > 0,
            )
            messages.append({"filename": {"filename": str(file), "camera": camera}})

        self.empty_images = max(0, self.empty_images - 1)

        return messages

    async def _pwi_offset(self, *args: str):
        from lvmguider.transformations import delta_radec2mot_axis

        options = dict(zip(args[::2], map(float, args[1::2]), strict=True))
        offset = numpy.array(
            [options["--axis0_add_arcsec"], options["--axis1_add_arcsec"]]
        )

        # Get the change in the axes for an offset in RA and Dec, and invert it.
        ra, dec, _ = self.sky.pointing
        date = self.clock.now()
        step = 1 / 3600
        jacobian = numpy.array(
            [
                delta_radec2mot_axis(
                    ra, dec, ra + step / math.cos(math.radians(dec)), dec, date=date
                ),
                delta_radec2mot_axis(ra, dec, ra, dec + step, date=date),
            ]
        ).T

        # In PWI the axes go in the opposite direction to those in the guider.
        ra_change, dec_change = numpy.linalg.solve(jacobian, -offset)
        self.sky.ra_error += ra_change
        self.sky.dec_error += dec_change

        return []

    async def _km_slewadjust(self, _, angle: str):
        assert float(angle) > 0, "The k-mirror only accepts positive offsets."
        self.sky.pa_error += float(angle)
        return []

    async def _foc_status(self):
        return [{"Position": self.sky.focus}]

    async def _foc_getposition(self):
        return [{"Position": self.sky.focus}]

    async def _foc_moveabsolute(self, position: str, unit: str):
        assert unit == "DT"
        self.sky.focus = float(position)
        return [{"AtLimit": self.at_limit}]

    async def _telemetry_status(self):
        return [{"sensor1": {"temperature": self.temperature}}]

    def write_frame(
        self,
        camera: str,
        seqno: int,
        exposure_time: float = 5.0,
        flavour: str = "object",
        empty: bool = False,
    ) -> pathlib.Path:
        """Writes a frame as the camera actor does. Returns its path."""

        telescope = self.sky.telescope
        name = f"lvm.{telescope}.agcam.{camera}_{seqno:08d}"
        file = self.path / f"{name}.fits"

        if empty:
            data = numpy.zeros(AG_SHAPE, "uint16")
        elif flavour == "object":
            data = self.sky.image(camera, exposure_time)
        else:
            data = numpy.full(AG_SHAPE, 400, "uint16")

        yy, xx = numpy.mgrid[-10:11, -10:11]
        for x, y in self.hot_spots:
            spot = 2000 * numpy.exp(-0.5 * (xx**2 / 1.4**2 + yy**2 / 1.6**2))
            data[y - 10 : y + 11, x - 10 : x + 11] += spot.astype("uint16")

        ra, dec, _ = self.sky.pointing
        raw = fits.Header()
        raw["TELESCOP"] = telescope
        raw["CAMNAME"] = camera
        raw["IMAGETYP"] = flavour
        raw["EXPTIME"] = exposure_time
        raw["DATE-OBS"] = self.clock.now().replace(tzinfo=None).isoformat("T", "auto")
        raw["RA"] = ra
        raw["DEC"] = dec
        raw["AIRMASS"] = 1.07
        raw["KMIRDROT"] = 0.0
        raw["FOCUSDT"] = self.sky.focus
        raw["BENTEMPI"] = self.temperature
        raw["BENTEMPO"] = self.temperature - 2

        proc = fits.Header({"TELESCOP": telescope, "CAMNAME": camera, **self.PROC})

        fits.HDUList(
            [
                fits.PrimaryHDU(),
                fits.CompImageHDU(data, raw, name="RAW", compression_type="RICE_1"),
                fits.ImageHDU(header=proc, name="PROC"),
            ]
        ).writeto(file, overwrite=True)

        # The solution that astrometry.net will return.
        if not self.sky.is_cloudy(camera):
            SolveField.save_solution(self.path, name, self.sky.camera_wcs(camera))

        return file


class SolveField:
    """A replacement for the ``solve-field`` command from astrometry.net."""

    SCRIPT = """#!/bin/sh
for input; do :; done
echo "$@" >> "{path}/solve-field.log"
if [ -e "{path}/fail" ]; then echo "Did not solve" >&2; exit 0; fi
name=$(basename "$input" .xyls)
solution="$(dirname "$input")/../.solutions/$name.wcs"
if [ ! -f "$solution" ]; then solution="{path}/default.wcs"; fi
if [ -f "$solution" ]; then cp "$solution" "${{input%.xyls}}.wcs"; fi
echo "Field solved"
"""

    def __init__(self, path: pathlib.Path):
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)

        command = path / "solve-field"
        command.write_text(self.SCRIPT.format(path=path))
        command.chmod(0o755)

    def fail(self):
        """Makes astrometry.net fail to solve the fields from now on."""

        (self.path / "fail").touch()

    @property
    def calls(self) -> list[str]:
        """The arguments with which the command was called."""

        log = self.path / "solve-field.log"
        return log.read_text().splitlines() if log.exists() else []

    def set_default(self, wcs: WCS):
        """Sets the solution for the files that do not have their own."""

        self.save_solution(self.path, "default", wcs)
        (self.path / ".solutions/default.wcs").rename(self.path / "default.wcs")

    @staticmethod
    def save_solution(path: pathlib.Path, name: str, wcs: WCS):
        """Stores the solution for a frame."""

        file = path / ".solutions" / f"{name}.wcs"
        file.parent.mkdir(exist_ok=True)
        wcs.to_header(relax=True).tofile(file, overwrite=True)


class SimulatedDatabase:
    """Replaces PostgreSQL with SQLite, including the functions used by the guider."""

    def __init__(self, path: pathlib.Path, stars: polars.DataFrame):
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)

        #: Parameters with which the database was called.
        self.connections: list[dict[str, Any]] = []
        self.databases: list[peewee.SqliteDatabase] = []

        with self._sqlite("catalogdb") as conn:
            for table, data in {
                "gaia_dr3_source": stars.drop("lmag_ab", "lflux"),
                "lvm_magnitude": stars.select("source_id", "lmag_ab", "lflux"),
            }.items():
                columns, values = ", ".join(data.columns), ", ".join("?" * data.width)
                conn.execute(f"CREATE TABLE {table} ({columns})")
                conn.executemany(f"INSERT INTO {table} VALUES ({values})", data.rows())

        from lvmguider.tools import get_model

        frame = [*get_model("GUIDERDATA_FRAME"), "exposure_no"]
        ignore = ["TELESCOP", "INSTRUME", "OBSERVAT", "GUIDERV", "BENTEMPO", "BENTEMPI"]
        coadd = [key.lower() for key in get_model("GLOBAL_COADD") if key not in ignore]

        with self._sqlite("lvmopsdb") as conn:
            for table, columns in {
                "agcam_frame": list(get_model("FRAMEDATA")),
                "guider_frame": frame,
                "guider_coadd": ["telescope", *coadd, "exposure_no"],
            }.items():
                conn.execute(f"CREATE TABLE {table} ({', '.join(columns)})")

    @contextlib.contextmanager
    def _sqlite(self, schema: str):
        conn = sqlite3.connect(self.path / f"{schema}.db")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def table(self, name: str) -> polars.DataFrame:
        """Returns the contents of a table."""

        schema, table = name.split(".")
        with self._sqlite(schema) as conn:
            cursor = conn.execute(f"SELECT * FROM {table}")
            columns = [column[0] for column in cursor.description]
            return polars.DataFrame(
                cursor.fetchall(),
                schema=columns,
                orient="row",
                infer_schema_length=None,
            )

    def connect(self, **kwargs) -> peewee.SqliteDatabase:
        """Replaces ``peewee.PostgresqlDatabase``."""

        self.connections.append(kwargs)

        database = _Database(str(self.path / "main.db"))
        for schema in ["catalogdb", "lvmopsdb"]:
            database.attach(str(self.path / f"{schema}.db"), schema)
        database.register_function(q3c_radial_query, "q3c_radial_query", 5)

        self.databases.append(database)

        return database


class _Database(peewee.SqliteDatabase):
    def execute_sql(self, sql, *args, **kwargs):
        if sql.startswith("SET LOCAL"):
            return None
        return super().execute_sql(sql, *args, **kwargs)


def q3c_radial_query(ra, dec, ra0, dec0, radius) -> bool:
    """Whether a target is within a radius, in degrees."""

    ra, dec, ra0, dec0 = map(math.radians, (ra, dec, ra0, dec0))
    a = (
        math.sin((dec - dec0) / 2) ** 2
        + math.cos(dec) * math.cos(dec0) * math.sin((ra - ra0) / 2) ** 2
    )
    return math.degrees(2 * math.asin(math.sqrt(a))) <= radius


class _DataPathType(abc.ABCMeta):
    def __instancecheck__(cls, instance):
        return isinstance(instance, pathlib.PurePath)


def data_path_class(root: pathlib.Path) -> type[pathlib.Path]:
    """Returns a ``Path`` in which ``/data`` is a different directory."""

    class DataPath(pathlib.PosixPath, metaclass=_DataPathType):
        def __init__(self, *args):
            first = str(args[0]) if args else ""
            if first == "/data" or first.startswith("/data/"):
                args = (root / first.removeprefix("/data").lstrip("/"), *args[1:])
            super().__init__(*args)

    return DataPath


def patch_time(monkeypatch: pytest.MonkeyPatch, clock: Clock):
    """Replaces the time in all the modules that use it."""

    from lvmguider import focus, tools, transformations
    from lvmguider.actor.commands import focus as focus_commands

    class SimulatedDatetime(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return clock.now(tz)

    simulated_datetime = SimpleNamespace(
        datetime=SimulatedDatetime,
        timezone=datetime.timezone,
        UTC=datetime.UTC,
    )
    monkeypatch.setattr(sdsstools.time, "datetime", simulated_datetime)
    monkeypatch.setattr(transformations, "datetime", simulated_datetime)

    for module in [tools, focus, focus_commands]:
        monkeypatch.setattr(module, "time", clock.time)

    monkeypatch.setattr(
        astropy.time.Time,
        "now",
        classmethod(lambda cls: cls(clock.now().replace(tzinfo=None))),
    )


def patch_database(
    monkeypatch: pytest.MonkeyPatch, path: pathlib.Path, stars: polars.DataFrame
) -> SimulatedDatabase:
    """Replaces the PostgreSQL database."""

    simulated = SimulatedDatabase(path, stars)
    monkeypatch.setattr(peewee, "PostgresqlDatabase", simulated.connect)

    return simulated


def patch_data_path(monkeypatch: pytest.MonkeyPatch, path: pathlib.Path):
    """Replaces ``/data`` with another directory."""

    from lvmguider import cameras, coadd, tools

    replacement = SimpleNamespace(Path=data_path_class(path))
    for module in [cameras, coadd, tools]:
        monkeypatch.setattr(module, "pathlib", replacement)

    tools._DATEOBS_CACHE.clear()


def patch_solve_field(monkeypatch: pytest.MonkeyPatch, path: pathlib.Path):
    """Replaces the ``solve-field`` command."""

    simulated = SolveField(path)
    monkeypatch.setenv("PATH", f"{simulated.path}{os.pathsep}{os.environ['PATH']}")

    return simulated


def create_exposure(path: pathlib.Path):
    """Guides with two telescopes during an exposure of the spectrograph.

    In ``path``, which replaces ``/data``, writes the frames from the guiders and the
    file from the spectrograph.

    """

    from lvmguider import config
    from lvmguider.guider import Guider

    header = fits.Header()
    header["OBSTIME"] = "2026-01-15T03:00:00.000"
    header["INTSTART"] = "2026-01-15T03:00:00.000"
    header["INTEND"] = "2026-01-15T03:15:00.000"
    header["IMAGETYP"] = "object"

    stars: list[polars.DataFrame] = []
    for telescope in ["sci", "spec"]:
        with pytest.MonkeyPatch.context() as monkeypatch:
            clock = Clock()
            patch_time(monkeypatch, clock)
            patch_data_path(monkeypatch, path)
            patch_solve_field(monkeypatch, path.parent / "bin")

            sky = Sky(telescope)
            sky.ra_error, sky.dec_error = 10, 5
            lvm = SimulatedLVM(sky, path, clock)
            patch_database(monkeypatch, path.parent / telescope, sky.stars)

            command = FakeCommand(telescope, lvm)
            guider = Guider(command, sky.field)  # ty: ignore[invalid-argument-type]

            async def guide(guider=guider, command=command):
                guider.revert_to_acquisition()
                for _ in range(6):
                    await guider.guide_one(5)
                assert guider.is_guiding()
                assert command.actor.config is config

            loop = SimulatedLoop()
            loop.run_until_complete(guide())
            loop.close()

        stars.append(
            sky.stars.with_columns(polars.col("source_id") + 1000 * len(stars))
        )
        header[f"G{telescope.upper()}FR0"] = 1
        header[f"G{telescope.upper()}FRN"] = 6

    polars.concat(stars).write_csv(path / "stars.csv")

    file = path / "spectro" / str(SJD) / "sdR-s-b1-00012345.fits.gz"
    file.parent.mkdir(parents=True)
    fits.PrimaryHDU(header=header).writeto(file)


class _FakeActor(SimpleNamespace):
    # In the real actor they are the same, but setting this one is not reported.
    @property
    def _status(self):
        return self.status

    @_status.setter
    def _status(self, value):
        self.status = value


class FakeCommand:
    """A command, and its actor, that do not output anything."""

    def __init__(self, telescope: str, lvm: SimulatedLVM):
        from lvmguider import config
        from lvmguider.cameras import Cameras
        from lvmguider.maskbits import GuiderStatus

        #: Messages output by the command, as tuples of level and message.
        self.messages: list[tuple[str, Any]] = []

        self.actor = _FakeActor(
            telescope=telescope,
            cameras=Cameras(telescope),
            config=config,
            log=SimpleNamespace(debug=lambda *_: None),
            status=GuiderStatus.IDLE,
            _reference_focus=None,
            models={},
        )
        self.send_command = lvm.send_command

    def _message(self, level: str, *args, **kwargs):
        self.messages.append((level, args[0] if args else kwargs))

    def __getattr__(self, name: str):
        if name in ["debug", "info", "warning", "error"]:
            return partial(self._message, name)
        raise AttributeError(name)

    def get(self, keyword: str) -> list[Any]:
        """Returns the values of a keyword."""

        return [
            message[keyword]
            for _, message in self.messages
            if isinstance(message, dict) and keyword in message
        ]

    def text(self, level: str) -> list[str]:
        """Returns the messages, without a keyword, with a given level."""

        return [msg for lev, msg in self.messages if lev == level and type(msg) is str]
