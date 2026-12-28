#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2023-03-13
# @Filename: camera.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import asyncio
import os
import pathlib
import re

from typing import TYPE_CHECKING, Any

import numpy
import polars
from astropy.io import fits

from sdsstools.time import get_sjd

from lvmguider import __version__, config
from lvmguider.dataclasses import CameraSolution, framedata_to_dataframe
from lvmguider.extraction import extract_sources as extract_sources_func
from lvmguider.maskbits import GuiderStatus
from lvmguider.tools import (
    dataframe_to_database,
    elapsed_time,
    get_stagger_delay,
    header_from_model,
    run_in_executor,
    update_fits,
)


if TYPE_CHECKING:
    from collections.abc import Coroutine, Iterable

    from lvmguider.actor import GuiderCommand


__all__ = ["BackgroundUpdates", "Cameras", "update_agcam_database"]


def update_agcam_database(files: Iterable[pathlib.Path]):
    """Loads the data of ``lvm.agcam`` files to the database, replacing their rows.

    If the database is not available the error is logged, but not raised.

    """

    frames = [CameraSolution.open(file).to_framedata() for file in files]

    dataframe_to_database(
        framedata_to_dataframe(frames),
        config["database"]["agcam_frame_table"],
        delete_columns=["mjd", "frameno", "telescope", "camera"],
        raise_on_error=False,
    )


class BackgroundUpdates:
    """Updates of files and the database that run while the guider does something else.

    The updates run one at a time and in the order in which they were added, since
    several of them may modify the same file.

    """

    def __init__(self):
        self._last: asyncio.Task | None = None

    def add(self, command: GuiderCommand, update: Coroutine[Any, Any, None]):
        """Schedules an update. If it fails, the error is reported to the command."""

        self._last = asyncio.create_task(self._run(command, update, self._last))

    async def wait(self):
        """Waits until all the updates have finished.

        Cancelling the wait does not cancel the updates.

        """

        while self._last is not None and not self._last.done():
            await asyncio.wait([self._last])

    async def _run(
        self,
        command: GuiderCommand,
        update: Coroutine[Any, Any, None],
        previous: asyncio.Task | None,
    ):
        """Runs an update after the previous one."""

        if previous is not None:
            await asyncio.wait([previous])

        try:
            await update
        except Exception as err:
            command.actor.status |= GuiderStatus.FAILED
            command.warning(f"Failed updating files: {err}")


class Cameras:
    """Exposures and solves the telescope cameras."""

    def __init__(self, telescope: str):
        self.telescope = telescope

        self.agcam = f"lvm.{telescope}.agcam"

        self.pwi = f"lvm.{telescope}.pwi"
        self.km = f"lvm.{telescope}.km"
        self.foc = f"lvm.{telescope}.foc"

        self.sjd = get_sjd("LCO")
        self.last_seqno: int = -1

        self.dark_file: dict[str, str] = {}

        self.updates = BackgroundUpdates()

    async def expose(
        self,
        command: GuiderCommand,
        exposure_time: float = 5.0,
        flavour: str = "object",
        extract_sources: bool = False,
        nretries: int = 3,
        header_keywords: dict[str, Any] | None = None,
        background_updates: bool = False,
    ) -> tuple[list[pathlib.Path], int, list[polars.DataFrame] | None]:
        """Exposes the cameras and returns the filenames.

        With ``background_updates``, waits after the exposure for the pending updates
        and returns before the new data are in the database. In that case the caller
        must wait for ``Cameras.updates`` before finishing.

        """

        if header_keywords is None:
            header_keywords = {}
        command.actor._status &= ~GuiderStatus.IDLE
        command.actor.status |= GuiderStatus.EXPOSING

        focus_position = await self._get_focus_position(command)

        next_seqno = self.get_next_seqno()

        # Wait so that this telescope does not read out at the same time as the others.
        delay = get_stagger_delay(self.telescope, exposure_time)
        if delay > 0:
            command.debug(f"Delaying exposure by {delay:.2f} s to stagger readouts.")
            await asyncio.sleep(delay)

        command.debug(f"Taking agcam exposure {self.telescope}-{next_seqno}.")
        cmd = await command.send_command(
            self.agcam,
            f"expose -n {next_seqno} --{flavour} {exposure_time}",
        )

        # The updates of the previous frame should have finished during the exposure.
        # Do not let them accumulate if they take longer.
        if background_updates:
            await self.updates.wait()

        if cmd.status.did_fail:
            command.actor._status &= ~GuiderStatus.EXPOSING
            command.actor._status |= GuiderStatus.FAILED
            command.actor.status |= GuiderStatus.IDLE

            self.last_seqno = -1

            error = cmd.replies.get("error")

            if nretries > 0:
                command.warning(f"Failed while exposing cameras: {error} Retrying.")
                return await self.expose(
                    command,
                    exposure_time=exposure_time,
                    flavour=flavour,
                    extract_sources=extract_sources,
                    nretries=nretries - 1,
                    header_keywords=header_keywords,
                    background_updates=background_updates,
                )

            else:
                raise RuntimeError(f"Failed while exposing cameras: {error}")

        else:
            self.last_seqno = next_seqno

        filenames: set[pathlib.Path] = set()
        for reply in cmd.replies:
            if "filename" in reply.message:
                filename = reply.message["filename"]["filename"]
                cam_name = reply.message["filename"]["camera"]
                filenames.add(pathlib.Path(filename))
                if flavour == "dark":
                    self._write_dark_info(cam_name, filename)

        if len(filenames) == 0:
            raise ValueError("Exposure did not produce any images.")

        if any(self.is_shifted(filename) for filename in filenames):
            if nretries > 0:
                command.warning("Found shifted images. Retrying.")
                return await self.expose(
                    command,
                    exposure_time=exposure_time,
                    flavour=flavour,
                    extract_sources=extract_sources,
                    nretries=nretries - 1,
                    header_keywords=header_keywords,
                    background_updates=background_updates,
                )
            else:
                raise RuntimeError("Run out of retries. Exposing failed.")

        headers: dict[pathlib.Path, fits.Header] = {}
        dark_files: dict[pathlib.Path, str | pathlib.Path] = {}

        # Create a new extension with processed data.
        for fn in filenames:
            camname = fits.getval(str(fn), "CAMNAME", "RAW")

            dark_file = self._get_dark_frame(fn, camname)
            if dark_file is None:
                command.warning(f"No dark frame found for camera {camname}.")
                dark_file = ""

            dark_files[fn] = dark_file

            header = header_from_model("PROC")
            header["TELESCOP"] = self.telescope
            header["CAMNAME"] = camname
            header["DARKFILE"] = self._get_dark_keyword(fn, dark_file)
            header["DIRNAME"] = str(fn.absolute().parent)
            header["GUIDERV"] = __version__
            header["WCSMODE"] = "none"

            for key, value in header_keywords.items():
                header[key] = value

            headers[fn] = header

        sources: list[polars.DataFrame] = []
        if flavour == "object" and extract_sources:
            try:
                # The DARKFILE keyword has not been written to the file yet.
                sources = await asyncio.gather(
                    *[
                        run_in_executor(
                            extract_sources_func,
                            fn,
                            dark_file=dark_files[fn] or None,
                        )
                        for fn in filenames
                    ]
                )
            except Exception as err:
                command.warning(f"Failed extracting sources: {err}")
                extract_sources = False
            else:
                for ifn, fn in enumerate(filenames):
                    sources_path = fn.with_suffix(".parquet")
                    sources[ifn].write_parquet(sources_path)

                    headers[fn]["SOURCESF"] = sources_path.name

        if len(sources) > 0:
            valid = polars.concat(sources).filter(polars.col("valid") == 1)
            fwhm = numpy.percentile(valid["fwhm"], 25) if len(valid) > 0 else None
            for fn in filenames:
                headers[fn]["FWHM"] = fwhm
        else:
            valid = []
            fwhm = None

        command.info(
            frame={
                "seqno": next_seqno,
                "filenames": [str(fn) for fn in filenames],
                "flavour": flavour,
                "n_sources": len(valid),
                "focus_position": round(focus_position, 2),
                "fwhm": numpy.round(float(fwhm), 3) if fwhm else -999.0,
            }
        )

        command.actor._status &= ~GuiderStatus.FAILED
        command.actor.status &= ~GuiderStatus.EXPOSING

        if not command.actor.status & GuiderStatus.NON_IDLE:
            command.actor.status |= GuiderStatus.IDLE

        # Update FITS file PROC extension. This is never done in the background because
        # the name of the dark is needed to solve the frame.
        with elapsed_time(command, "updating lvm.agcam file"):
            await asyncio.gather(
                *[
                    run_in_executor(update_fits, fn, "PROC", header=headers[fn])
                    for fn in filenames
                ]
            )

        # Store data to DB.
        update = self._store_frames(command, list(filenames))
        if background_updates:
            self.updates.add(command, update)
        else:
            await update

        return (list(filenames), next_seqno, list(sources) if extract_sources else None)

    async def _store_frames(self, command: GuiderCommand, files: list[pathlib.Path]):
        """Loads the data of new frames to the database."""

        with elapsed_time(command, "storing lvm.agcam to DB"):
            await run_in_executor(update_agcam_database, files)

    def reset_seqno(self):
        """Resets the seqno.

        This forces a full check of the files next time that
        `.get_next_seqno` is called.

        """

        self.last_seqno = -1

    def get_next_seqno(self) -> int:
        """Determines the next exposure sequence number."""

        if get_sjd("LCO") == self.sjd and self.last_seqno >= 0:
            return self.last_seqno + 1

        self.sjd = get_sjd("LCO")

        path = pathlib.Path(f"/data/agcam/{self.sjd}")
        if not path.exists():
            self.last_seqno = 0
            return self.last_seqno + 1

        files = path.glob(f"*{self.telescope}*")
        seqnos = []
        for fn in files:
            se = re.search(r"\_([0-9]+)", str(fn))
            if not se:
                continue
            seqnos.append(int(se.group(1)))

        if len(seqnos) == 0:
            self.last_seqno = 0
        else:
            self.last_seqno = max(seqnos)

        return self.last_seqno + 1

    def is_shifted(self, filename: str | pathlib.Path | numpy.ndarray):
        """Determines if an image is "shifted"."""

        data: numpy.ndarray
        if isinstance(filename, (str, pathlib.Path)):
            data = fits.getdata(str(filename))
        else:
            data = filename

        # If more than 10% of the pixels have values >32,000 this is probably
        # a shifted image.
        npix = data.size
        if (data > 32000).sum() / npix > 0.1:
            return True

        # Another case of a bad image.
        return data.sum() == 0

    async def _get_focus_position(self, command: GuiderCommand):
        """Retrieves the focuser position,"""

        try:
            focus_position = command.actor.models[self.foc]["Position"].value
            assert focus_position is not None
        except Exception:
            command.warning("Focus position not found in model. Querying the actor.")
        else:
            return focus_position

        try:
            focus_cmd = await command.send_command(self.foc, "status", internal=True)
            focus_position = focus_cmd.replies.get("Position")
            assert focus_position is not None
        except Exception as err:
            command.warning(f"Failed getting {self.telescope} focuser position: {err}")
            return -999

        return focus_position

    def _get_dark_frame(self, filename: str | pathlib.Path, cam_name: str):
        """Gets the path to the dark frame."""

        filename = pathlib.Path(filename).absolute()

        dark_file = self.dark_file.get(cam_name, None)
        if dark_file is not None:
            return dark_file

        dirname = filename.parent
        path = dirname / f"lvm.{self.telescope}.agcam.{cam_name}.dark.dat"

        if path.exists():
            with open(path, "r") as fd:
                dark_file = fd.read().strip()
            self.dark_file[cam_name] = dark_file
            return pathlib.Path(dark_file)

        return None

    def _get_dark_keyword(
        self,
        filename: pathlib.Path,
        dark_file: str | pathlib.Path,
    ) -> str:
        """Returns the value of ``DARKFILE`` for an image.

        This is the name of the dark or, if it is not in the same directory as the
        image (for example, if it was taken during the previous night), its full path.

        """

        if not dark_file:
            return ""

        dark_path = pathlib.Path(dark_file).absolute()
        if dark_path.parent == filename.absolute().parent:
            return dark_path.name

        return str(dark_path)

    def _write_dark_info(self, cam_name: str, filename: str):
        """Writes a file with the current dark frame."""

        self.dark_file[cam_name] = filename

        dirname = os.path.dirname(filename)
        path = os.path.join(dirname, f"lvm.{self.telescope}.agcam.{cam_name}.dark.dat")
        with open(path, "w") as fd:
            print(str(filename), file=fd)
