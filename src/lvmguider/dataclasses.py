#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2023-08-30
# @Filename: dataclasses.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import pathlib
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy
import numpy.typing as npt
import polars
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS, FITSFixedWarning
from packaging.version import Version

from sdsstools.time import get_sjd

from lvmguider import config, log
from lvmguider.tools import (
    dataframe_from_model,
    get_frameno,
    read_sources,
    to_valid_array,
)
from lvmguider.transformations import get_crota2, get_pixel_pa


if TYPE_CHECKING:
    from lvmguider.types import ARRAY_2D_F32


__all__ = ["CameraSolution", "FrameData", "GuiderSolution"]


WCS_MODE_T = Literal["none", "astrometrynet", "gaia"]


def empty_sources() -> polars.DataFrame:
    """Returns a table of sources without rows."""

    return dataframe_from_model("SOURCES")


def concat_sources(solutions: Sequence[CameraSolution]) -> polars.DataFrame:
    """Concatenates the sources from several cameras."""

    if len(solutions) == 0:
        return empty_sources()

    return polars.concat([solution.sources for solution in solutions])


def get_pointing(wcs: WCS | None, pixel: Sequence[float] | npt.NDArray):
    """Returns the RA and Dec of a pixel, or NaNs if there is no WCS."""

    if wcs is None:
        return numpy.array([numpy.nan, numpy.nan])

    skyc = wcs.pixel_to_world(*pixel)
    return numpy.array([skyc.ra.deg, skyc.dec.deg])


@dataclass(kw_only=True)
class BaseSolution:
    """A base class for an object with an astrometric solution."""

    #: Entry in the configuration with the central pixel of the WCS.
    central_pixel: ClassVar[str] = "xz_full_frame"

    telescope: str
    wcs: WCS | None = None
    matched: bool = False

    if TYPE_CHECKING:
        # Defined by the subclasses, as a field or as a property.
        @property
        def sources(self) -> polars.DataFrame: ...

    @property
    def solved(self):
        """Was the frame solved?"""

        return self.wcs is not None

    @property
    def pa(self) -> float:
        """Returns the position angle at the central pixel of the full frame.

        With a single camera the WCS is centred on that camera, not on the full
        frame, and its ``CROTA2`` is not the position angle of the field.

        """

        if self.wcs is not None:
            return get_pixel_pa(self.wcs, config[self.central_pixel])

        return numpy.nan

    @property
    def zero_point(self):
        """Returns the median zero point."""

        zero_points = to_valid_array(self.sources["zp"])

        return float(numpy.median(zero_points)) if len(zero_points) > 0 else numpy.nan

    @property
    def fwhm(self):
        """Returns the FWHM, as the first quartile of the valid sources."""

        valid = self.sources.filter(polars.col("valid") == 1)
        fwhms = valid["fwhm"].drop_nulls().drop_nans().to_numpy()

        return float(numpy.percentile(fwhms, 25)) if len(fwhms) > 0 else numpy.nan

    @property
    def pointing(self) -> npt.NDArray[numpy.float64]:
        """Returns the pointing at the central pixel of the camera or full frame."""

        return get_pointing(self.wcs, config[self.central_pixel])


@dataclass(kw_only=True)
class CameraSolution(BaseSolution):
    """A camera solution, including the determined WCS."""

    central_pixel: ClassVar[str] = "xz_ag_frame"

    frameno: int
    camera: str
    path: pathlib.Path
    date_obs: Time = field(default_factory=lambda: Time.now())
    sources: polars.DataFrame = field(default_factory=empty_sources)
    ref_frame: pathlib.Path | None = None
    wcs_mode: WCS_MODE_T = "none"
    guider_version: Version = field(default_factory=lambda: Version("0.0.0"))
    solve_time: float | None = None
    hdul: fits.HDUList | None = None

    @classmethod
    def open(cls, file: str | pathlib.Path):
        """Creates an instance from an ``lvm.agcam`` file."""

        file = pathlib.Path(file)
        hdul = fits.open(str(file))

        if "PROC" not in hdul:
            raise ValueError("HDU list does not have a PROC extension.")

        raw = hdul["RAW"].header
        proc = hdul["PROC"].header

        if "GUIDERV" not in proc:
            raise ValueError("Guider version not found.")

        guiderv = Version(proc["GUIDERV"])
        if guiderv < Version("0.4.0a0") and guiderv != Version("0.0.0"):
            raise ValueError(
                "The file was generated with an unsupported version of lvmguider."
            )

        if proc["SOURCESF"]:
            sources = read_sources(file.parent / proc["SOURCESF"])
        else:
            sources = empty_sources()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FITSFixedWarning)
            solved = proc["SOLVED"]
            solve_time = proc.get("SOLVET", None)
            wcs_mode = proc["WCSMODE"].lower()
            wcs = WCS(proc) if solved and wcs_mode != "none" else None

            # Fix cases when WCSMODE is not "none" but the WCS is not valid.
            if wcs is not None and not wcs.is_celestial:
                log.warning(f"Invalid WCS found for {file!s}.")
                wcs = None

        ref_file = proc["REFFILE"]
        ref_frame = pathlib.Path(ref_file) if ref_file is not None else None

        return CameraSolution(
            frameno=get_frameno(file),
            telescope=raw["TELESCOP"],
            camera=raw["CAMNAME"],
            date_obs=Time(raw["DATE-OBS"], format="isot"),
            path=file.absolute(),
            sources=sources,
            wcs=wcs,
            wcs_mode=wcs_mode,
            matched=sources["ra"].count() > 0,
            ref_frame=ref_frame,
            guider_version=guiderv,
            solve_time=solve_time,
            hdul=hdul,
        )

    @property
    def pa(self) -> float:
        """Returns the position angle from the WCS of the camera."""

        if self.wcs is not None:
            return get_crota2(self.wcs)

        return numpy.nan

    @property
    def is_focus_sweep(self):
        """Returns whether the frame is part of a focus sweep."""

        proc_ext = (
            self.hdul["PROC"]
            if self.hdul
            and "PROC" in self.hdul
            and "ISFSWEEP" in self.hdul["PROC"].header
            else None
        )
        if proc_ext is None:
            log.warning(
                f"Cannot determine focus sweep status for {self.path!s}. "
                "Returning False."
            )
            return False

        return proc_ext.header["ISFSWEEP"] is True

    def to_framedata(self):
        """Returns a `.FrameData` instance."""

        raw_header = {}
        exptime = numpy.nan
        image_type = ""
        kmirror_drot = numpy.nan
        focusdt = numpy.nan
        airmass = numpy.nan
        data = None

        raw_ext = self.hdul["RAW"] if self.hdul and "RAW" in self.hdul else None
        if self.hdul is not None and raw_ext is not None:
            raw_header = dict(raw_ext.header)
            exptime = raw_ext.header["EXPTIME"]
            image_type = raw_ext.header["IMAGETYP"]
            kmirror_drot = raw_ext.header["KMIRDROT"]
            focusdt = raw_ext.header["FOCUSDT"]
            airmass = raw_ext.header["AIRMASS"]
            data = raw_ext.data

        return FrameData(
            frameno=self.frameno,
            path=self.path,
            raw_header=raw_header,
            date_obs=self.date_obs,
            sjd=get_sjd("LCO", self.date_obs.to_datetime()),
            camera=self.camera,
            telescope=self.telescope,
            exptime=exptime,
            airmass=airmass,
            image_type=image_type,
            kmirror_drot=kmirror_drot,
            focusdt=focusdt,
            stacked=False,
            reprocessed=False,
            data=data,
            solution=self,
        )


@dataclass(kw_only=True)
class GuiderSolution(BaseSolution):
    """A class to hold an astrometric solution determined by the guider.

    This class abstracts an astrometric solution regardless of whether it was
    determined using astrometry.net or Gaia sources.

    """

    frameno: int
    telescope: str
    solutions: list[CameraSolution]
    guide_pixel: npt.NDArray[numpy.float32]
    ra_field: float = numpy.nan
    dec_field: float = numpy.nan
    pa_field: float = numpy.nan
    ra_off: float = numpy.nan
    dec_off: float = numpy.nan
    pa_off: float = numpy.nan
    axis0_off: float = numpy.nan
    axis1_off: float = numpy.nan
    correction_applied: bool = False
    correction: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    guide_mode: str = "guide"
    guider_version: Version = field(default_factory=lambda: Version("0.0.0"))

    @property
    def sources(self):
        """Concatenates sources from the camera solutions."""

        return concat_sources(self.solutions)

    def __getitem__(self, key: str):
        """Returns the associated camera solution."""

        for solution in self.solutions:
            if solution.camera == key:
                return solution

        raise KeyError(f"Invalid camera name {key!r}.")

    @property
    def pixel_pointing(self) -> npt.NDArray[numpy.float64]:
        """Returns the telescope pointing at the full frame pixel from the WCS."""

        return get_pointing(self.wcs, self.guide_pixel)

    @property
    def pa(self) -> float:
        """Returns the position angle at the full frame pixel from the WCS."""

        if self.wcs is not None:
            return get_pixel_pa(self.wcs, self.guide_pixel)

        return numpy.nan

    @property
    def cameras(self):
        """Returns a list of cameras."""

        return [cs.camera for cs in self.solutions]

    @property
    def separation(self):
        """Returns the separation between field centre and telescope pointing."""

        return numpy.hypot(self.ra_off, self.dec_off)

    @property
    def n_cameras_solved(self):
        """Returns the number of cameras solved."""

        return len([cs for cs in self.solutions if cs.solved])

    def all_cameras_solved(self):
        """Returns `True` if all the cameras have solved."""

        return all(cs.solved for cs in self.solutions)

    @classmethod
    def open(cls, file: str | pathlib.Path, dirname: str | pathlib.Path | None = None):
        """Creates an instance from an ``lvm.guider`` file."""

        file = pathlib.Path(file)
        hdul = fits.open(str(file))

        guider_data = hdul["GUIDERDATA"].header

        if "GUIDERV" not in guider_data:
            raise ValueError("Guider version not found.")

        guiderv = Version(guider_data["GUIDERV"])
        if guiderv < Version("0.4.0a0") and guiderv != Version("0.0.0"):
            raise ValueError(
                "The file was generated with an unsupported version of lvmguider."
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FITSFixedWarning)
            wcs = WCS(guider_data) if guider_data["SOLVED"] else None

        solutions: list[CameraSolution] = []
        for key in ["FILEEAST", "FILEWEST"]:
            if guider_data[key] is not None:
                dirname = pathlib.Path(dirname or guider_data["DIRNAME"] or file.parent)
                solutions.append(CameraSolution.open(dirname / guider_data[key]))

        if "XFFPIX" in guider_data:
            guide_pixel = numpy.array([guider_data["XFFPIX"], guider_data["ZFFPIX"]])
        elif "XMFPIX" in guider_data:
            # From when we called it master frame.
            guide_pixel = numpy.array([guider_data["XMFPIX"], guider_data["ZMFPIX"]])
        else:
            log.warning("Missing pixel information. Default to central pixel.")
            guide_pixel = config["xz_full_frame"]

        def get_float(key: str) -> float:
            value = guider_data.get(key)
            return numpy.nan if value is None else value

        return GuiderSolution(
            frameno=get_frameno(file),
            telescope=guider_data["TELESCOP"],
            solutions=solutions,
            guide_pixel=guide_pixel,
            wcs=wcs,
            ra_field=get_float("RAFIELD"),
            dec_field=get_float("DECFIELD"),
            pa_field=get_float("PAFIELD"),
            ra_off=get_float("OFFRAMEA"),
            dec_off=get_float("OFFDEMEA"),
            pa_off=get_float("OFFPAMEA"),
            axis0_off=get_float("OFFA0MEA"),
            axis1_off=get_float("OFFA1MEA"),
            correction_applied=guider_data["CORRAPPL"],
            correction=[
                guider_data["AX0CORR"],
                guider_data["AX1CORR"],
                guider_data["PACORR"],
            ],
            guide_mode=guider_data["GUIDMODE"],
            guider_version=guiderv,
        )

    @property
    def solve_time(self):
        """Returns the total time required to solve all cameras.."""

        if all(cs.solve_time is None for cs in self.solutions):
            return None

        return max([cs.solve_time or 0.0 for cs in self.solutions])

    def to_dict(self) -> dict[str, Any]:
        """Returns a row for the table of guider data."""

        date_obs: str = ""
        mjd: int | None = None
        airmass: float | None = None

        if len(self.solutions) > 0:
            frame = self.solutions[0].to_framedata()
            date_obs = frame.date_obs.isot
            mjd = frame.sjd
            airmass = frame.airmass

        ra, dec = self.pointing

        return {
            "frameno": self.frameno,
            "telescope": self.telescope,
            "mjd": mjd,
            "date_obs": date_obs,
            "solved": self.solved,
            "solve_time": self.solve_time,
            "n_cameras_solved": self.n_cameras_solved,
            "guide_mode": self.guide_mode,
            "fwhm": self.fwhm,
            "zero_point": self.zero_point,
            "x_ff_pixel": self.guide_pixel[0],
            "z_ff_pixel": self.guide_pixel[1],
            "ra": ra,
            "dec": dec,
            "pa": self.pa,
            "airmass": airmass,
            "ra_field": self.ra_field,
            "dec_field": self.dec_field,
            "pa_field": self.pa_field,
            "ra_off": self.ra_off,
            "dec_off": self.dec_off,
            "pa_off": self.pa_off,
            "axis0_off": self.axis0_off,
            "axis1_off": self.axis1_off,
            "applied": self.correction_applied,
            "ax0_applied": self.correction[0],
            "ax1_applied": self.correction[1],
            "rot_applied": self.correction[2],
        }


@dataclass(kw_only=True)
class FrameData:
    """Data associated with a frame."""

    frameno: int
    path: pathlib.Path
    raw_header: dict
    date_obs: Time
    sjd: int
    camera: str
    telescope: str
    exptime: float
    airmass: float
    image_type: str
    kmirror_drot: float
    focusdt: float
    solution: CameraSolution
    stacked: bool = False
    reprocessed: bool = False
    data: ARRAY_2D_F32 | None = None

    @property
    def sources(self):
        """Accessor to the camera solution sources."""

        return self.solution.sources

    def to_dict(self) -> dict[str, Any]:
        """Returns a row for the table of frame data."""

        ra, dec = self.solution.pointing

        return {
            "frameno": self.frameno,
            "telescope": self.telescope,
            "camera": self.camera,
            "mjd": self.sjd,
            "date_obs": self.date_obs.isot,
            "exptime": self.exptime,
            "kmirror_drot": self.kmirror_drot,
            "focusdt": self.focusdt,
            "fwhm": self.solution.fwhm,
            "ra": ra,
            "dec": dec,
            "pa": self.solution.pa,
            "airmass": self.airmass,
            "zero_point": self.solution.zero_point,
            "bentempo": self.raw_header.get("BENTEMPO"),
            "bentempi": self.raw_header.get("BENTEMPI"),
            "stacked": self.stacked,
            "solved": self.solution.solved,
            "wcs_mode": self.solution.wcs_mode,
            "is_focus_sweep": self.solution.is_focus_sweep,
        }


def framedata_to_dataframe(frames: Sequence[FrameData]) -> polars.DataFrame:
    """Returns a data frame with a row for each `.FrameData`."""

    return dataframe_from_model("FRAMEDATA", [frame.to_dict() for frame in frames])


class CoAddMixIn:
    """Methods common to the co-added data classes."""

    if TYPE_CHECKING:
        # Defined by the classes that use the mix-in.
        @property
        def zero_point(self) -> float: ...

        @property
        def fwhm(self) -> float: ...

        def frame_data(self) -> polars.DataFrame: ...

    def airmass(self) -> float:
        """Returns the average airmass of the guide sequence."""

        airmass = to_valid_array(self.frame_data()["airmass"])

        return float(numpy.mean(airmass)) if len(airmass) > 0 else numpy.nan

    def transp_warning(self):
        """Determines whether to raise a transparency warning."""

        # We raise a transparency warning when the median ZP is > some nominal plus
        # a number of magnitudes. The nominal ZP corresponds to a photometric night.
        nominal_zp = config["coadds"]["warnings"]["nominal_zp"]
        zp_overmag_warning = config["coadds"]["warnings"]["zp_overmag_warning"]

        if numpy.isnan(self.zero_point):
            return True
        else:
            return self.zero_point > (nominal_zp + zp_overmag_warning)

    def fwhm_warning(self) -> bool:
        """Determines whether to raise a FWHM warning."""

        # Similarly, for FWHM we raise a warning if the co-added FWHM
        # is > factor * median FWHM. This may indicate that there was a jump
        # during guiding.
        frames_fwhm = to_valid_array(self.frame_data()["fwhm"])
        if numpy.isnan(self.fwhm) or len(frames_fwhm) == 0:
            return False

        fwhm_factor_warn = config["coadds"]["warnings"]["fwhm_factor_warning"]
        median_fwhm = float(numpy.median(frames_fwhm))

        return self.fwhm > median_fwhm * fwhm_factor_warn


@dataclass(kw_only=True)
class CoAdd_CameraSolution(CameraSolution, CoAddMixIn):
    """A camera solution for a co-added frame."""

    path: pathlib.Path = pathlib.Path("")
    coadd_image: ARRAY_2D_F32 | None = None
    frames: list[FrameData] = field(default_factory=list)
    sigmaclip: bool = False
    sigmaclip_sigma: float | None = None

    def frame_data(self) -> polars.DataFrame:
        """Returns a data frame with the data for each frame."""

        return framedata_to_dataframe(self.frames).sort("frameno", "camera")


@dataclass(kw_only=True)
class GlobalSolution(BaseSolution, CoAddMixIn):
    """A global solution from co-added frames."""

    coadd_solutions: list[CoAdd_CameraSolution]
    guider_solutions: list[GuiderSolution]
    path: pathlib.Path = pathlib.Path("")
    matched: bool = True

    @property
    def n_cameras_solved(self):
        """Returns the number of cameras solved."""

        return len([cs for cs in self.coadd_solutions if cs.solved])

    @property
    def sources(self):
        """Concatenates sources from the co-added solutions."""

        return concat_sources(self.coadd_solutions)

    def frame_data(self) -> polars.DataFrame:
        """Returns a data frame with the data for each frame of all the cameras."""

        frames = [frame for cs in self.coadd_solutions for frame in cs.frames]
        return framedata_to_dataframe(frames).sort("frameno", "camera")

    def guider_data(self) -> polars.DataFrame:
        """Returns a data frame with the data for each guider solution."""

        rows = [solution.to_dict() for solution in self.guider_solutions]
        return dataframe_from_model("GUIDERDATA_FRAME", rows).sort("frameno")
