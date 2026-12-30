#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2023-03-13
# @Filename: focus.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import asyncio
import contextlib
import pathlib
from time import time

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy
import polars
import seaborn
from astropy.io import fits
from scipy.interpolate import UnivariateSpline

from sdsstools.logger import get_logger

from lvmguider.tools import read_sources, run_in_executor


if TYPE_CHECKING:
    from lvmguider.actor import GuiderCommand


FIT_METHODS = ("binned-parabola", "parabola", "spline")


def fit_parabola(x_arr: list[float], y_arr: list[float], y_err: list[float]):
    """Fits a parabola to the data."""

    w = 1 / numpy.array(y_err)
    a, b, c = numpy.polyfit(x_arr, y_arr, 2, w=w, full=False)

    corr_matrix = numpy.corrcoef(y_arr, numpy.polyval([a, b, c], x_arr))
    corr = corr_matrix[0, 1]
    R_sq = corr**2

    return (a, b, c, R_sq)


def fit_spline(x: numpy.ndarray, y: numpy.ndarray, w: numpy.ndarray | None = None):
    """Fits a spline to data."""

    # A cubic spline needs at least four points.
    spl = UnivariateSpline(x, y, w=w, k=min(3, len(x) - 1))

    corr_matrix = numpy.corrcoef(y, spl(x))
    R2 = corr_matrix[0, 1] ** 2

    return spl, R2


class Focuser:
    """Focus a telescope.

    Parameters
    ----------
    telescope
        The telescope being focused: ``'sci'``, ``'spec'``, ``'skye'``,
        or ``'skyw'``.

    """

    def __init__(self, telescope: str):
        self.telescope = telescope
        self.foc_actor = f"lvm.{self.telescope}.foc"  # Focuser

    async def focus(
        self,
        command: GuiderCommand,
        initial_guess: float | None = None,
        step_size: float = 0.2,
        steps: int = 7,
        exposure_time: float = 5.0,
        fit_method="binned-parabola",
        plot: bool = True,
        plot_dir: str = "qa/focus",
        require_best_to_be_in_range: bool = True,
        return_position: float | None = None,
    ) -> tuple[polars.DataFrame, dict]:
        """Performs the focus routine.

        Parameters
        ----------
        command
            The actor command to use to talk to other actors.
        initial_guess
            An initial guess of the focus position, in DT. If not provided,
            uses the current focuser position.
        step_size
            The resolution of the focus sweep in DT steps.
        steps
            Number of steps in the focus sweep. Must be an odd number.
        exposure_time
            The exposure time for each AG frame.
        fit_method
            The method used to fit the data. One of ``'binned-parabola'`` for a
            second order polynomial fit to the FWHM (25th percentile) at each
            focus position, ``'spline'`` to fit a univariate spline to the same
            values, or ``'parabola'`` for a second order polynomial fit to all
            the individual sources.
        plot
            Whether to produce focus plots. The plots are saved asynchronously
            and this method may return before the plots are available.
        plot_dir
            The path where to save the focus plot. Always relative to the
            path of the AG frames. The plot will be saved as
            ``{plot_dir}/focus_{telescope}_{frame0}_{frame1}.pdf`` where
            ``{frame0}`` and ``{frame1}`` are the first and last frame number
            of the sweep sequence.
        require_best_to_be_in_range
            If `True`, the best focus must be in the range of the focus sweep. If
            that is not the case the focus sweep will be repeaded with the same
            initial guess but twice the step size.
        return_position
            The position to which the focuser is moved if the sweep fails. If not
            provided, uses the position before the sweep.

        """

        # Prevent a circular import, since the actor imports this module.
        from lvmguider.actor.actor import ReferenceFocus

        cameras = command.actor.cameras

        steps = int(steps)
        if steps % 2 == 0:
            steps += 1

        if initial_guess is None:
            initial_guess = await self.get_from_temperature(command)
            command.debug(f"Using initial focus position: {initial_guess:.2f} DT")

        assert initial_guess is not None

        focus_grid = initial_guess + (numpy.arange(steps) - steps // 2) * step_size

        if numpy.any(focus_grid <= 0):
            # If the sweep is being repeated the focuser has already moved.
            if return_position is not None:
                await self._go_back(command, return_position)

            raise ValueError("Focus values out of range.")

        source_list: list[polars.DataFrame] = []
        files: list[pathlib.Path] = []
        framenos: list[int] = []

        # Read the position before moving, to go back to it if the sweep fails.
        if return_position is None:
            return_position = await self.get_focus_position(command)

        async with self._return_on_failure(command, return_position):
            for focus_position in focus_grid:
                await self.goto_focus_position(command, float(focus_position))

                step_files, frameno, sources = await cameras.expose(
                    command,
                    exposure_time=exposure_time,
                    extract_sources=True,
                    header_keywords={"ISFSWEEP": True},
                )

                files += step_files
                framenos.append(frameno)

                if sources is None or len(sources) == 0:
                    command.warning(f"No sources detected at {focus_position} DT.")
                    continue

                asources = polars.concat(sources)
                if len(asources) == 0:
                    command.warning(
                        f"No sources found for focus position {focus_position} DT. "
                        "Skipping this point."
                    )
                    continue

                asources = asources.with_columns(dt=polars.lit(float(focus_position)))

                valid = asources.filter(polars.col("valid") == 1)
                fwhm = float(numpy.percentile(valid["fwhm"].to_numpy(), 25))
                command.info(
                    focus_point={
                        "focus": round(focus_position, 2),
                        "n_sources": len(asources),
                        "fwhm": round(fwhm, 2),
                    }
                )

                source_list.append(asources)

            if len(source_list) < 3:
                raise ValueError("Insufficient number of focus points.")

            sources = polars.concat(source_list)
            fit_data = self.fit_focus(sources, fit_method=fit_method)

        if not fit_data["in_range"]:
            command.warning("Best focus is outside the range of the focus sweep.")
            if require_best_to_be_in_range:
                command.warning("Repeating the focus sweep with double step size.")
                return await self.focus(
                    command,
                    initial_guess=initial_guess,
                    step_size=step_size * 2,
                    steps=steps,
                    exposure_time=exposure_time,
                    fit_method=fit_method,
                    plot=plot,
                    plot_dir=plot_dir,
                    require_best_to_be_in_range=False,
                    return_position=return_position,
                )

        async with self._return_on_failure(command, return_position):
            await self.goto_focus_position(command, numpy.round(fit_data["xmin"], 2))

        bench_temperature = await self.get_bench_temperature(command)
        command.info(
            best_focus={
                "focus": numpy.round(fit_data["xmin"], 2),
                "fwhm": numpy.round(fit_data["ymin"], 2),
                "r2": numpy.round(fit_data["R2"], 3),
                "initial_guess": numpy.round(initial_guess, 2),
                "bench_temperature": numpy.round(bench_temperature, 2),
                "fit_method": fit_method,
            }
        )

        focus_value = fit_data["xmin"]
        temperature_focus = await self.get_from_temperature(command, bench_temperature)
        offset = focus_value - temperature_focus
        command.debug(f"Offset from temperature focus: {offset:.2f} DT")

        command.actor._reference_focus = ReferenceFocus(
            focus=fit_data["xmin"],
            fwhm=fit_data["ymin"],
            temperature=bench_temperature,
            timestamp=time(),
        )

        if plot:
            frame0 = min(framenos)
            frame1 = max(framenos)
            basepath = files[-1].absolute().parent

            plot_name = f"focus_{self.telescope}_{frame0}_{frame1}.pdf"
            plot_path = basepath / plot_dir / plot_name

            asyncio.create_task(
                run_in_executor(
                    self.plot,
                    sources,
                    fit_method,
                    plot_path,
                    fit_params=fit_data,
                )
            )

        return sources, fit_data

    @contextlib.asynccontextmanager
    async def _return_on_failure(self, command: GuiderCommand, position: float):
        """Moves the focuser to a position if the code inside the context fails."""

        try:
            yield
        except BaseException:  # Also if the task is cancelled.
            await self._go_back(command, position)
            raise

    async def _go_back(self, command: GuiderCommand, position: float):
        """Moves the focuser to a position after a failed sweep.

        Does not raise an error if it fails, to not hide the original one.

        """

        command.warning(
            f"The focus sweep failed. Moving the focuser back to {position:.2f} DT."
        )

        try:
            await self.goto_focus_position(command, position)
        except Exception as err:
            command.warning(f"Failed moving the focuser back: {err}")

    async def get_from_temperature(
        self,
        command: GuiderCommand,
        temperature: float | None = None,
        offset: float = 0.0,
    ) -> float:
        """Returns the estimated focus position for a given temperature.

        Parameters
        ----------
        command
            The actor command to use to talk to other actors.
        temperature
            The temperature for which to calculate the focus position. If :obj:`None`,
            the current bench internal temperature will be used.
        offset
            An additive offset to the resulting focus position.

        """

        if temperature is None:
            temperature = await self.get_bench_temperature(command)

        assert temperature is not None

        focus_model = command.actor.config["focus.model"]
        new_focus = focus_model["a"] * temperature + focus_model["b"]

        return round(new_focus + offset, 2)

    async def get_bench_temperature(self, command: GuiderCommand) -> float:
        """Returns the current bench temperature."""

        telem_actor = f"lvm.{self.telescope}.telemetry"
        telem_command = await command.send_command(telem_actor, "status")
        if telem_command.status.did_fail:
            raise RuntimeError("Failed retrieving temperature from telemetry.")

        return round(telem_command.replies.get("sensor1")["temperature"], 2)

    async def get_focus_position(self, command: GuiderCommand) -> float:
        """Returns the current focus position."""

        cmd = await command.send_command(self.foc_actor, "getPosition")
        if cmd.status.did_fail:
            raise RuntimeError("Failed retrieving position from focuser.")

        return round(cmd.replies.get("Position"), 2)

    async def goto_focus_position(self, command: GuiderCommand, focus_position: float):
        """Moves the focuser to a position."""

        cmd = await command.send_command(
            self.foc_actor,
            f"moveAbsolute {round(focus_position, 3)} DT",
        )
        if cmd.status.did_fail:
            raise RuntimeError(f"Failed reaching focus {focus_position:.3f} DT.")
        if cmd.replies.get("AtLimit") is True:
            raise RuntimeError("Hit a limit while focusing.")

    def fit_focus(
        self,
        sources: polars.DataFrame,
        fit_method: str = "binned-parabola",
    ) -> dict[str, Any]:
        """Fits the data and returns the best focus and measured FWHM.

        The output includes ``in_range``, which is false if the best focus is outside
        the range of the data. The spline and the binned parabola are not extrapolated,
        so in that case the minimum is at one of the ends.

        """

        sources_valid = sources.filter(polars.col("valid") == 1)

        if fit_method == "parabola":
            # The residuals along either axis can be used as weights. These are the
            # ones that have always been used, although the column was called xrms.
            a, b, c, R2 = fit_parabola(
                sources_valid["dt"].to_list(),
                sources_valid["fwhm"].to_list(),
                sources_valid["yrms"].to_list(),
            )

            if a <= 0:
                raise ValueError("The fit to the focus data does not have a minimum.")

            xmin = -b / 2 / a
            ymin = a * xmin**2 + b * xmin + c

            x = sources_valid["dt"].to_numpy()
            in_range = bool(x.min() <= xmin <= x.max())

            return {
                "xmin": xmin,
                "ymin": ymin,
                "R2": R2,
                "in_range": in_range,
                "coeffs": [a, b, c],
            }

        elif fit_method == "binned-parabola":
            fwhm = (
                sources_valid.group_by("dt")
                .agg(polars.col("fwhm").quantile(0.25, "linear"))
                .sort("dt")
            )

            if len(fwhm) < 3:
                raise ValueError("Insufficient number of focus points.")

            x = fwhm["dt"].to_numpy().astype(numpy.float64)
            y = fwhm["fwhm"].to_numpy().astype(numpy.float64)

            # All the points have the same weight.
            a, b, c, R2 = fit_parabola(x.tolist(), y.tolist(), [1.0] * len(x))

            # The focuser may move to the best focus even if it is out of range, so
            # do not extrapolate. If the parabola does not have a minimum, the lowest
            # value in the range is always at one of the ends.
            vertex = -b / 2 / a if a > 0 else numpy.nan
            in_range = bool(x[0] < vertex < x[-1])

            if in_range:
                xmin = vertex
            else:
                xmin = min(x[0], x[-1], key=lambda dt: a * dt**2 + b * dt + c)

            return {
                "xmin": float(xmin),
                "ymin": float(a * xmin**2 + b * xmin + c),
                "R2": R2,
                "in_range": in_range,
                "coeffs": [a, b, c],
            }

        elif fit_method == "spline":
            fwhm = (
                sources_valid.group_by("dt")
                .agg(
                    polars.col("fwhm").quantile(0.25, "linear"),
                    polars.col("fwhm").std().alias("std"),
                )
                .sort("dt")
            )

            x = fwhm["dt"].to_numpy().astype(numpy.float32)
            y = fwhm["fwhm"].to_numpy().astype(numpy.float32)

            # The deviation is not defined for the points with a single star. Give them
            # the same weight as the point with the largest scatter. If there are not
            # any others, do not use weights.
            w = None
            if fwhm["std"].count() > 0:
                std = fwhm["std"].fill_null(strategy="max")
                w = 1.0 / std.to_numpy().astype(numpy.float32)

            spline, R2 = fit_spline(x, y, w=w)

            x_refine = numpy.arange(numpy.min(x), numpy.max(x), 0.01)
            y_refine = spline(x_refine)

            arg_min = numpy.argmin(y_refine)
            xmin = x_refine[arg_min]
            ymin = y_refine[arg_min]

            return {
                "xmin": xmin,
                "ymin": ymin,
                "R2": R2,
                "in_range": bool(0 < arg_min < len(x_refine) - 1),
                "spline": spline,
            }

        else:
            raise ValueError("Invalid fit method.")

    def plot(
        self,
        data: polars.DataFrame,
        fit_method: str,
        plot_path: pathlib.Path,
        fit_params: dict | None = None,
    ):
        """Produces a plot for the focus sequence."""

        if fit_params is None:
            fit_params = {}
        seaborn.set_theme(palette="deep")

        data_valid = data.filter(
            polars.col("xfitvalid") == 1,
            polars.col("yfitvalid") == 1,
        )

        with plt.ioff():
            fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(13, 8))

            ax.scatter(
                data_valid["dt"].to_numpy(),
                data_valid["fwhm"].to_numpy(),
                s=10,
                color="y",
                ec="None",
                alpha=0.3,
            )

            fwhm_median = data_valid.group_by("dt").agg(polars.median("fwhm"))

            ax.scatter(
                fwhm_median["dt"].to_numpy(),
                fwhm_median["fwhm"].to_numpy(),
                ec="None",
                color="r",
                alpha=0.8,
                s=20,
            )

            xmin = numpy.float32(data_valid["dt"].to_numpy().min())
            xmax = numpy.float32(data_valid["dt"].to_numpy().max())

            xx = numpy.arange(xmin - 0.5, xmax + 0.5, 0.01)

            if fit_method in ("parabola", "binned-parabola"):
                a, b, c = fit_params["coeffs"]
                yy = a * xx**2 + b * xx + c

            elif fit_method == "spline":
                spline = fit_params["spline"]
                yy = spline(xx)

            else:
                raise ValueError("Invalid fit_method.")

            ax.plot(xx, yy, "m-", zorder=20)

            ax.axvline(
                x=fit_params["xmin"],
                linestyle="dashed",
                color="k",
                alpha=0.5,
                zorder=10,
            )

            ax.set_ylim(0.5, fwhm_median["fwhm"].to_numpy().max() + 0.5)
            ax.set_xlabel("Focuser position [DT]")
            ax.set_ylabel("FWHM [arcsec]")

            ax.set_title(
                f"Best focus: {fit_params['xmin']:.2f} DT; "
                f"FWHM: {fit_params['ymin']:.2f} arcsec"
            )

            plot_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(plot_path))

            plt.close(fig)

        seaborn.reset_defaults()

    def reprocess(
        self,
        files: list[str] | list[pathlib.Path],
        fit_method="parabola",
        plot: bool = True,
        plot_dir: str = "qa/focus",
    ):
        """Reprocesses a list of files.

        Parameters
        ----------
        files
            A list of files to reprocess. They must correspond to a focus
            sweep taken using this telescope.
        fit_method
            The method used to fit the data. One of ``'binned-parabola'`` for a
            second order polynomial fit to the FWHM (25th percentile) at each
            focus position, ``'spline'`` to fit a univariate spline to the same
            values, or ``'parabola'`` for a second order polynomial fit to all
            the individual sources.
        plot
            Whether to produce focus plots.
        plot_dir
            The path where to save the focus plot. Always relative to the
            path of the AG frames. The plot will be saved as
            ``{plot_dir}/focus_{telescope}_{frame0}_{frame1}.pdf`` where
            ``{frame0}`` and ``{frame1}`` are the first and last frame number
            of the sweep sequence.

        """

        log = get_logger(f"lvmguider.{self.telescope}.reprocess", use_rich_handler=True)

        log.info(f"Reprocessing {len(files)} files.")

        sources = []
        framenos = []

        for file in files:
            framenos.append(int(str(file).split(".")[-2].split("_")[1]))

            hdul = fits.open(str(file))
            focus_position = hdul["RAW"].header["FOCUSDT"]

            file_sources = read_sources(pathlib.Path(file).with_suffix(".parquet"))
            sources.append(file_sources.with_columns(dt=polars.lit(focus_position)))

        data = polars.concat(sources)

        fit_data = self.fit_focus(
            data,
            fit_method=fit_method,
        )

        log.info(
            f"Best focus: {fit_data['xmin']:.2f} DT; "
            f"FWHM: {fit_data['ymin']: .2f} arcsec; "
            f"R2: {fit_data['R2']:.3f}"
        )

        if plot:
            frame0 = min(framenos)
            frame1 = max(framenos)
            basepath = pathlib.Path(files[-1]).absolute().parent

            plot_name = f"focus_{self.telescope}_{frame0}_{frame1}.pdf"
            plot_path = basepath / plot_dir / plot_name

            self.plot(data, fit_method, plot_path, fit_params=fit_data)
            log.info(f"QA plot saved to {plot_path!s}")
