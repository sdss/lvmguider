#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-27
# @Filename: test_extraction.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy
import polars
import pytest

from lvmguider.extraction import (
    extract_marginal,
    extract_sources,
    get_marginal,
    sextractor_quick,
)


if TYPE_CHECKING:
    import pathlib

    from .simulation import SimulatedLVM, Sky


def create_image(
    stars: list[tuple[float, float, float]],
    sigma_x: float = 1.5,
    sigma_y: float = 1.5,
) -> numpy.ndarray:
    """An image with Gaussian stars defined as x, y, and flux."""

    yy, xx = numpy.mgrid[:300, :400]
    image = numpy.random.default_rng(1).normal(100, 1, (300, 400))
    for x, y, flux in stars:
        r2 = (xx - x) ** 2 / sigma_x**2 + (yy - y) ** 2 / sigma_y**2
        image += flux * numpy.exp(-0.5 * r2) / (2 * numpy.pi * sigma_x * sigma_y)

    return image


STARS = [(100.3, 80.8, 5000.0), (200.0, 150.5, 20000.0), (300.7, 220.2, 10000.0)]


def test_sextractor_quick():
    image = create_image(STARS)

    # Without cuts, since a perfectly round star is rejected.
    sources: Any = sextractor_quick(image, clean=False)
    sources = sources.sort("x")

    assert sources["x"].to_list() == pytest.approx([100.3, 200.0, 300.7], abs=0.05)
    assert sources["y"].to_list() == pytest.approx([80.8, 150.5, 220.2], abs=0.05)

    result: Any = sextractor_quick(image, clean=False, return_background=True)
    assert result[1].mean() == pytest.approx(100, abs=0.5)


def test_get_marginal():
    data = numpy.zeros((100, 100))
    data[40, 50] = 2
    data[42, 50] = 1

    # The box is rounded to the next odd number.
    profile_x = get_marginal(data, 50, 40, 10, axis=0, normalise=False)
    profile_y = get_marginal(data, 50, 40, 11, axis=1, normalise=False)
    assert profile_x.tolist() == [0] * 5 + [3] + [0] * 5
    assert profile_y.tolist() == [0] * 5 + [2, 0, 1] + [0] * 3

    assert get_marginal(data, 50, 40, 11, axis=1).max() == 1
    assert get_marginal(data, 50, 40, 11, axis=1, normalise=4.0).max() == 0.5


def test_extract_marginal():
    sources = extract_marginal(
        create_image(STARS, 1.4, 1.6), sextractor_quick_options={"minarea": 5}
    )

    # Sorted by flux.
    assert sources["x"].to_list() == pytest.approx([200.0, 300.7, 100.3], abs=0.05)
    assert sources["y"].to_list() == pytest.approx([150.5, 220.2, 80.8], abs=0.05)
    assert sources["fwhm"].to_list() == pytest.approx([1.5 * 2.355] * 3, rel=0.05)
    assert (sources["valid"] == 1).all()


def test_extract_marginal_axes():
    sources = extract_marginal(create_image(STARS, 1.4, 2.0))

    assert sources["xstd"].to_list() == pytest.approx([1.4] * 3, rel=0.05)
    assert sources["ystd"].to_list() == pytest.approx([2.0] * 3, rel=0.05)


def test_extract_marginal_centres():
    sources = extract_marginal(create_image(STARS, 1.4, 1.6))

    assert sources["x1"].to_list() == pytest.approx([200.0, 300.7, 100.3], abs=0.1)
    assert sources["y1"].to_list() == pytest.approx([150.5, 220.2, 80.8], abs=0.1)


BORDER_STAR = (10, 150, 50000.0)


def test_extract_marginal_limits():
    image = create_image([*STARS, BORDER_STAR], 1.4, 1.6)

    # The brightest star is too close to the border.
    assert len(extract_marginal(image)) == 3
    assert extract_marginal(image, max_detections=1)["x"][0] == pytest.approx(
        200, abs=0.1
    )


def test_extract_marginal_border():
    image = create_image([*STARS, BORDER_STAR], 1.4, 1.6)

    sources = extract_marginal(image, exclude_border=False)
    assert len(sources) == 4

    # The centre is correct although part of the box is outside the image.
    assert (sources["x1"][0], sources["y1"][0]) == pytest.approx((10, 150), abs=0.1)
    assert sources["xstd"][0] == pytest.approx(1.4, rel=0.05)


def test_extract_marginal_no_sources():
    sources = extract_marginal(create_image([]))

    assert len(sources) == 0
    assert {"x", "y", "flux", "fwhm", "valid"} <= set(sources.columns)


def test_extract_marginal_rejects_outliers():
    stars = [(50.0 + 60 * ii, 100.0, 20000.0) for ii in range(6)]
    image = create_image(stars, 1.4, 1.6)
    image += create_image([(200, 200, 60000)], 4, 4.5) - 100

    sources = extract_marginal(image)

    assert len(sources) == 7
    assert sources.filter(polars.col("y") > 150)["valid"].to_list() == [0]


def test_extract_marginal_plot(tmp_path: pathlib.Path):
    path = tmp_path / "qa" / "sources.pdf"
    extract_marginal(create_image(STARS, 1.4, 1.6), plot=path, plot_title="Test")

    assert path.read_bytes().startswith(b"%PDF")

    with pytest.raises(TypeError):
        extract_marginal(create_image(STARS, 1.4, 1.6), plot=1)  # ty: ignore[invalid-argument-type]  # On purpose


@pytest.mark.parametrize("telescope", ["sci", "spec", "skye", "skyw"])
def test_extract_sources(lvm: SimulatedLVM, sky: Sky, telescope: str):
    sources = extract_sources(lvm.write_frame("east", 1))

    assert set(sources["camera"]) == {"east"}
    assert set(sources["telescope"]) == {telescope}

    # All the detections correspond to a star.
    pixels = sky.pixels("east")
    detected = sources.select(["x", "y"]).to_numpy()
    distance = numpy.hypot(*(detected[:, None, :] - pixels[None, :, :]).T)
    assert len(sources) >= 15
    assert distance.min(axis=0).max() < 0.2

    expected = sky.camera_to_full_frame("east", detected)
    numpy.testing.assert_allclose(
        sources.select(["x_ff", "z_ff"]).to_numpy(), expected, atol=1e-2
    )


def test_extract_sources_cloudy(lvm: SimulatedLVM, sky: Sky):
    sky.cloudy = True

    assert len(extract_sources(lvm.write_frame("east", 1))) == 0
