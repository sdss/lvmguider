#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-27
# @Filename: test_transformations.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import datetime

from typing import TYPE_CHECKING

import numpy
import polars
import pytest
from astropy.coordinates import FK5, AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from astropy.wcs import WCS

from lvmguider import config as lvmguider_config
from lvmguider import transformations as tr

from .simulation import CAMERA_GEOMETRY, Sky, tan_wcs


if TYPE_CHECKING:
    import pathlib

    from .simulation import SimulatedDatabase, SimulatedLVM, SolveField


DATE = datetime.datetime(2026, 1, 15, 3, tzinfo=datetime.UTC)
SITE = EarthLocation(lon=-70.70166667, lat=-29.00333333, height=2282.0)

CORNERS = numpy.array([[0.0, 0.0], [800.0, 550.0], [1600.0, 1100.0], [100.0, 900.0]])


@pytest.mark.parametrize("camera", CAMERA_GEOMETRY)
def test_ag_to_full_frame(camera: str):
    telescope, name = camera.split("-")
    expected = Sky(telescope).camera_to_full_frame(name, CORNERS)

    locs, (theta, shift_x, shift_z) = tr.ag_to_full_frame(camera, CORNERS)

    numpy.testing.assert_allclose(locs, expected, atol=1e-6)
    assert (numpy.degrees(theta), shift_x, shift_z) == CAMERA_GEOMETRY[camera]


def test_ag_to_full_frame_custom():
    locs, _ = tr.ag_to_full_frame("sci-e", CORNERS, rot_shift=(0, 10, 20))

    numpy.testing.assert_allclose(locs, CORNERS + [10, 20])


@pytest.mark.parametrize("camera", CAMERA_GEOMETRY)
def test_full_frame_to_ag(camera: str):
    locs, _ = tr.ag_to_full_frame(camera, CORNERS)

    numpy.testing.assert_allclose(tr.full_frame_to_ag(camera, locs), CORNERS, atol=1e-6)


@pytest.mark.parametrize(
    "ra,dec", [(85, -50), (60, -10), (120, 20), (40, -70), (100, -28)]
)
def test_radec2azel(ra: float, dec: float):
    time = Time(DATE, location=SITE)

    # The function expects coordinates of the date and ignores the refraction. The
    # tolerance is for the nutation and the aberration.
    coords = SkyCoord(ra, dec, unit="deg", frame=FK5(equinox=time))
    altaz = coords.transform_to(AltAz(obstime=time, location=SITE))

    lst = time.sidereal_time("mean").deg
    az, el = tr.radec2azel(ra, dec, lst)

    assert el == pytest.approx(altaz.alt.deg, abs=0.02)
    assert (az - altaz.az.deg) * numpy.cos(numpy.radians(el)) == pytest.approx(
        0, abs=0.02
    )


@pytest.mark.parametrize("az", [10, 90, 170, 190, 270, 350])
@pytest.mark.parametrize("el", [30, 60, 85])
def test_azel2sazsel(az: float, el: float):
    # Unit vector towards the north, east, and zenith.
    north = numpy.cos(numpy.radians(el)) * numpy.cos(numpy.radians(az))
    east = numpy.cos(numpy.radians(el)) * numpy.sin(numpy.radians(az))
    up = numpy.sin(numpy.radians(el))

    saz, sel = tr.azel2sazsel(az, el)

    # The first axis points to the north. The second one is measured from it.
    assert saz == pytest.approx(numpy.degrees(numpy.arctan2(east, up)))
    assert sel == pytest.approx(-numpy.degrees(numpy.arcsin(north)))


def test_delta_radec2mot_axis():
    reference, new = (85.0, -50.0), (85.01, -50.02)
    lst = Time(DATE, location=SITE).sidereal_time("mean").deg

    saz0, sel0 = tr.azel2sazsel(*tr.radec2azel(*reference, lst))
    saz1, sel1 = tr.azel2sazsel(*tr.radec2azel(*new, lst))

    delta = tr.delta_radec2mot_axis(*reference, *new, date=DATE)
    expected = (3600 * (saz1 - saz0), 3600 * (sel1 - sel0))
    assert delta == pytest.approx(expected)
    assert tr.delta_radec2mot_axis(*reference, *reference) == (0, 0)

    # The length of the offset on the sky does not change.
    offset = numpy.array([36 * numpy.cos(numpy.radians(50.01)), 72])
    length = numpy.hypot(delta[0] * numpy.cos(numpy.radians(sel0)), delta[1])
    assert length == pytest.approx(numpy.hypot(*offset), rel=1e-3)


@pytest.mark.parametrize("angle", [10, 90, 180, 270, 359])
def test_get_crota2(angle: float):
    wcs = tan_wcs(85, -50, angle, (800, 550))
    assert tr.get_crota2(wcs) == pytest.approx(angle)

    # When a WCS with a CD matrix is stored it becomes PC, with CDELT=1.
    assert tr.get_crota2(WCS(wcs.to_header())) == pytest.approx(angle)


def test_get_crota2_keyword():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crota = [0, 30]

    assert tr.get_crota2(wcs) == 30


@pytest.mark.parametrize("angle", [0, 360, -1e-15, 1e-15])
def test_get_crota2_zero(angle: float):
    pa = tr.get_crota2(tan_wcs(85, -50, angle, (800, 550)))

    assert pa == pytest.approx(0, abs=1e-10)
    assert pa >= 0


def test_get_crota2_negative():
    assert tr.get_crota2(tan_wcs(85, -50, -10, (800, 550))) == pytest.approx(350)


def test_get_crota2_pc_cdelt():
    sin, cos = numpy.sin(numpy.radians(30)), numpy.cos(numpy.radians(30))

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.cdelt = [-1 / 3600, 1 / 3600]
    wcs.wcs.pc = [[cos, sin], [-sin, cos]]

    assert tr.get_crota2(wcs) == pytest.approx(30)


@pytest.mark.parametrize("angle", [0, 10, 180, 359])
def test_get_pixel_pa_reference(angle: float):
    wcs = tan_wcs(85, -50, angle, (800, 550))
    pa = tr.get_pixel_pa(wcs, (800, 550))

    assert 0 <= pa < 360
    assert (pa - tr.get_crota2(wcs) + 180) % 360 - 180 == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("ra", [0, 85])
@pytest.mark.parametrize("dec", [-70, -50, 0, 30])
@pytest.mark.parametrize("cameras", [["east"], ["west"], ["east", "west"]])
def test_get_pixel_pa_cameras(ra: float, dec: float, cameras: list[str]):
    """The PA of the full frame does not depend on which cameras are solved."""

    sky = Sky()
    centre = lvmguider_config["xz_full_frame"]
    true_wcs = tan_wcs(ra, dec, 180, centre)

    pixels = numpy.concatenate(
        [sky.camera_to_full_frame(cam, sky.pixels(cam)[:20]) for cam in cameras]
    )
    coords = true_wcs.wcs_pix2world(pixels, 0)
    sources = polars.DataFrame(
        {
            "x_ff": pixels[:, 0],
            "z_ff": pixels[:, 1],
            "ra_epoch": coords[:, 0],
            "dec_epoch": coords[:, 1],
        }
    )

    wcs = tr.wcs_from_gaia(sources, ["x_ff", "z_ff"])
    assert tr.get_pixel_pa(wcs, centre) == pytest.approx(180, abs=1e-3)

    if len(cameras) == 1 and dec == -70:
        assert abs(tr.get_crota2(wcs) - 180) > 1


def create_sources(sky: Sky, camera: str = "east") -> tuple[polars.DataFrame, WCS]:
    """Detections for the stars in a camera, and a WCS with which they match."""

    pixels = sky.pixels(camera)[:20]
    sources = polars.DataFrame(pixels, schema=["x", "y"])
    sources = sources.with_columns(flux=100.0)

    return sources, sky.camera_wcs(camera)


def test_match_with_gaia(sky: Sky, database: SimulatedDatabase):
    sources, wcs = create_sources(sky)
    x = sources["x"].to_numpy() + 10 * (numpy.arange(20) == 3)  # Too far
    sources = sources.with_columns(x=x)

    matched, n_matches = tr.match_with_gaia(wcs, sources)

    assert n_matches == 19
    assert len(matched) == 20
    assert matched.columns[:3] == ["x", "y", "flux"]
    assert matched["x"].equals(sources["x"])

    # The columns of the source that does not match are null.
    expected = sky.stars["source_id"][:20].to_list()
    expected[3] = None
    assert matched["source_id"].to_list() == expected
    assert matched["match_sep"][3] is None

    # The WCS and the detections use the same convention, and there is no loss of
    # precision.
    assert (matched["match_sep"].drop_nulls() < 1e-3).all()
    assert matched["ra_epoch"].dtype == matched["dec_epoch"].dtype == polars.Float64

    matches, n_matches = tr.match_with_gaia(wcs, sources, max_separation=20)
    assert n_matches == matches["match_sep"].count() == 20
    assert matches["match_sep"][3] == pytest.approx(10.09, abs=1e-3)


def test_match_with_gaia_source_id(sky: Sky):
    """The Gaia identifiers cannot be converted to floats without losing precision."""

    sources, wcs = create_sources(sky)
    gaia = sky.stars.with_columns(polars.col("source_id") + 5532158056122665088)

    # Remove one of the stars, so that the column has a null.
    matched, _ = tr.match_with_gaia(wcs, sources, gaia_sources=gaia[1:])
    assert matched["source_id"].to_list() == [None, *gaia["source_id"][1:20]]


def test_match_with_gaia_no_gaia_sources(sky: Sky):
    sources, wcs = create_sources(sky)
    matched, n_matches = tr.match_with_gaia(wcs, sources, gaia_sources=sky.stars[:0])

    assert n_matches == 0
    assert len(matched) == 20
    assert matched["source_id"].null_count() == 20


def test_match_with_gaia_proper_motion(sky: Sky):
    sources, wcs = create_sources(sky)

    # Move the stars to their positions in 2016, 10.04 years before the test.
    years = 10.04
    gaia = sky.stars.with_columns(
        pmra=3000.0,
        pmdec=-2000.0,
        ra=polars.col("ra") - 3 * years / 3600 / polars.col("dec").radians().cos(),
        dec=polars.col("dec") + 2 * years / 3600,
    )

    _, n_matches = tr.match_with_gaia(wcs, sources, gaia_sources=gaia)
    assert n_matches == 20

    _, n_matches = tr.match_with_gaia(
        wcs, sources, gaia_sources=gaia.with_columns(pmra=None)
    )
    assert n_matches < 5


def test_wcs_from_gaia(sky: Sky):
    sources, _ = create_sources(sky)
    ra = sky.stars["ra"][:20].to_list()
    ra[5] = numpy.nan
    sources = sources.with_columns(
        polars.Series("ra_epoch", ra),
        sky.stars["dec"][:20].alias("dec_epoch"),
    )

    wcs = tr.wcs_from_gaia(sources)

    # The first pixel is zero, as in the detections.
    ra, dec = wcs.wcs_pix2world(*CORNERS.T, 0)
    ra0, dec0 = sky.camera_wcs("east").wcs_pix2world(*CORNERS.T, 0)
    numpy.testing.assert_allclose(ra, ra0, atol=0.01 / 3600)
    numpy.testing.assert_allclose(dec, dec0, atol=0.01 / 3600)

    renamed = sources.rename({"x": "x_ff", "y": "z_ff"})
    assert tr.wcs_from_gaia(renamed, ["x_ff", "z_ff"]).wcs.compare(wcs.wcs, 0, 1e-6)

    with pytest.raises(RuntimeError, match="Insufficient number of Gaia matches"):
        tr.wcs_from_gaia(sources.head(4))


@pytest.mark.parametrize("from_file", [True, False])
def test_solve_camera(
    lvm: SimulatedLVM,
    sky: Sky,
    solve_field: SolveField,
    tmp_path: pathlib.Path,
    from_file: bool,
):
    file = lvm.write_frame("east", 1)
    source = file if from_file else tr.extract_sources(file)

    solution = tr.solve_camera_with_astrometrynet(
        source,
        85.0,
        -50.0,
        solve_locs_kwargs={"output_root": str(lvm.path / "astrometry" / file.stem)},
    )

    assert solution.solved
    assert len(solve_field.calls) == 1

    # The first pixel is (0, 0) in the detections and (1, 1) for astrometry.net.
    detections = tr.extract_sources(file).select("x", "y").to_numpy()
    numpy.testing.assert_allclose(
        solution.xyls.select("x", "y").to_numpy(), detections + 1, atol=1e-6
    )

    options = solve_field.calls[0].split()
    expected = {
        "--ra": 85,
        "--dec": -50,
        "--radius": 3,
        "--width": 1600,
        "--height": 1100,
        "--scale-low": 0.9,
        "--scale-high": 1.1,
    }
    for option, value in expected.items():
        assert float(options[options.index(option) + 1]) == pytest.approx(value)


def test_solve_camera_unsolved(lvm: SimulatedLVM, solve_field: SolveField):
    solve_field.fail()
    file = lvm.write_frame("east", 1)

    assert not tr.solve_camera_with_astrometrynet(file, 85, -50).solved


def test_solve_locs_scale(lvm: SimulatedLVM, solve_field: SolveField):
    lvmguider_config["astrometrynet"].update(
        {"pixel_scale_lo": 1.0, "pixel_scale_hi": 1.2}
    )
    tr.solve_camera_with_astrometrynet(lvm.write_frame("east", 1), 85, -50)

    options = solve_field.calls[0].split()
    limits = [
        float(options[options.index(name) + 1])
        for name in ["--scale-low", "--scale-high"]
    ]
    assert limits == pytest.approx([1.0, 1.2])
