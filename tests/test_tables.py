#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-27
# @Filename: test_tables.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests of the format of the tables, which are read by other products.

The files in ``tests/data`` were created from the same simulated exposure. The one with
the guider data is from the last version that used ``pandas``, at commit a8d59f8. The
others were updated when the pixel convention and the precision of the coordinates used
to match the sources with Gaia were fixed.

"""

from __future__ import annotations

import pathlib

import numpy
import polars
import polars.selectors as cs
import pytest

from lvmguider import tools

from .simulation import SJD


DATA = pathlib.Path(__file__).parent / "data"

SOURCES = "lvm.sci.agcam.east_00000001.parquet"
COADD = "lvm.sci.coadd_s00012345"


def read_reference(name: str) -> polars.DataFrame:
    # In some tables pandas added its index as a column.
    return polars.read_parquet(DATA / name).drop("__index_level_0__", strict=False)


def assert_same(data: polars.DataFrame, reference: polars.DataFrame):
    """Checks the columns, their order and types, the nulls, and the values."""

    assert data.schema == reference.schema
    assert len(data) == len(reference)

    for column in reference.columns:
        new, old = data[column], reference[column]
        assert new.is_null().equals(old.is_null()), column

        if new.dtype.is_float():
            numpy.testing.assert_allclose(
                new.to_numpy(), old.to_numpy(), rtol=1e-4, atol=2e-3, err_msg=column
            )
        else:
            assert new.to_list() == old.to_list(), column


def test_sources(_exposure: pathlib.Path):
    data = polars.read_parquet(_exposure / "agcam" / str(SJD) / SOURCES)

    assert_same(data, read_reference(SOURCES))


@pytest.mark.parametrize("table", ["sources", "frames"])
def test_coadd_tables(coadded, table: str):
    name = f"{COADD}_{table}.parquet"

    assert_same(polars.read_parquet(coadded[0] / name), read_reference(name))


def test_guider_data(coadded):
    name = f"{COADD}_guiderdata.parquet"
    data = polars.read_parquet(coadded[0] / name)
    reference = read_reference(name)

    # The time to solve is not simulated. The offsets that are exactly zero were null.
    offsets = polars.col("dec_off", "axis1_off")
    assert_same(
        data.with_columns(solve_time=None),
        reference.with_columns(offsets.fill_null(0), solve_time=None),
    )


@pytest.mark.parametrize(
    "name,model",
    [
        (SOURCES, "SOURCES"),
        (f"{COADD}_sources.parquet", "SOURCES"),
        (f"{COADD}_frames.parquet", "FRAMEDATA"),
        (f"{COADD}_guiderdata.parquet", "GUIDERDATA_FRAME"),
    ],
)
def test_model_types(name: str, model: str):
    """The types in the data model are those in the files written by pandas."""

    assert tools.dataframe_from_model(model).schema == read_reference(name).schema


def test_no_nans(coadded, _exposure: pathlib.Path):
    """The missing values are always null."""

    files = [*coadded[0].glob("*.parquet"), *_exposure.rglob("agcam/**/*.parquet")]
    assert len(files) > 20

    for file in files:
        nans = polars.read_parquet(file).select(cs.float().is_nan().any())
        assert not any(nans.row(0)), file.name


def test_dataframe_from_model():
    rows = [{"frameno": 1, "fwhm": numpy.nan, "ra": 10, "other": 1}, {"solved": True}]
    data = tools.dataframe_from_model("FRAMEDATA", rows)

    assert data.columns == list(tools.get_model("FRAMEDATA"))
    assert data["frameno"].to_list() == [1, None]
    assert data["fwhm"].to_list() == [None, None]
    assert data["ra"].to_list() == [10.0, None]
    assert data["solved"].to_list() == [None, True]

    # From a table with other columns and types.
    other = polars.DataFrame({"frameno": [1], "fwhm": [2], "other": [3]})
    converted = tools.dataframe_from_model("FRAMEDATA", other)
    assert converted.schema == data.schema
    assert converted.select("frameno", "fwhm", "ra").row(0) == (1, 2.0, None)


def test_datamodel_is_read_once(monkeypatch: pytest.MonkeyPatch):
    model = tools.get_model("SOURCES")
    monkeypatch.setattr(tools, "read_yaml_file", None)

    assert tools.get_model("SOURCES") is model
