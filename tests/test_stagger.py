#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-27
# @Filename: test_stagger.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import pytest
from pytest_mock import MockerFixture

from lvmguider import config
from lvmguider.cameras import Cameras
from lvmguider.maskbits import GuiderStatus
from lvmguider.tools import get_stagger_delay


TELESCOPES = ["sci", "skye", "skyw", "spec"]
NOW = 1798337231.37


@pytest.fixture()
def stagger(mocker: MockerFixture):
    """The stagger configuration, which can be modified by the test."""

    slots = {"sci": 0.0, "skye": 0.5, "skyw": 1.0, "spec": 1.5}
    values = {"enabled": True, "period": 2.0, "slots": slots}
    mocker.patch.dict(config, {"exposure_stagger": values})

    return values


def test_default_config():
    stagger = config["exposure_stagger"]

    assert sorted(stagger["slots"]) == TELESCOPES
    assert len(set(stagger["slots"].values())) == 4
    assert all(0 <= slot < stagger["period"] for slot in stagger["slots"].values())


@pytest.mark.parametrize("exposure_time", [0.0, 5.0, 7.5, 10.0])
@pytest.mark.parametrize("telescope", TELESCOPES)
def test_ends_in_slot(stagger: dict, telescope: str, exposure_time: float):
    for step in range(20):
        now = NOW + 0.13 * step
        delay = get_stagger_delay(telescope, exposure_time, now=now)
        assert 0 <= delay < stagger["period"]

        # Distance to the slot, which can be at either end of the period.
        offset = (now + delay + exposure_time - stagger["slots"][telescope]) % 2
        assert min(offset, 2 - offset) == pytest.approx(0, abs=1e-5)


def test_telescopes_do_not_overlap(stagger: dict):
    """Guiders that start together, even with different exposure times."""

    exposure_times = [5.0, 10.0, 7.5, 5.0]
    ends = [
        (exptime + get_stagger_delay(telescope, exptime, now=NOW)) % 2
        for telescope, exptime in zip(TELESCOPES, exposure_times)
    ]

    for ii in range(4):
        for jj in range(ii):
            diff = abs(ends[ii] - ends[jj])
            assert min(diff, 2 - diff) >= 0.5 - 1e-5


def test_disabled(stagger: dict):
    assert get_stagger_delay("skye", 5.0, now=NOW) > 0

    stagger["enabled"] = False
    assert get_stagger_delay("skye", 5.0, now=NOW) == 0


def test_no_slot(stagger: dict):
    stagger["slots"].pop("skye")
    assert get_stagger_delay("skye", 5.0, now=NOW) == 0


@pytest.mark.parametrize("delay", [0.0, 1.2])
async def test_expose_waits(mocker: MockerFixture, delay: float):
    """The delay is applied before commanding the cameras."""

    calls: list[tuple] = []

    async def sleep(seconds: float):
        calls.append(("sleep", seconds))

    async def send_command(actor: str, command_string: str, **kwargs):
        calls.append((actor, command_string))
        return mocker.MagicMock()  # Its status.did_fail is truthy.

    mocker.patch("lvmguider.cameras.get_stagger_delay", return_value=delay)
    mocker.patch("lvmguider.cameras.asyncio.sleep", side_effect=sleep)

    command = mocker.MagicMock(send_command=send_command)
    command.actor.status = command.actor._status = GuiderStatus.IDLE

    cameras = Cameras("sci")
    mocker.patch.object(cameras, "get_next_seqno", return_value=2)

    with pytest.raises(RuntimeError, match="Failed while exposing cameras"):
        await cameras.expose(command, exposure_time=5.0, nretries=0)

    waits = [("sleep", delay)] if delay > 0 else []
    assert calls == [*waits, ("lvm.sci.agcam", "expose -n 2 --object 5.0")]
