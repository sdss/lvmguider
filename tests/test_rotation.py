#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-28
# @Filename: test_rotation.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

from types import SimpleNamespace

from typing import Any

import numpy
import pytest
from pytest_mock import MockerFixture

from lvmguider import config
from lvmguider.actor.actor import LVMGuiderActor
from lvmguider.guider import Guider
from lvmguider.maskbits import GuiderStatus


ACQUIRING = GuiderStatus.ACQUIRING | GuiderStatus.DRIFTING
GUIDING = GuiderStatus.GUIDING

KM = "lvm.sci.km"
PWI = "lvm.sci.pwi"


@pytest.fixture()
def rot_config(mocker: MockerFixture):
    """Sets the rotation options, which can be modified by the test."""

    values = {
        "has_kmirror": True,
        "acquire_in_rot": True,
        "guide_in_rot": True,
        "min_rot_correction": 0.01,
        "max_rot_correction": 5,
        "pa_tolerance": 0.012,
        "guide_tolerance": 1,
        "revert_to_acquistion_threshold": 2,
        "apply_guider_corrections": True,
    }
    mocker.patch.dict(config, values)

    return config


@pytest.fixture()
def guider(rot_config, mocker: MockerFixture):
    """A guider in acquisition mode with a mocked actor."""

    command = mocker.MagicMock()
    command.send_command = mocker.AsyncMock()
    command.send_command.return_value.status.did_fail = False

    # The actor sets _status or status depending on whether it needs to report it.
    actor = _MockActor()
    actor.config = rot_config
    actor.cameras = mocker.MagicMock()
    command.actor = actor

    return Guider(command, (0.0, 10.0, 0.0))


class _MockActor(SimpleNamespace):
    telescope = "sci"
    _status = ACQUIRING

    @property
    def status(self):
        return self._status

    @status.setter
    def status(self, value: GuiderStatus):
        self._status = value


def get_actors(guider: Guider) -> list[str]:
    """Returns the actors that were commanded, in order."""

    send_command: Any = guider.command.send_command  # An AsyncMock

    return [call.args[0] for call in send_command.call_args_list]


@pytest.mark.parametrize(
    "has_kmirror,acquire_in_rot,guide_in_rot,status,expected",
    [
        (True, True, False, ACQUIRING, True),
        (True, True, False, GUIDING, False),
        (True, False, True, ACQUIRING, False),
        (True, False, True, GUIDING, True),
        (True, False, False, ACQUIRING, False),
        (True, False, False, GUIDING, False),
        (True, True, True, GuiderStatus.IDLE, False),
        (False, True, True, ACQUIRING, False),
        (False, True, True, GUIDING, False),
    ],
)
def test_should_guide_in_rot(
    guider: Guider,
    has_kmirror: bool,
    acquire_in_rot: bool,
    guide_in_rot: bool,
    status: GuiderStatus,
    expected: bool,
):
    guider.config["has_kmirror"] = has_kmirror
    guider.config["acquire_in_rot"] = acquire_in_rot
    guider.config["guide_in_rot"] = guide_in_rot
    guider.command.actor.status = status

    assert guider._should_guide_in_rot() is expected


@pytest.mark.parametrize("off_rot", [-1.0, 0.0, 0.005, 5.5, numpy.nan])
async def test_rotation_not_applied(guider: Guider, off_rot: float):
    _, motax, rot = await guider.offset_telescope(1, 2, off_rot, use_motor_axes=True)

    assert get_actors(guider) == [PWI]
    assert motax.tolist() == [1, 2]
    assert rot == 0.0


@pytest.mark.parametrize(
    "off_rot,status,warns",
    [
        (-0.5, ACQUIRING, True),
        (-0.5, GUIDING, False),
        (-0.01, ACQUIRING, False),  # Within the tolerance.
        (0.0, ACQUIRING, False),
    ],
)
async def test_negative_rotation_warning(
    guider: Guider,
    off_rot: float,
    status: GuiderStatus,
    warns: bool,
):
    guider.command.actor.status = status

    await guider.offset_telescope(1, 2, off_rot, use_motor_axes=True)

    command: Any = guider.command
    assert command.warning.called is warns
    assert command.debug.called is not warns
    assert get_actors(guider) == [PWI]


@pytest.mark.parametrize("status", [ACQUIRING, GUIDING])
async def test_rotation_applied_before_translation(
    guider: Guider,
    status: GuiderStatus,
):
    guider.command.actor.status = status

    _, motax, rot = await guider.offset_telescope(1, 2, 0.5, use_motor_axes=True)

    assert get_actors(guider) == [KM]
    assert motax.tolist() == [0, 0]
    assert rot == 0.5


async def test_rotation_and_translation_at_once(guider: Guider):
    _, motax, rot = await guider.offset_telescope(
        1,
        2,
        0.5,
        use_motor_axes=True,
        apply_all_at_once=True,
    )

    assert get_actors(guider) == [KM, PWI]
    assert motax.tolist() == [1, 2]
    assert rot == 0.5


@pytest.mark.parametrize(
    "acquire_in_rot,offset_pa,guiding",
    [
        (True, 0.005, True),
        (True, 0.5, False),
        (True, -0.5, True),  # Negative corrections cannot be applied.
        (True, numpy.nan, False),
        (False, 0.5, True),
        (False, numpy.nan, True),
    ],
)
async def test_pa_convergence(
    guider: Guider,
    mocker: MockerFixture,
    acquire_in_rot: bool,
    offset_pa: float,
    guiding: bool,
):
    guider.config["acquire_in_rot"] = acquire_in_rot

    solution = SimpleNamespace(
        n_cameras_solved=2,
        solutions=[],
        sources=mocker.MagicMock(),
        solved=True,
        separation=0.1,
        pointing=(0.0, 10.0),
        pa=180.0,
        zero_point=-23.0,
    )
    offset = ((0.1, 0.0), (0.1, 0.0), offset_pa)

    mocker.patch("lvmguider.guider.GuiderSolution", return_value=solution)
    mocker.patch("lvmguider.guider.wcs_from_gaia")
    mocker.patch.object(guider, "calculate_offset", return_value=offset)
    mocker.patch.object(guider, "update_fits")
    guider.cameras.expose = mocker.AsyncMock(return_value=([], 1, []))

    await guider.guide_one()

    assert guider.is_guiding() is guiding
    assert guider.is_acquiring() is not guiding


async def test_guide_starts_acquiring(actor: LVMGuiderActor, mocker: MockerFixture):
    status: list[GuiderStatus] = []

    async def guide_one(*args, **kwargs):
        status.append(actor.status)

    mocker.patch("lvmguider.actor.commands.guide.wait_until_cameras_are_idle")
    mocker.patch.object(actor.cameras, "reset_seqno")
    mocker.patch.object(Guider, "guide_one", side_effect=guide_one)

    command = await actor.invoke_mock_command("guide 0 10 --one")
    await command

    assert command.status.did_succeed
    assert len(status) == 1
    assert status[0] & GuiderStatus.ACQUIRING
    assert not status[0] & GuiderStatus.GUIDING
    assert actor.status == GuiderStatus.IDLE
