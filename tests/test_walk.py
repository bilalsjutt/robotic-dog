"""Headless closed-loop check of the Phase 1 definition of done."""

import mujoco
import numpy as np
import pytest

from robotic_dog_assets import model
from robotic_dog_assets.controller import Controller
from robotic_dog_assets.policy import Policy

SECONDS = 30.0


@pytest.fixture(scope="module")
def controller():
    mj_model = model.load_model()
    return Controller(mj_model, mujoco.MjData(mj_model), Policy())


def _run(controller, command, seconds=SECONDS):
    controller.reset()
    command = np.asarray(command, dtype=np.float32)
    local_linvel, gyro = [], []
    for _ in range(int(seconds / model.ctrl_dt())):
        controller.apply(controller.compute_ctrl(command))
        assert not controller.has_fallen(), f"fell at t={controller.mj_data.time:.2f}s"
        local_linvel.append(controller.mj_data.sensor("local_linvel").data.copy())
        gyro.append(controller.mj_data.sensor("gyro").data.copy())
    # Skip the first 2 s (acceleration from standstill).
    skip = int(2.0 / model.ctrl_dt())
    return np.mean(local_linvel[skip:], axis=0), np.mean(gyro[skip:], axis=0)


def test_walks_forward_30s(controller):
    linvel, _ = _run(controller, [1.0, 0.0, 0.0])
    assert linvel[0] == pytest.approx(1.0, abs=0.2)
    assert abs(linvel[1]) < 0.2


@pytest.mark.parametrize(
    "command",
    [[-1.0, 0.0, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 1.0], [0.8, 0.0, 0.8]],
    ids=["backward", "strafe", "turn", "forward+turn"],
)
def test_tracks_commands(controller, command):
    linvel, gyro = _run(controller, command, seconds=8.0)
    np.testing.assert_allclose(linvel[:2], command[:2], atol=0.25)
    assert gyro[2] == pytest.approx(command[2], abs=0.25)


def test_stands_still_on_zero_command(controller):
    linvel, gyro = _run(controller, [0.0, 0.0, 0.0], seconds=8.0)
    assert np.linalg.norm(linvel[:2]) < 0.1
    assert abs(gyro[2]) < 0.1
