"""Phase 6b (PHASE6B_GETUP.md): automatic fall recovery with the get-up policy.

The controller is driven exactly as the demo loop drives it: compute_ctrl,
apply, then watch_fall once per tick.
"""

import mujoco
import numpy as np
import pytest

from robotic_dog_assets import config, model, scene
from robotic_dog_assets.controller import (
    GETUP,
    HANDSTAND,
    RECOVERED,
    RECOVERING,
    RECOVERY_FAILED,
    WALK,
    Controller,
)
from robotic_dog_assets.policy import Policy

STILL = np.zeros(3, np.float32)
FORWARD = np.array([0.6, 0.0, 0.3], np.float32)
DT = 0.02


def _quat(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis]


FALLS = {
    "on its back": _quat([1, 0, 0], np.pi),
    "on its left side": _quat([1, 0, 0], np.pi / 2),
    "on its right side": _quat([1, 0, 0], -np.pi / 2),
    "nose down": _quat([0, 1, 0], np.pi / 2),
    "tail down": _quat([0, 1, 0], -np.pi / 2),
    "twisted": _quat([1, 1, 0], 2.3),
}


@pytest.fixture(scope="module")
def policies():
    return (
        Policy(),
        Policy(config.HANDSTAND_POLICY_PATH, config.HANDSTAND_ENV_NAME),
        Policy(config.GETUP_POLICY_PATH, config.GETUP_ENV_NAME),
    )


@pytest.fixture(scope="module", params=["flat", "apartment", "house"])
def controller(request, policies):
    mj_model = scene.load_scene(request.param)
    return Controller(mj_model, mujoco.MjData(mj_model), *policies)


def _tick(controller, command=STILL):
    controller.apply(controller.compute_ctrl(command))
    return controller.watch_fall()


def _run(controller, seconds, command=STILL):
    events = []
    for _ in range(round(seconds / DT)):
        event = _tick(controller, command)
        if event:
            events.append((event, controller.mj_data.time))
    return events


def _drop(controller, quat, joints=None):
    """Throw the robot down from 0.4 m in this orientation."""
    controller.reset()
    d = controller.mj_data
    d.qpos[2] = 0.4
    d.qpos[3:7] = quat
    if joints is not None:
        d.qpos[7:] = joints
    mujoco.mj_forward(controller.mj_model, d)


def test_getup_policy_shape_and_latency(policies):
    getup = policies[2]
    assert getup.obs_size == 42
    obs = np.zeros(42, np.float32)
    for _ in range(200):
        action = getup.act(obs)
    assert action.shape == (12,)
    assert np.percentile(getup.latencies[-200:], 95) < model.ctrl_dt() / 4


def test_ctrl_dt_matches():
    assert model.ctrl_dt() == DT


def test_getup_targets_offset_the_current_joints(controller):
    _drop(controller, FALLS["on its back"])
    controller.switch(GETUP)
    np.testing.assert_array_equal(controller.mj_data.ctrl, controller.mj_data.qpos[7:])
    for _ in range(3):
        controller.apply(controller.compute_ctrl(STILL))
    joints = controller.mj_data.qpos[7:].copy()
    ctrl = controller.compute_ctrl(STILL)
    np.testing.assert_allclose(ctrl, joints + controller._last_action * 0.5, atol=1e-6)


def test_full_body_collisions_only_in_getup(controller):
    m = controller.mj_model
    calf = m.body("FR_calf").id
    controller.reset()
    walking = m.geom_conaffinity.copy(), m.body_conaffinity.copy()
    controller.switch(GETUP)
    assert m.body_conaffinity[calf] and m.body_contype[calf]
    controller.switch(WALK)
    np.testing.assert_array_equal(m.geom_conaffinity, walking[0])
    np.testing.assert_array_equal(m.body_conaffinity, walking[1])


@pytest.mark.parametrize("fall", FALLS)
def test_recovers_and_walks_away(controller, fall):
    _drop(controller, FALLS[fall])
    events = _run(controller, 12.0)
    names = [e for e, _ in events]
    assert names[:2] == [RECOVERING, RECOVERED], events
    assert controller.mode.name == WALK
    assert controller.recovery_time < 6.0, controller.recovery_time
    _run(controller, 3.0, FORWARD)
    assert controller.mode.name == WALK and not controller.is_down()
    assert controller.mj_data.qpos[2] > 0.25


def test_recovers_from_random_falls(controller):
    rng = np.random.default_rng(7)
    m = controller.mj_model
    for _ in range(6):
        quat = rng.normal(size=4)
        _drop(controller, quat / np.linalg.norm(quat), rng.uniform(*m.jnt_range[1:].T))
        events = [e for e, _ in _run(controller, 12.0)]
        # Some drops land on the feet: nothing to recover from.
        assert events in ([], [RECOVERING, RECOVERED]), events
        assert controller.mode.name == WALK and controller.mj_data.qpos[2] > 0.22


def test_no_trigger_while_walking(controller):
    controller.reset()
    events = _run(controller, 4.0, FORWARD)
    assert events == [] and controller.mode.name == WALK


def test_waits_out_the_entry_dwell(controller):
    """A brief tilt does not trigger: the condition must hold for ENTER_DELAY."""
    _drop(controller, FALLS["on its back"])
    ticks = 0
    while (event := _tick(controller)) is None:
        ticks += 1
    assert event == RECOVERING
    assert ticks * DT >= config.GETUP_ENTER_DELAY - DT


def test_no_flapping_after_recovery(controller):
    """After RECOVERED, standing still for several seconds causes no new events."""
    _drop(controller, FALLS["on its left side"])
    events = _run(controller, 12.0)
    assert [e for e, _ in events] == [RECOVERING, RECOVERED]
    assert _run(controller, 3.0) == []


def test_walker_gets_zero_command_while_settling(controller):
    _drop(controller, FALLS["nose down"])
    while _tick(controller) != RECOVERED:
        pass
    assert controller.settling
    controller.compute_ctrl(np.array([1.0, 0, 0], np.float32))
    np.testing.assert_array_equal(
        controller.mode.observe(controller.mj_model, controller.mj_data,
                                controller._lagged_action, STILL)[-3:], STILL)


def test_suppressed_in_handstand(controller):
    """The handstand is tilted on purpose; get-up must not fight it."""
    controller.reset()
    _run(controller, 1.0)
    controller.switch(HANDSTAND)
    for _ in range(round(3.0 / DT)):
        controller.apply(controller.compute_ctrl(STILL))
        assert controller.watch_fall() is None
        assert controller.mode.name == HANDSTAND


def test_handstand_refused_while_recovering(controller):
    _drop(controller, FALLS["on its back"])
    while _tick(controller) != RECOVERING:
        pass
    assert "recovering" in controller.handstand_refusal()


def test_failsafe_gives_up_and_stands_by_teleport(controller, monkeypatch):
    """Pinned down: a robot that cannot recover times out instead of thrashing."""
    _drop(controller, FALLS["on its back"])
    while _tick(controller) != RECOVERING:
        pass
    monkeypatch.setattr(config, "GETUP_TIMEOUT", 1.0)
    monkeypatch.setattr(config, "GETUP_ROLLED_ERROR", -1.0)  # Never "rolled".
    events = [e for e, _ in _run(controller, 1.5)]
    assert events == [RECOVERY_FAILED]
    assert controller.mode.name == WALK and not controller.is_down()


def test_reset_leaves_getup(controller):
    _drop(controller, FALLS["on its back"])
    while _tick(controller) != RECOVERING:
        pass
    controller.reset()
    assert controller.mode.name == WALK and controller._stand_targets is None
    assert _run(controller, 1.0) == []


def test_handstand_then_fall_then_getup_then_walk(controller):
    """The demo sequence: handstand, leave it (the walker usually falls), the
    robot gets itself up and walks on. Ticks as run_demo does."""
    controller.reset()
    _run(controller, 1.0)
    assert controller.handstand_refusal() is None
    controller.switch(HANDSTAND)
    for _ in range(round(4.0 / DT)):
        controller.apply(controller.compute_ctrl(STILL))
        assert not controller.handstand_fallen()
        assert controller.watch_fall() is None
    assert controller.mj_data.qpos[2] > 0.35  # Up on its front feet.
    controller.switch(WALK)  # RS click / F12 again.
    events = [e for e, _ in _run(controller, 12.0)]
    assert events in ([], [RECOVERING, RECOVERED]), events
    _run(controller, 3.0, FORWARD)
    assert controller.mode.name == WALK and not controller.is_down()
    assert controller.mj_data.qpos[2] > 0.25
