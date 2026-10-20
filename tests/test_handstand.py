"""Phase 6 (PHASE6_HANDSTAND.md): the handstand policy in the demo's own model,
switched in and out by the controller."""

import mujoco
import numpy as np
import pytest

from robotic_dog_assets import config, model, scene
from robotic_dog_assets.controller import GETUP, HANDSTAND, WALK, Controller
from robotic_dog_assets.policy import Policy

STILL = np.zeros(3, np.float32)


@pytest.fixture(scope="module")
def policies():
    return Policy(), Policy(config.HANDSTAND_POLICY_PATH, config.HANDSTAND_ENV_NAME)


@pytest.fixture(scope="module")
def controller(policies):
    house = scene.build_house()
    return Controller(house, mujoco.MjData(house), *policies)


def _tick(controller, command=STILL):
    controller.apply(controller.compute_ctrl(command))


def _nose_down(controller) -> float:
    d = controller.mj_data
    return -d.site_xmat[controller.mj_model.site("imu").id].reshape(3, 3)[2, 0]


def _settle(controller, seconds=1.0):
    controller.reset()
    for _ in range(int(seconds / model.ctrl_dt())):
        _tick(controller)


def test_handstand_policy_shape_and_latency(policies):
    hand = policies[1]
    assert hand.obs_size == 45
    obs = np.zeros(45, np.float32)
    for _ in range(200):
        action = hand.act(obs)
    assert action.shape == (12,)
    assert np.percentile(hand.latencies[-200:], 95) < model.ctrl_dt() / 4


def test_starts_in_walk_mode(controller):
    controller.reset()
    assert controller.mode.name == WALK and controller.mode.takes_command
    assert not controller.modes[HANDSTAND].takes_command


def test_switch_sets_home_targets_and_clears_actions(controller):
    _settle(controller)
    _tick(controller, np.array([0.5, 0, 0], np.float32))
    assert not np.allclose(controller.mj_data.ctrl, controller.default_pose)
    controller.switch(HANDSTAND)
    np.testing.assert_array_equal(controller.mj_data.ctrl, controller.default_pose)
    assert not controller._last_action.any() and not controller._lagged_action.any()


def test_handstand_targets_are_incremental(controller, policies):
    _settle(controller)
    controller.switch(HANDSTAND)
    for _ in range(5):
        _tick(controller)
    before = controller.mj_data.ctrl.copy()
    ctrl = controller.compute_ctrl(STILL)
    np.testing.assert_allclose(ctrl, before + controller._last_action * 0.3, atol=1e-6)


def test_refused_while_moving(controller):
    _settle(controller)
    for _ in range(int(1.0 / model.ctrl_dt())):  # Turning on the spot: nothing to bump into.
        _tick(controller, np.array([0, 0, 1.0], np.float32))
    assert "stand still" in (controller.handstand_refusal() or "allowed")


def test_refused_while_not_upright(controller):
    _settle(controller)
    d = controller.mj_data
    tilt = np.radians(40)
    d.qpos[3:7] = [np.cos(tilt / 2), np.sin(tilt / 2), 0, 0]
    d.qvel[:] = 0
    mujoco.mj_forward(controller.mj_model, d)
    assert "not upright" in controller.handstand_refusal()


def test_rears_up_and_holds(controller):
    """Definition of done: from standing still, up into a handstand, held."""
    _settle(controller)
    assert controller.handstand_refusal() is None
    controller.switch(HANDSTAND)
    for _ in range(int(3.0 / model.ctrl_dt())):
        _tick(controller)
    heights, nose = [], []
    for _ in range(int(10.0 / model.ctrl_dt())):
        _tick(controller)
        assert not controller.handstand_fallen(), f"fell at t={controller.mj_data.time:.1f}s"
        heights.append(controller.mj_data.qpos[2])
        nose.append(_nose_down(controller))
    assert min(heights) > 0.35 and min(nose) > 0.9
    assert controller.mode.name == HANDSTAND


def test_back_to_walking_does_not_freeze(controller):
    """Leaving mid-handstand: the walker recovers or falls, and the tick keeps running."""
    _settle(controller)
    controller.switch(HANDSTAND)
    for _ in range(int(4.0 / model.ctrl_dt())):
        _tick(controller)
    controller.switch(WALK)
    assert not controller._last_action.any()
    for _ in range(int(5.0 / model.ctrl_dt())):
        ctrl = controller.compute_ctrl(STILL)
        assert np.all(np.isfinite(ctrl))
        controller.apply(ctrl)
    if controller.is_down():  # The demo's fall recovery then stands it up.
        controller.stand_up()
        assert controller.mode.name == WALK and not controller.is_down()


def _pose(controller, height, upright=True):
    d = controller.mj_data
    d.qpos[2] = height
    d.qpos[3:7] = [1, 0, 0, 0] if upright else [0, 1, 0, 0]
    mujoco.mj_forward(controller.mj_model, d)


def test_fallen_needs_half_a_second_with_hysteresis(controller):
    controller.reset()
    controller.switch(HANDSTAND)
    delay = round(config.HANDSTAND_FALLEN_DELAY / model.ctrl_dt())
    # Hovering across the lower threshold: ticks in the band (0.2-0.25 m) neither
    # count nor reset, so the low ticks add up instead of restarting the timer...
    for tick in range(2 * delay):
        _pose(controller, 0.19 if tick % 2 else 0.22)
        fallen = controller.handstand_fallen()
        assert fallen == (tick == 2 * delay - 1), tick
    # ...while getting clearly back up resets it.
    controller.switch(HANDSTAND)
    for _ in range(delay - 1):
        _pose(controller, 0.1)
        assert not controller.handstand_fallen()
    _pose(controller, 0.4)
    assert not controller.handstand_fallen()
    _pose(controller, 0.1)
    assert not controller.handstand_fallen()


def test_flipped_counts_as_fallen(controller):
    controller.reset()
    controller.switch(HANDSTAND)
    for _ in range(round(config.HANDSTAND_FALLEN_DELAY / model.ctrl_dt())):
        _pose(controller, 0.4, upright=False)
        fallen = controller.handstand_fallen()
    assert fallen


def test_walking_controller_without_handstand(policies):
    m = model.load_model()
    controller = Controller(m, mujoco.MjData(m), policies[0])
    assert set(controller.modes) == {WALK}
    assert controller.handstand_refusal() == "no handstand policy loaded"


def test_hud_names_the_policy_and_what_is_suspended():
    from robotic_dog_assets.navigation import Status
    from robotic_dog_assets.run_demo import SUSPENDED, overlay

    def top_left(policy, recovery=""):
        texts = overlay("gamepad", STILL, False, "tracking", False, True, True, 3.0,
                        Status(), "", None, policy, recovery)
        labels, values = texts[0][2].split("\n"), texts[0][3].split("\n")
        return dict(zip(labels, values))

    walk, hand = top_left(WALK), top_left(HANDSTAND)
    assert walk["POLICY"] == "WALK" and walk["assist"] == "ON"
    assert hand["POLICY"] == "HANDSTAND"
    assert hand["assist"] == SUSPENDED[HANDSTAND] and hand["nav"] == SUSPENDED[HANDSTAND]
    assert "no command" in hand["input"]
    getup = top_left(GETUP, "rolling upright")
    assert getup["POLICY"] == "RECOVERING" and "rolling upright" in getup["input"]
    assert getup["assist"] == SUSPENDED[GETUP] and getup["nav"] == SUSPENDED[GETUP]
