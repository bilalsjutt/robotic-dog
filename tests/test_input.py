import numpy as np
import pytest

from robotic_dog_assets import config
from robotic_dog_assets.gamepad import KeyboardInput, OperatorInput, apply_deadzone

LIMITS = np.array([1.5, 0.8, 1.2])


def test_deadzone():
    assert apply_deadzone(config.DEADZONE * 0.9) == 0.0
    assert apply_deadzone(1.0) == pytest.approx(1.0)
    assert apply_deadzone(-1.0) == pytest.approx(-1.0)
    assert 0.0 < apply_deadzone(config.DEADZONE + 0.05) < 0.1


def test_keyboard_latches_and_clamps():
    keyboard = KeyboardInput(LIMITS)
    for _ in range(20):
        keyboard.key_callback(config.KEY_FORWARD)
    keyboard.key_callback(config.KEY_TURN_LEFT)
    keyboard.key_callback(config.KEY_STRAFE_RIGHT)
    command, events = keyboard.poll()
    np.testing.assert_allclose(
        command, [1.5, -config.STEP_Y_VEL, config.STEP_YAW_VEL]
    )
    assert events == []

    keyboard.key_callback(config.KEY_STOP)
    np.testing.assert_array_equal(keyboard.poll()[0], 0.0)


def test_keyboard_reset_event_fires_once():
    keyboard = KeyboardInput(LIMITS)
    keyboard.key_callback(config.KEY_FORWARD)
    keyboard.key_callback(config.KEY_RESET)
    command, events = keyboard.poll()
    assert events == ["reset"]
    np.testing.assert_array_equal(command, 0.0)
    assert keyboard.poll()[1] == []


def test_keyboard_only_mode():
    operator = OperatorInput(LIMITS, use_gamepad=False)
    assert operator.source == "keyboard"
    operator.keyboard.key_callback(config.KEY_FORWARD)
    np.testing.assert_allclose(operator.poll()[0], [config.STEP_X_VEL, 0, 0])


def test_gamepad_at_rest_is_zero_command():
    """Needs a pad plugged in; skipped otherwise. Sticks must be untouched."""
    operator = OperatorInput(LIMITS)
    if not operator.gamepad.connected:
        pytest.skip("no gamepad connected")
    command, _ = operator.poll()
    np.testing.assert_array_equal(command, 0.0)
    assert np.all(np.abs(command) <= LIMITS)


def test_keyboard_camera_event():
    keyboard = KeyboardInput(LIMITS)
    keyboard.key_callback(config.KEY_CAMERA)
    command, events = keyboard.poll()
    assert events == ["camera"]
    np.testing.assert_array_equal(command, 0.0)


def test_keyboard_talk_event():
    keyboard = KeyboardInput(LIMITS)
    keyboard.key_callback(config.KEY_TALK)
    assert keyboard.poll()[1] == ["talk_toggle"]


def test_handstand_event_from_key_and_button():
    from robotic_dog_assets.gamepad import GamepadInput

    keyboard = KeyboardInput(LIMITS)
    keyboard.key_callback(config.KEY_HANDSTAND)
    assert keyboard.poll()[1] == ["handstand"]
    assert GamepadInput._BUTTON_EVENTS[config.BUTTON_HANDSTAND] == "handstand"
    # Its own button and key: nothing else is bound to them.
    buttons = [v for k, v in vars(config).items() if k.startswith("BUTTON_")]
    keys = [v for k, v in vars(config).items() if k.startswith("KEY_")]
    assert buttons.count(config.BUTTON_HANDSTAND) == 1
    assert keys.count(config.KEY_HANDSTAND) == 1
