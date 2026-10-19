"""Operator input: gamepad (pygame) with a keyboard fallback.

Both produce a command (x_vel, y_vel, yaw_vel) clamped to the trained range,
plus one-shot events ("reset", "pause", "camera", "assist", "rays", "obstacle",
"abort", "handstand", and push-to-talk: "talk_start" / "talk_end" from the pad,
"talk_toggle" from the keyboard). If the pad is unplugged
mid-demo, input falls back to the keyboard; plugging it back in resumes it.
"""

import os
import threading

import numpy as np

from robotic_dog_assets import config

# No pygame window exists, so SDL must deliver pad events without focus.
os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def apply_deadzone(value: float, deadzone: float = config.DEADZONE) -> float:
    """Zero inside the deadzone, rescaled so output still spans -1..1."""
    if abs(value) < deadzone:
        return 0.0
    return float(np.sign(value) * (abs(value) - deadzone) / (1.0 - deadzone))


class KeyboardInput:
    """Latched command driven by the viewer's key callback (viewer thread)."""

    def __init__(self, limits: np.ndarray):
        self._limits = limits
        self._command = np.zeros(3)
        self._events: list[str] = []
        self._lock = threading.Lock()
        self._steps = {
            config.KEY_FORWARD: (0, config.STEP_X_VEL),
            config.KEY_BACKWARD: (0, -config.STEP_X_VEL),
            config.KEY_STRAFE_LEFT: (1, config.STEP_Y_VEL),
            config.KEY_STRAFE_RIGHT: (1, -config.STEP_Y_VEL),
            config.KEY_TURN_LEFT: (2, config.STEP_YAW_VEL),
            config.KEY_TURN_RIGHT: (2, -config.STEP_YAW_VEL),
        }
        self._key_events = {
            config.KEY_CAMERA: "camera",
            config.KEY_ASSIST: "assist",
            config.KEY_RAYS: "rays",
            config.KEY_OBSTACLE: "obstacle",
            config.KEY_TALK: "talk_toggle",
            config.KEY_HANDSTAND: "handstand",
        }

    def key_callback(self, keycode: int) -> None:
        with self._lock:
            if keycode in self._steps:
                axis, step = self._steps[keycode]
                self._command[axis] = np.clip(
                    self._command[axis] + step, -self._limits[axis], self._limits[axis]
                )
            elif keycode == config.KEY_STOP:
                self._command[:] = 0.0
                self._events.append("abort")
            elif keycode == config.KEY_RESET:
                self._command[:] = 0.0
                self._events.append("reset")
            elif keycode in self._key_events:
                self._events.append(self._key_events[keycode])

    def stop(self) -> None:
        with self._lock:
            self._command[:] = 0.0

    def poll(self) -> tuple[np.ndarray, list[str]]:
        with self._lock:
            events, self._events = self._events, []
            return self._command.copy(), events


class GamepadInput:
    """Reads the first connected joystick via pygame; handles hotplug."""

    _BUTTON_EVENTS = {
        config.BUTTON_RESET: "reset",
        config.BUTTON_PAUSE: "pause",
        config.BUTTON_CAMERA: "camera",
        config.BUTTON_ASSIST: "assist",
        config.BUTTON_RAYS: "rays",
        config.BUTTON_OBSTACLE: "obstacle",
        config.BUTTON_ABORT: "abort",
        config.BUTTON_TALK: "talk_start",
        config.BUTTON_HANDSTAND: "handstand",
    }

    def __init__(self, limits: np.ndarray):
        import pygame

        self._pygame = pygame
        self._limits = limits
        self._axes = (config.AXIS_X_VEL, config.AXIS_Y_VEL, config.AXIS_YAW_VEL)
        self._signs = np.array([
            -1.0 if config.INVERT_X_VEL else 1.0,
            -1.0 if config.INVERT_Y_VEL else 1.0,
            -1.0 if config.INVERT_YAW_VEL else 1.0,
        ])
        pygame.joystick.init()
        pygame.display.init()  # Needed for the event queue; opens no window.
        self.joystick = None
        self._connect_first()

    @property
    def connected(self) -> bool:
        return self.joystick is not None

    @property
    def name(self) -> str:
        return self.joystick.get_name() if self.joystick else "none"

    def _connect_first(self) -> None:
        if self._pygame.joystick.get_count() > 0:
            self.joystick = self._pygame.joystick.Joystick(0)

    def poll(self) -> tuple[np.ndarray | None, list[str]]:
        """Command from the sticks, or None when no pad is connected."""
        pygame = self._pygame
        events = []
        for event in pygame.event.get():
            if event.type == pygame.JOYDEVICEADDED and self.joystick is None:
                self.joystick = pygame.joystick.Joystick(event.device_index)
                print(f"gamepad connected: {self.name}")
            elif event.type == pygame.JOYDEVICEREMOVED and self.joystick is not None:
                if event.instance_id == self.joystick.get_instance_id():
                    print("gamepad disconnected: falling back to keyboard")
                    self.joystick = None
            elif event.type == pygame.JOYBUTTONDOWN and event.button in self._BUTTON_EVENTS:
                events.append(self._BUTTON_EVENTS[event.button])
            elif event.type == pygame.JOYBUTTONUP and event.button == config.BUTTON_TALK:
                events.append("talk_end")
        if self.joystick is None:
            return None, events

        raw = np.array([
            apply_deadzone(self.joystick.get_axis(axis)) for axis in self._axes
        ])
        command = np.clip(raw * self._signs * self._limits, -self._limits, self._limits)
        return command, events


class OperatorInput:
    """Gamepad when connected, otherwise keyboard."""

    def __init__(self, limits: np.ndarray, use_gamepad: bool = True):
        self.keyboard = KeyboardInput(limits)
        self.gamepad = GamepadInput(limits) if use_gamepad else None
        self._was_gamepad = False

    @property
    def source(self) -> str:
        if self.gamepad is not None and self.gamepad.connected:
            return f"gamepad ({self.gamepad.name})"
        return "keyboard"

    def poll(self) -> tuple[np.ndarray, list[str]]:
        key_command, events = self.keyboard.poll()
        if self.gamepad is None:
            return key_command, events
        pad_command, pad_events = self.gamepad.poll()
        events += pad_events
        if pad_command is not None:
            self._was_gamepad = True
            return pad_command, events
        if self._was_gamepad:
            # Pad just vanished: stop rather than resume a stale keyboard latch.
            self._was_gamepad = False
            self.keyboard.stop()
            key_command[:] = 0.0
        return key_command, events
