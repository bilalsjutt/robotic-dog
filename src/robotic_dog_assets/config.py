"""Paths, constants, command limits and controller mapping for the Go1 demo."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_PATH = PROJECT_ROOT / "go1_policy"

# The Playground environment the policy was trained on.
ENV_NAME = "Go1JoystickFlatTerrain"
# The default "warp" implementation needs CUDA; this machine is CPU only.
ENV_IMPL = "jax"

# Command limits are not hardcoded: model.command_limits() reads them from the
# installed env config (command_config.a), so they match training.

# Viewer shadow map size. The training XML asks for 8192, which takes ~20 ms a
# frame on this laptop's integrated GPU and drags the loop below 50 Hz (4096
# still gave ~46 Hz in the apartment).
# Rendering only; physics is unaffected.
SHADOW_SIZE = 2048

# --- Fall recovery -------------------------------------------------------------
# The policy cannot get up (that needs its own training run), so once the robot
# has been down this long it is stood back up where it fell.
DOWN_UPRIGHTNESS = 0.5  # Trunk z-axis . world up below this (tilted > 60 deg).
DOWN_HEIGHT = 0.15  # Or trunk lower than this (m); it walks at ~0.28.
STAND_UP_DELAY = 1.5  # Seconds down before standing up.

# --- Gamepad -----------------------------------------------------------------
# pygame indices for an Xbox 360 pad (xpad driver, standard SDL layout):
#   axes:    0 LX, 1 LY, 2 LT, 3 RX, 4 RY, 5 RT   (triggers rest at -1)
#   buttons: 0 A, 1 B, 2 X, 3 Y, 4 LB, 5 RB, 6 Back, 7 Start, 8 Guide, 9 LS, 10 RS
# For another pad, probe with
#   uv run python -m robotic_dog_assets.probe_gamepad
# and record the mapping in README.md.
AXIS_X_VEL = 1  # left stick vertical
AXIS_Y_VEL = 0  # left stick horizontal
AXIS_YAW_VEL = 3  # right stick horizontal
# SDL reports stick up / left as negative; flip so up = forward, left = strafe
# left / turn left (positive y and yaw, as in the robot frame).
INVERT_X_VEL = True
INVERT_Y_VEL = True
INVERT_YAW_VEL = True

BUTTON_RESET = 6  # Back
BUTTON_PAUSE = 7  # Start
BUTTON_CAMERA = 3  # Y: cycle tracking / overhead / corner / free camera
# No quit button: an accidental press would end the demo. Close the window.

# Pads drift at rest; without a deadzone the robot creeps on its own.
DEADZONE = 0.12

# --- Keyboard fallback ---------------------------------------------------------
# GLFW key codes. The viewer's callback fires on press only (no release), so keys
# nudge a latched command. Every letter and digit already toggles something in
# the MuJoCo viewer (render flags, geom groups), so only spare keys are used.
KEY_FORWARD = 265  # Up arrow
KEY_BACKWARD = 264  # Down arrow
KEY_TURN_LEFT = 263  # Left arrow
KEY_TURN_RIGHT = 262  # Right arrow
KEY_STRAFE_LEFT = 268  # Home
KEY_STRAFE_RIGHT = 269  # End
KEY_STOP = 257  # Enter
KEY_RESET = 261  # Delete
KEY_CAMERA = 260  # Insert
STEP_X_VEL = 0.25
STEP_Y_VEL = 0.2
STEP_YAW_VEL = 0.3
