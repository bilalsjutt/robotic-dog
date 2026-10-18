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

# --- Gamepad -----------------------------------------------------------------
# pygame indices for the clone PS3 pad. PLACEHOLDERS until probed with
#   uv run python -m robotic_dog_assets.probe_gamepad
# and record the mapping in README.md.
AXIS_X_VEL = 1  # left stick vertical
AXIS_Y_VEL = 0  # left stick horizontal
AXIS_YAW_VEL = 2  # right stick horizontal
# Sign flips so that stick up = forward, stick left = strafe left / turn left.
INVERT_X_VEL = True
INVERT_Y_VEL = True
INVERT_YAW_VEL = True

BUTTON_RESET = 0
BUTTON_PAUSE = 9
BUTTON_QUIT = 8
BUTTON_CAMERA = 3

# The clone pad drifts at rest; without a deadzone the robot creeps on its own.
DEADZONE = 0.12
