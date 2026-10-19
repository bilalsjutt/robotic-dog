"""Paths, constants, command limits and controller mapping for the Go1 demo."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_PATH = PROJECT_ROOT / "go1_policy"

# The Playground environment the policy was trained on.
ENV_NAME = "Go1JoystickFlatTerrain"
# The second policy (PHASE6_HANDSTAND.md): a front-feet handstand, no command.
# The first run, not go1_handstand_finetuned: the fine-tune adds energy / power
# penalties for real motors (sim-to-real) and settles for standing. In simulation
# power costs nothing, and this one does a real handstand.
HANDSTAND_POLICY_PATH = PROJECT_ROOT / "go1_handstand_policy"
HANDSTAND_ENV_NAME = "Go1Handstand"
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

# --- Handstand mode (PHASE6_HANDSTAND.md) ----------------------------------------
# Entering is refused unless the robot stands still and upright, as at the
# training env's reset (home pose, |qvel| up to 0.5).
HANDSTAND_MAX_SPEED = 0.2  # m/s, trunk linear speed.
HANDSTAND_MAX_YAW_RATE = 0.4  # rad/s.
HANDSTAND_MIN_UPRIGHTNESS = 0.9  # Trunk z-axis . world up (tilt < ~25 deg).
# Leaving automatically: fallen (trunk below FALLEN_HEIGHT, or flipped past
# the nose-down pose as the training env's termination has it) for
# FALLEN_DELAY. The trunk starts the rear-up at 0.28 m and holds 0.43-0.62 m;
# lying down it is ~0.1-0.15 m. Hysteresis: the timer resets only once the
# trunk is back above RECOVERED_HEIGHT, so a robot hovering at the threshold
# cannot flap in and out.
HANDSTAND_FALLEN_HEIGHT = 0.2  # m
HANDSTAND_RECOVERED_HEIGHT = 0.25  # m
HANDSTAND_FLIPPED_UPRIGHTNESS = -0.25  # Trunk z-axis . world up; go1/handstand.py
HANDSTAND_FALLEN_DELAY = 0.5  # s

# --- Ray sensing and obstacle assist (PHASES.md, Phase 3) -------------------------
RAY_COUNT = 24
RAY_FAN_DEG = 120.0  # Rays span +/- this many degrees around the heading.
RAY_RANGE = 3.0  # Metres; "nothing hit" reads as this.

ASSIST_STRENGTH = 1.0  # Scales the assist's distances and gains; 0.5 gentle, 2 strong.
ASSIST_ON_AT_START = True
RAYS_ON_AT_START = True

# --- Voice and language commands (PHASES.md, Phase 5) ----------------------------------
# The key is read from the GROQ_API_KEY environment variable, or a line
# GROQ_API_KEY=... in a .env file at the project root (git-ignored). Without one,
# typed commands use the offline keyword fallback and voice is unavailable.
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
WHISPER_MODEL = "whisper-large-v3-turbo"
LLM_MODEL = "openai/gpt-oss-120b"
NETWORK_TIMEOUT = 4.0  # s, hard limit on each of the speech and LLM calls.


def groq_api_key() -> str | None:
    import os

    key = os.environ.get("GROQ_API_KEY")
    env_file = PROJECT_ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip().removeprefix("export ").strip() == "GROQ_API_KEY":
                key = value.strip().strip("'\"")
    return key or None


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
BUTTON_ASSIST = 0  # A: obstacle assist on/off
BUTTON_RAYS = 2  # X: ray drawing on/off
BUTTON_OBSTACLE = 1  # B: drop / remove a box in front of the robot
BUTTON_ABORT = 4  # LB: cancel the current navigation goal and the whole plan
BUTTON_TALK = 5  # RB: hold to talk, release to send
BUTTON_HANDSTAND = 10  # Right stick click: handstand on/off (every face button is taken)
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
KEY_STOP = 257  # Enter (also cancels a navigation goal)
KEY_RESET = 261  # Delete
KEY_CAMERA = 260  # Insert
# F1-F5 toggle viewer panels; F8-F10 are free (laptops may need Fn).
KEY_ASSIST = 297  # F8
KEY_RAYS = 298  # F9
KEY_OBSTACLE = 299  # F10
# F6 and F7 cycle viewer frames and labels; F11 is free. The callback has no
# release, so the key toggles: press to start talking, press again to send.
KEY_TALK = 300  # F11
KEY_HANDSTAND = 301  # F12: handstand on/off
STEP_X_VEL = 0.25
STEP_Y_VEL = 0.2
STEP_YAW_VEL = 0.3
