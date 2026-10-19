# Live Go1 Demo — Implementation Plan

Build a local, interactive demo: a trained Unitree Go1 policy running in the MuJoCo
viewer on this laptop, driven in real time by a gamepad, at 50 Hz — first on open
ground, then inside a two-room apartment with walls and furniture.

This replaces the Colab workflow, where commands were typed into form fields and the
result was rendered to a video after the fact. Here the robot responds while someone
watches.

**Two phases. Phase 2 does not start until Phase 1 meets its definition of done.**

---

## 0. Context

**Already done:**
- A Go1 joystick policy was trained from scratch on Colab using MuJoCo Playground
  (Brax PPO on MJX), with the stock `brax_ppo_config("Go1JoystickFlatTerrain")`
  settings (2e8 environment steps) and the default env config except `impl="jax"`.
  Note: perturbations (`pert_config.enable`) were **off** during training; the
  notebook only enabled them for evaluation. Domain randomization was on.
- The trained parameters are saved in the repo root as `go1_policy` (Brax
  `model.save_params` format).
- `go1_demo.mp4` is a rendered demo from Colab, for reference only.
- `locomotion.ipynb` is the Colab notebook with outputs, for reference only.
- A `uv` virtual environment exists. `uv run python -m mujoco.viewer` opens a working
  interactive window, so OpenGL/Wayland is not a blocker.
  *Found in Phase 2:* with GLFW's Wayland build, the viewer's buffer swap blocks
  forever whenever the compositor stops sending frame callbacks (window hidden or
  occluded), freezing the control loop. `run_demo.py` therefore selects GLFW's X11
  build (`PYGLFW_LIBRARY_VARIANT=x11`, i.e. XWayland), which also restores the
  title bar. Under X11 the training XML's 8192 shadow map costs ~20 ms a frame, so
  the demo sets `shadowsize` to 2048 (`config.SHADOW_SIZE`; rendering only).
  The demo also exits with `os._exit(0)` after printing its stats: `mujoco.viewer`
  registers `glfw.terminate` with atexit from its own thread, which crashed on exit.

**Hardware target:** Dell Latitude 7420, Ubuntu 26.04, Wayland, Intel integrated
graphics, no NVIDIA GPU. Everything here must run on CPU.

**Controller:** a PS3-style gamepad (a non-official clone). Its axis and button
numbering is not assumed to match any standard layout and must be configurable.

**Architectural note.** The trained policy is a *locomotion controller* only. Its
entire input from the outside world is three numbers — forward, sideways and turning
velocity. It has no camera, no range sensor and no knowledge of the environment. This
is the same split used on real quadrupeds: a locomotion layer that handles balance and
gait, with perception and navigation as separate layers above it. Phase 2 adds a world
for the robot to move through; it does not give the robot senses. That is a later
phase and is deliberately out of scope here.

---

# PHASE 1 — Gamepad-driven demo on open ground

## 1.1 What to build

Modules in the `robotic_dog_assets` package under `src/` (the layout `uv init`
created; `pyproject.toml` builds it), plus a config file. Keep each module importable
and independently testable — do not write one monolithic script.

The demo is launched as `uv run robodog [args]`, via a `[project.scripts]` entry
`robodog = "robotic_dog_assets.run_demo:main"`. Short enough to type on a projector.

```
src/robotic_dog_assets/
  config.py        # paths, constants, command limits, gamepad mapping
  model.py         # load env.mj_model / apply Go1Env's model edits (shared with scene.py)
  policy.py        # load params, rebuild network, expose act(obs) -> action
  observation.py   # build the 48-dim observation vector from mujoco MjData
  gamepad.py       # read gamepad or keyboard -> (x_vel, y_vel, yaw_vel)
  run_demo.py      # main loop: viewer + 50 Hz control
  probe_gamepad.py # prints pygame axis/button indices, to fill in config.py
  scene.py         # Phase 2 only: builds the apartment with MjSpec
tests/
  test_observation.py   # see 1.5 — this is the critical test
  test_policy.py        # see 1.5 — policy smoke test
  test_scene.py         # Phase 2 only, see 2.6
```

## 1.2 Critical correctness requirement — read this first

The policy was trained against one exact observation format. If the local script
builds that vector with a different ordering, scaling, or sign convention, the robot
will twitch and collapse even though nothing raises an error. **This is the single
most likely failure mode of the whole project.**

The authoritative source is the installed package:

```
.venv/lib/python3.*/site-packages/mujoco_playground/_src/locomotion/go1/joystick.py
```

Read `_get_obs` and `step` in that file before writing any code, and treat the file
as ground truth over anything written in this plan. The version installed locally may
differ from the version this plan was written against.

As of the version checked (main branch, Oct 2026), the policy observation, under the
dict key `"state"`, is 48 floats in this order:

| # | Slice | Contents |
|---|-------|----------|
| 1 | 0:3   | linear velocity, body frame |
| 2 | 3:6   | gyroscope (angular velocity), body frame |
| 3 | 6:9   | gravity direction projected into body frame |
| 4 | 9:21  | joint angles minus default pose (12 joints) |
| 5 | 21:33 | joint velocities (12) |
| 6 | 33:45 | action from **two** policy steps ago (12) — see note below |
| 7 | 45:48 | command: x_vel, y_vel, yaw_vel |

Notes:
- **Action lag (the installed source disagrees with "previous action").**
  `step()` calls `_get_obs` *before* it sets `info["last_act"] = action`, so the obs
  produced by stepping with `a_t` carries `a_{t-1}`. The policy therefore chose
  `a_{t+1}` from an obs containing `a_{t-1}`. The live loop keeps a two-deep action
  buffer, starting at zeros, to reproduce this. Found by the parity test (stage 2);
  `test_action_slot_lags_two_steps` pins it down.
- During training each of these (except last action and command) had uniform noise
  added. **At inference time, do not add noise.** Use clean sensor values.
- The environment also produces a `"privileged_state"` observation used by the critic
  during training. **Verified (brax 0.14.2): the policy does not need it.** The policy
  network reads only `obs["state"]` and selects the matching normalizer stats by key,
  so passing `{"state": obs}` is sufficient.
- **Gravity is not a sensor.** It is `site_xmat[imu].T @ [0, 0, -1]` (`base.py`,
  `get_gravity`). Linear velocity is the `local_linvel` sensor, gyro is `gyro`.
- **Sensor timing.** `mj_step` computes sensors *before* integrating, so after a step
  `sensordata` describes the pre-integration state while `qpos`/`qvel` are
  post-integration. Training (MJX) had the same semantics. In the live loop, build the
  observation straight after stepping and **do not call `mj_forward`** in between.
- `history_len` is 1 in the config and no history stacking is implemented in that
  file, so there is no frame stack to reproduce. Verify this is still true.

**Action decoding**, from `step`:

```
motor_targets = default_pose + action * action_scale     # action_scale = 0.5
```

These are position targets for the 12 joint actuators, written to `data.ctrl`.

**Timing**, from `default_config`:

- `ctrl_dt = 0.02` → the policy runs at 50 Hz
- `sim_dt  = 0.004` → physics runs at 250 Hz
- therefore 5 physics substeps per policy step

**Model setup.** `Go1Env.__init__` (`base.py`) modifies the model in Python after
loading the XML: `opt.timestep = sim_dt`, `opt.ccd_iterations = 20`,
`dof_damping[6:] = Kd (0.5)`, `actuator_gainprm[:, 0] = Kp (35)`,
`actuator_biasprm[:, 1] = -Kp`. **Always obtain the model as `env.mj_model` from the
registry** (or apply exactly these edits) — never load the MJCF from disk on its own.

**Collision model.** The training scene is `scene_mjx_feetonly_flat_terrain.xml`: every
robot geom has `contype=0 conaffinity=0` except the four foot spheres
(`contype=0 conaffinity=1`), and the floor is `contype=1 conaffinity=0`. Only feet
touch anything. This matters for Phase 2 (see 2.1).

## 1.3 Module specs

### `config.py`

- Absolute paths to `go1_policy` and the project root.
- Command limits taken from the env config `command_config.a = [1.5, 0.8, 1.2]`:
  - `X_VEL_RANGE = (-1.5, 1.5)`
  - `Y_VEL_RANGE = (-0.8, 0.8)`
  - `YAW_VEL_RANGE = (-1.2, 1.2)`
  Read these from the installed config at runtime rather than hardcoding, if
  straightforward. Commands outside the trained range produce undefined behaviour and
  usually a fall.
- Gamepad axis/button indices, as named constants, easy to edit.
- `DEADZONE = 0.12` — the clone pad drifts at rest; without a deadzone the robot
  creeps on its own.

### `policy.py`

- Load the Go1 joystick environment via `mujoco_playground.registry` to obtain the
  MuJoCo model and config. **Set the implementation to the JAX/CPU path, not Warp** —
  the default `impl="warp"` requires CUDA and will fail on this machine.
- Rebuild the PPO network with the same `network_factory` used at training time. In
  the notebook this came from the Playground locomotion params helper; mirror that
  exactly, including `preprocess_observations_fn=running_statistics.normalize`.
- `model.load_params(...)` returns the normalizer parameters alongside the policy
  parameters. Both are required — skipping the normalizer silently produces garbage
  actions.
- Build the inference function with `deterministic=True` (no action sampling).
- JIT-compile it once at startup, and call it once with a dummy observation before the
  viewer opens so the user does not see a multi-second freeze on the first frame.
- Expose a simple `act(obs) -> np.ndarray` of shape (12,).

Target: a single policy call must complete well under 20 ms on CPU, since that is the
control period. Measure it and print the mean at exit.

### `observation.py`

- A function `build_observation(mj_model, mj_data, last_action, command) -> np.ndarray`
  returning shape (48,), matching the table in 1.2.
- Prefer reading gyro / linear velocity / accelerometer from the model's named sensors
  (`data.sensordata` indexed by sensor name) rather than recomputing from scratch —
  that is what the training environment did.
- Gravity is the world-frame down vector rotated into the body frame using the torso
  orientation. Match the sign convention used in `joystick.py`.
- Joint ordering must match the model's actuator/joint ordering. Do not assume a
  leg order; derive it from the model.

### `gamepad.py`

- Read the pad with `pygame.joystick` (`uv add pygame`). Do not assume a standard
  mapping: axis indices come from `config.py`. pygame needs its event queue pumped each
  loop; if that requires a display, use `SDL_VIDEODRIVER=dummy`.
- To discover the mapping, add `probe_gamepad.py` (run as `uv run python -m robotic_dog_assets.probe_gamepad`), which prints pygame's live axis
  and button indices as sticks move and buttons are pressed. Do **not** use `evtest`
  for this — it reports kernel event codes (`ABS_RZ`, `BTN_SOUTH`), which do not map
  to SDL's 0..n indices. `evtest` is still useful to confirm the pad is detected at
  all. Document the discovered mapping in the repo README.
- Apply deadzone, then scale the normalised −1..1 axis values to the command ranges,
  then clamp.
- Provide a keyboard fallback usable when no pad is detected, so the demo can still
  run if the controller misbehaves at the event. Implement it through
  `launch_passive(..., key_callback=...)`, since the viewer window has focus.
  - The callback fires on **key press only** (no release events), so hold-to-move is
    impossible. Use step-and-latch: each press nudges a command component by a fixed
    increment; one key zeroes all three.
  - The viewer already binds many keys (Space pauses, Backspace resets, digits toggle
    geom groups — group 2 is the robot's visual meshes, letters toggle render flags).
    Pick keys that the viewer does not bind; check its shortcut list (F1 in the viewer)
    before settling. Arrow keys / numpad are the likely candidates.
- Suggested extra buttons: reset the robot to its home pose, pause, and quit.

### `run_demo.py`

Structure:

1. Parse args: `--no-gamepad`, `--command x y yaw` (fixed command, for testing).
2. Load model, data, policy.
3. Open `mujoco.viewer.launch_passive(model, data)`.
4. Loop while the viewer is running:
   - read command (gamepad, keyboard, or fixed from args)
   - build observation
   - call policy → action
   - inside `with viewer.lock():` (mouse perturbations arrive from the viewer thread):
     - `data.ctrl = default_pose + action * 0.5`
     - step physics 5 times
   - `viewer.sync()`
   - sleep so the loop holds 50 Hz wall-clock — do not let it free-run, or the robot
     will move at the wrong speed relative to real time
5. On exit, print mean/95th-percentile policy latency and loop rate.

Also display the current command values on screen, via `viewer.set_texts(...)`
(available in mujoco 3.16). During a live demo it helps the audience connect stick movement to robot
behaviour.

## 1.4 Build order

Work in this order and verify each stage before moving on. Do not write all four
modules and then run the thing for the first time.

1. **Load and step, no policy.** Open the viewer with the Go1 model, hold the default
   pose, step physics. Confirm the robot appears and stands/collapses plausibly.
2. **Observation parity test.** See 1.5. Do this before involving the policy.
3. **Policy with a fixed command.** Run with `--command 1.0 0 0` and no gamepad. The
   robot should walk forward. If it spasms, the observation is wrong — return to 2.
4. **Keyboard control.**
5. **Gamepad control.**
6. **Polish:** overlay text, reset button, startup warm-up, latency reporting.

## 1.5 The one test that matters

Before trusting the policy locally, prove the observation builder is correct:

1. Instantiate the Playground Go1 joystick environment (JAX/CPU implementation) with
   `noise_config.level = 0.0`.
2. Reset it, then take a few steps with random actions (right after reset `last_act`
   is all zeros, which would hide ordering bugs in that slice). Read its observation.
3. Copy that state into a plain `mujoco.MjData` for `env.mj_model`. Because of the
   sensor-timing note in 1.2, copying only `qpos`/`qvel` and calling `mj_forward`
   gives sensors for the *post*-step state, which does not match an MJX state taken
   after `step`. So run two checks:
   - **Freshly reset state** (reset calls `mjx.forward`, so everything is
     consistent): copy `qpos` and `qvel`, call `mj_forward`, and compare.
   - **Stepped state:** copy `qpos`, `qvel`, `sensordata` and `site_xmat` directly
     from the MJX data with no `mj_forward`, plus `last_act` and `command`. This
     exercises the slicing and ordering.
4. Call `build_observation(...)` on each.
5. Assert the two 48-vectors match within float32 tolerance (MJX vs CPU MuJoCo,
   e.g. `atol=1e-4`).

Put this in `tests/test_observation.py`.

Also add `tests/test_policy.py`, a policy smoke test: `act(build_observation(...))`
must equal the Brax inference function applied to the env's own `state.obs`. If it passes, the rest is mechanical. If it
is skipped, expect to spend days wondering why a correctly-trained policy produces a
seizing robot.

## 1.6 Phase 1 definition of done

- `uv run robodog --command 1.0 0 0` walks the robot forward steadily
  for at least 30 seconds without falling.
- `uv run robodog` allows live steering with the gamepad: forward,
  backward, strafe, turn, and combinations.
- The loop holds 50 Hz on CPU with no visible stutter.
- *Try, not required:* drag the robot with the mouse (Ctrl + right-drag) and check
  whether it recovers. The policy was **not** trained with perturbations, so
  robustness comes only from domain randomization. Find out how hard a push it
  tolerates before showing this to an audience.
- The keyboard fallback works with the gamepad unplugged.
- `uv run pytest` passes.

**Stop here and report. Do not begin Phase 2 until these are confirmed by hand.**

---

# PHASE 2 — Two-room apartment

Put the robot inside a small apartment — two rooms joined by a doorway, with
furniture — and drive it around with the same gamepad controls from Phase 1.

Nothing about the policy, the observation builder or the control loop changes. The
scene changes, and so do the collision bits on a few robot geoms (2.1) — which adds
no degrees of freedom.

## 2.1 Hard constraint: do not disturb the robot model

The walls and furniture must be **static geoms with no joints and no free bodies**.
Static geoms add no degrees of freedom, so `qpos` and `qvel` keep exactly the same
layout, and the observation builder and policy continue to work untouched.

If a piece of furniture is given a joint or a free body (so it can be pushed around),
the state vector grows, every index in the observation builder shifts, and the robot
will spasm. If movable objects are wanted later, the observation builder must slice
the robot's own joints by name rather than by absolute index — do that refactor first,
as a separate step, and re-run `tests/test_observation.py`.

After building the scene, re-run `tests/test_observation.py` to prove nothing shifted.

### Enabling body–wall collisions

As trained, only the foot spheres collide with anything (1.2), so the trunk and legs
would pass straight through walls. Fix it with separate collision bits, set in code at
load time. MuJoCo collides two geoms if `(a.contype & b.conaffinity) ||
(b.contype & a.conaffinity)`:

| Geom | contype | conaffinity | Collides with |
|---|---|---|---|
| floor (unchanged) | 1 | 0 | feet, trunk, thighs |
| feet (unchanged) | 0 | 1 | floor, walls |
| trunk collision geoms, thighs | 2 | 1 | floor, walls |
| walls / furniture | 1 | 2 | feet, trunk, thighs |

*Changed after hands-on testing:* trunk/thigh conaffinity is 1, not 0, so a fallen
robot lies on the floor instead of sinking through it. While walking these geoms
never reach the floor (`test_walking_never_touches_floor_with_body`), so the policy
still sees only feet–floor contacts, as in training. Self-collisions stay off.

Fall recovery: the policy cannot get up (a get-up policy is out of scope, 3). Once
the robot has been down (tilted past 60° or trunk below 0.15 m) for 1.5 s, the demo
stands it up where it fell, same heading, nudged up to 1 m to clear furniture
(`Controller.stand_up`). Back/Delete still resets to the start in Room A.

Originally: body–floor contacts off, exactly as in training, so walking on open
floor is unaffected. Calves are optional; start with trunk and thighs. Any wall
contact is out-of-distribution for the policy — expected to stall or tip it, which is
acceptable (2.5). Do **not** switch to `go1_mjx_fullcollisions.xml` instead: it enables
body–floor and self-contacts the policy never saw.

## 2.2 Scene construction

Do **not** build the scene as a standalone MJCF that `<include>`s the robot. That
loses the Python-side model edits (timestep, gains, `ccd_iterations` — see 1.2). The
`home` keyframe, the floor and the `*_floor_found` sensors live in the scene file,
not the robot file, and the meshes resolve through Playground's assets dict rather
than file paths.

Instead, build it with `mujoco.MjSpec` in `scene.py`:

1. Start from the training scene's spec (`scene_mjx_feetonly_flat_terrain.xml` loaded
   with `get_assets()`), so floor, sensors and keyframes come along.
2. Apply the collision bits from 2.1 to the robot geoms, matched by body name.
3. Add walls and furniture as static box geoms on the worldbody, with a layout read
   from `assets/apartment.json` (or a Python dict) so it is easy to edit by eye.
4. Add the cameras (2.4).
5. Compile, then apply exactly the model edits from `Go1Env.__init__`. Share one helper
   with `policy.py` so the two cannot drift apart.

Keep the existing flat ground plane. **Do not add steps, ramps or raised
thresholds** — the policy was trained on flat ground only and will fall. Set the
robot's start position inside Room A by offsetting the free-joint `qpos` from the
`home` keyframe at startup. *Done in `scene.py` by editing the apartment's `home`
key x/y in the spec, so Back/Delete reset also returns the robot to Room A; the
joint part of the keyframe (the default pose) is untouched.*

`run_demo.py` gains a `--scene apartment` argument. With no `--scene`, it loads the
plain ground from Phase 1, so the simple case stays available for debugging.

## 2.3 Dimensions

The Go1 is roughly 0.65 m long, 0.30 m wide, and stands about 0.35 m tall. Size the
apartment generously — a robot that cannot fit through its own doorway is not a demo.

Suggested layout, to be adjusted by eye once visible:

| Element | Size |
|---|---|
| Room A | 4.0 × 4.0 m |
| Room B | 4.0 × 3.0 m |
| Wall height | 1.2 m (high enough to read as a room, low enough to see over) |
| Wall thickness | 0.1 m |
| Doorway gap | 1.0 m minimum |
| Furniture | boxes 0.4–1.0 m across, 0.3–0.7 m tall |

Place 4–6 pieces of furniture (table, sofa block, shelf, counter) so there is
something to steer around, leaving at least 1.0 m of clear floor on the main path
between rooms.

Give walls and furniture distinct colours so the layout reads clearly on a projector.
Avoid pure white; it blows out under projector gamma.

## 2.4 Cameras

Driving a robot around rooms with a single tracking camera is disorienting. Add to
the scene and make switchable at runtime:

1. **Tracking camera** — follows the robot (the Phase 1 default).
2. **Overhead camera** — fixed, looking straight down at the whole apartment, so the
   audience sees the floor plan and where the robot is in it.
3. **Corner camera** — a fixed wide view from one upper corner.

Bind camera switching to a gamepad button and to keys the viewer does not already
use. **Not** number keys 1/2/3: the viewer uses digits to toggle geom groups, and
pressing 2 hides the robot's visual meshes. The MuJoCo viewer also cycles cameras
with `[` and `]`, but an explicit binding is better for a demo. Switch cameras by
setting `viewer.cam.type` / `fixedcamid` inside `viewer.lock()`.
*Done:* **Y** on the pad and **Insert** on the keyboard cycle tracking → overhead →
corner → free (mouse) camera; the flat scene cycles tracking → free. The tracking
camera starts 30° down (above the 1.2 m walls), and `camera.CameraGuard` ray-casts
from the robot to the camera each tick, pulling it in front of any wall or furniture
in the way and easing back to the operator's zoom distance once clear.

## 2.5 Expected behaviour, and what not to "fix"

The robot **will walk into walls**, because it cannot see them. That is correct
behaviour for a locomotion-only policy and must not be papered over with collision
avoidance hacks. The operator is the perception layer in this phase.

What to check instead:
- Collisions are stable: bumping a wall slows or stops the robot, or tips it over, but
  never makes the simulation explode, jitter violently, or send the robot through the
  wall.
- The robot can be driven through the doorway without getting stuck on the frame.
- Frame rate holds 50 Hz with the scene loaded. Static boxes are cheap; if the rate
  drops, there are too many geoms or the visual meshes are too detailed.

## 2.6 Phase 2 definition of done

- `uv run robodog --scene apartment` loads the apartment with the
  robot standing in Room A.
- The robot can be driven under gamepad control from Room A, through the doorway, into
  Room B, around at least one piece of furniture, and back — without falling, and
  without the operator needing to retry the doorway more than once or twice.
- Camera switching works, and the overhead view shows the whole apartment.
- `tests/test_observation.py` still passes unchanged. On its own it does not cover
  the apartment, since it compares against the Playground env's own scene, so add
  `tests/test_scene.py`: the apartment model has the same `nq`, `nv`, `nu`, joint
  order, actuator order and sensor addresses as `env.mj_model`, and
  `build_observation` gives identical output on both models for the same state.
- Walking into a wall produces a stable, plausible collision, and the trunk does not
  pass through the wall.

---

## 3. Out of scope for now

Noted so they are not accidentally started:

- Ray-cast sensors, obstacle avoidance, autonomous navigation, waypoints, and any
  voice or LLM command layer. These are a later phase with their own plan.
- The handstand and get-up policies (each needs its own training run).
- Rough terrain, stairs, or any non-flat ground.
- A second robot and the sumo/fight match.
- Anything touching physical hardware.

## 4. Conventions

- Python 3.12, `uv` for dependency management; add deps with `uv add`, do not use
  bare `pip`. Still to add: `pygame`, and `pytest` as a dev dependency.
- `go1_policy` (1.7 MB) **is** committed — the demo is useless without it.
- `*.mp4` is gitignored: videos get re-rendered often and every version would stay in
  history forever. For the README, upload the video through GitHub's web editor (an
  inline-playing attachment URL) or as a release asset.
- Work directly on `main`; the per-stage commits are the rollback points.
- Keep MuJoCo Playground as an installed dependency; do not vendor its source into
  this repository.
- Where this plan and the installed `joystick.py` disagree, the installed source wins.
  Say so rather than silently following the plan.
- Commit at the end of each numbered stage, so a broken stage can be rolled back
  without losing the previous one.
