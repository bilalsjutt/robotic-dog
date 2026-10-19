# Phase 6 — Integrate the Handstand Policy

Add a second trained policy to the live demo, selectable at runtime, alongside the
existing walking policy.

This is a continuation of `PLAN.md` and `PHASES.md`. Phases 1–4 are complete: the
walking policy runs locally at 50 Hz in the MuJoCo viewer inside the apartment scene,
with gamepad control, ray-cast sensing, an obstacle-assist layer and autonomous
navigation.

---

## 0. What is new

A `Go1Handstand` policy has been trained in Colab on MuJoCo Playground and saved as
`go1_handstand_policy` (Brax `model.save_params` format), in the repo root alongside
`go1_policy`.

A get-up and a footstand policy may be trained later. The refactor in section 2 should
make adding them cheap, but **do not build for them speculatively** — handstand only.

---

## 1. Read this before writing any code

The handstand policy is **not** a drop-in replacement for the walking policy. It has a
different observation size, a different action scale, and — most importantly — a
completely different action-to-motor mapping. Assuming otherwise produces a robot that
thrashes and collapses, with no error raised.

Authoritative source, to be read before implementing:

```
.venv/lib/python3.*/site-packages/mujoco_playground/_src/locomotion/go1/handstand.py
```

As of the version checked (main branch, Oct 2026):

| | Walking (`joystick.py`) | Handstand (`handstand.py`) |
|---|---|---|
| Observation size | 48 | **45** |
| Command in observation | yes, last 3 values | **none** |
| `action_scale` | 0.5 | **0.3** |
| Action mapping | `default_pose + action * scale` | **`data.ctrl + action * scale`** |
| `episode_length` | 1000 | 500 |
| `ctrl_dt` / `sim_dt` | 0.02 / 0.004 | same |
| `Kp` / `Kd` | 35.0 / 0.5 | same |

**Handstand observation `"state"`, 45 floats in order:**

| # | Slice | Contents |
|---|-------|----------|
| 1 | 0:3   | linear velocity, body frame |
| 2 | 3:6   | gyroscope |
| 3 | 6:9   | gravity projected into body frame |
| 4 | 9:21  | joint angles minus default pose (12) |
| 5 | 21:33 | joint velocities (12) |
| 6 | 33:45 | previous action (12) |

It is the walking observation **minus the trailing 3-element command**. There is no
command input of any kind — the target pose is fixed in the environment code
(`_desired_forward_vec = [0, 0, -1]`, `_z_des = 0.55`). The handstand cannot be
steered. It does one thing.

As before: no noise at inference time, and `privileged_state` is not needed by the
policy.

### 1.1 The action mapping is the dangerous difference

Walking: `motor_targets = default_pose + action * 0.5` — absolute, recomputed from the
default pose every step.

Handstand: `motor_targets = data.ctrl + action * 0.3` — **incremental**. Each step
nudges the *existing* control targets. The policy assumes it owns `data.ctrl` and that
`data.ctrl` reflects its own previous output.

Two consequences:

1. The handstand branch must not write `default_pose + ...`. Reusing the walking
   branch's line, even with the scale changed to 0.3, is wrong and will fail in a way
   that looks like a bad policy rather than a bug.
2. On switching into handstand mode, `data.ctrl` holds whatever the walking policy
   last wrote. The training environment's reset sets `ctrl` to the home keyframe's
   joint positions. **On entering handstand mode, set `data.ctrl` to the home joint
   positions** to match what the policy was trained to start from.

---

## 2. Refactor: a policy registry

The control loop currently assumes one policy with one observation format. Generalise
it before adding the second.

Define a small structure — a dataclass is fine — with one entry per policy:

- a name (`"walk"`, `"handstand"`)
- the loaded parameters and inference function
- the observation builder to use
- the action-to-`ctrl` function to use
- the action scale
- whether it accepts a velocity command

The loop then becomes: ask the active entry for an observation, call its inference
function, apply its action mapping. No `if policy == "handstand"` branches scattered
through the loop body.

Keep `observation.py`'s existing 48-dim builder untouched and add a second function
for the 45-dim one. They share most of their content, so factor the common part out —
but the parity tests must cover each separately.

---

## 3. Parity test for the new observation

Same method as `tests/test_observation.py`, which protected the walking integration.
Do not skip it.

1. Instantiate the `Go1Handstand` environment (JAX/CPU implementation, `impl='jax'` —
   the default is Warp and needs CUDA).
2. Reset, then step a few times with random actions, so `last_act` is non-zero. A test
   that only checks the post-reset state will miss ordering bugs in that slice, since
   it is all zeros there.
3. Copy `qpos`, `qvel`, `ctrl` and last action into a plain `mujoco.MjData`.
4. Build the observation locally and assert it matches the environment's `"state"`
   to floating-point tolerance, with noise disabled.

Put it in `tests/test_handstand_observation.py`. Phase 1's lesson applies: if this
passes, the rest is mechanical; if it is skipped, expect a long and confusing debugging
session.

---

## 4. Mode switching

Handstand is **manually triggered**, not automatic. Bind it to a gamepad button
(suggest Y or one not already in use) and a keyboard key that the MuJoCo viewer does
not claim.

**Entering handstand mode:**
- Only permit the switch when the robot is upright and roughly stationary. Switching
  mid-stride hands the policy a state unlike anything it saw in training.
- Cancel any active navigation goal.
- Set `data.ctrl` to the home joint positions (see 1.1).
- Zero the stored `last_action` for the handstand policy.

**While in handstand mode:**
- Ignore stick input entirely — there is no command to send.
- Keep the ray-cast drawing working if it is cheap to do so, but disable the obstacle
  assist: it operates on velocity commands, which do not exist here.

**Leaving handstand mode:**
- Same button, or automatically if the robot's torso drops below a height threshold
  for more than about half a second (it has fallen).
- Zero the walking policy's `last_action` on the way back, and let the walking policy
  resume from whatever pose the robot is in.

Expect the transition out of a handstand to be ungraceful — the walking policy will be
handed a robot in an unusual pose. That is acceptable; the robot should recover or
fall, not freeze. A get-up policy would smooth this over, and is the obvious next
addition.

Add hysteresis to any automatic exit condition, or it will flap on and off at the
threshold.

---

## 5. HUD and controls

- Show the active policy name prominently. During a demo the audience needs to see
  that a different brain took over.
- Show that assist and navigation are suspended in handstand mode, rather than
  silently ignoring them.
- Keep the walking controls unchanged.

---

## 6. Definition of done

- Pressing the handstand button while the robot stands still makes it rear up into a
  handstand and hold it.
- Pressing it again returns to walking mode, and the robot either recovers or falls —
  but the program does not freeze or error.
- Switching is refused, with a HUD message, while the robot is moving or not upright.
- `tests/test_handstand_observation.py` passes, and the existing walking tests still
  pass unchanged.
- 50 Hz held in both modes.
- The walking demo behaves exactly as it did before this phase. The refactor must not
  regress it.

---

## 7. Later, not now

- **Get-up policy** — same pattern, its own observation builder and parity test, read
  `getup.py` for its format. Unlike handstand, it should trigger *automatically* when
  the robot has been down for a moment, which is what makes the live demo robust.
- **Footstand** — in the same source file as handstand, implemented as a subclass with
  a different target keyframe and mirrored joint sets. If its observation format turns
  out identical to handstand's, it may reuse that builder, but verify rather than
  assume.

## 8. Conventions

Unchanged: Python 3.12, `uv`, code in `src/robotic_dog_assets/`, commit per stage,
installed source wins over this document where they disagree, and report at the end of
each stage rather than running on.

---

## Implementation notes

Where the installed source disagreed with, or added to, this document:

- **The action slot lags two steps here too.** `Handstand.step` builds the obs
  before it updates `info["last_act"]`, exactly like the joystick, so the
  controller's two-deep buffer is shared. The env keeps no `last_last_act`, so
  `tests/test_handstand_observation.py` records the actions itself and pins the
  lag (`test_action_slot_lags_two_steps`).
- **Y is taken** (camera), as is every other face and shoulder button. The
  toggle is the right-stick click (button 10) and F12.
- **The walking fall check fires mid-handstand**: nose-down, the trunk's up-axis
  is ~0.1, below `DOWN_UPRIGHTNESS`. Handstand mode skips it and uses its own
  test: trunk below 0.2 m, or flipped (`upvector z < -0.25`, the env's
  termination), for 0.5 s; the timer only resets once the trunk is back above
  0.25 m (hysteresis).
- **Collision model**: Handstand trained on `go1_mjx.xml` (all robot geoms
  collide), the demo uses the feet-only model plus trunk/thigh bumpers. Only the
  feet touch the floor in a handstand: a 10 s run matched the training model to
  every printed digit, so the demo model was left alone (no walking regression).
- Same physics confirmed by test: timestep, substeps, Kp/Kd, damping and the home
  keyframe are identical in the two envs, so one demo model serves both.

Code: `PolicyMode` registry in `controller.py` (observation builder, absolute or
incremental action mapping, scale, takes_command); `_proprioception` shared by
`build_observation` (48, unchanged output) and `build_handstand_observation` (45).

Headless results (house, living room): rears up from standing, holds 10 s with
the trunk at 0.43-0.62 m and nose-down > 0.9; leaving mid-handstand keeps the
loop running (the walker recovers or falls and is stood up); policy p95 latency
under 5 ms.

Live (2026-10-19, real viewer, house, F12 pressed by a script after the bedroom
round trip): rears up and holds 12 s (trunk >= 0.43 m from 3 s after the press,
handstand mode throughout); F12 again hands back to the walker, which tumbles
and recovers without freezing. Demo loop 50.1 Hz, 0% late, slowest 20 ms; tick
spacing 50.0 Hz in each mode (walk 1499 ticks, handstand 600), with 16-19% of
intervals between 21 and 30 ms. Policy p95 0.75 ms walk, 0.81 ms handstand. The
gamepad's right-stick click is mapped (button 10) but was not pressed live.
