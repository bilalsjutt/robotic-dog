# Phase 6b — Integrate the Get-up Policy

Add automatic fall recovery: when the robot falls over, a get-up policy takes control,
stands it back up, and hands control back to the walking policy.

Continues `PLAN.md`, `PHASES.md` and `PHASE6_HANDSTAND.md`.

This is the most *useful* of the extra policies. Without it, every fall during a live
demo needs a manual reset. With it, the robot recovers by itself.

---

## 0. What is new

`go1_getup_policy` — a `Go1Getup` policy trained in Colab on MuJoCo Playground, saved
in Brax `model.save_params` format, in the repo root alongside `go1_policy` and the
handstand weights.

---

## 1. Three policies, three different formats

This is the central fact of this phase. The walking, handstand and get-up policies each
have a **different observation vector and a different action-to-motor mapping**. None
of them can reuse another's code path.

Authoritative source, read before implementing:

```
.venv/lib/python3.*/site-packages/mujoco_playground/_src/locomotion/go1/getup.py
```

As of the version checked (main branch, Oct 2026):

| | Walking | Handstand | **Get-up** |
|---|---|---|---|
| Observation size | 48 | 45 | **42** |
| Linear velocity in obs | yes (first 3) | yes (first 3) | **no — absent entirely** |
| Command in obs | yes (last 3) | no | no |
| `action_scale` | 0.5 | 0.3 | 0.5 |
| Action mapping | `default_pose + a*s` | `data.ctrl + a*s` | **`qpos[7:] + a*s`** |
| `ctrl_dt` / `sim_dt` | 0.02 / 0.004 | same | same |

**Get-up observation `"state"`, 42 floats in order:**

| # | Slice | Contents |
|---|-------|----------|
| 1 | 0:3   | gyroscope |
| 2 | 3:6   | gravity projected into body frame |
| 3 | 6:18  | joint angles minus default pose (12) |
| 4 | 18:30 | joint velocities (12) |
| 5 | 30:42 | previous action (12) |

Note there is **no linear velocity term** — the vector starts with the gyro. A shared
observation helper that assumes a leading linvel block will silently produce a wrong
vector here. If `observation.py` has been factored into shared pieces, make sure the
linvel block is optional per policy, not assumed.

No command input. The task is simply: stand up from wherever you are.

**Action mapping**, from `step`:

```
motor_targets = data.qpos[7:] + action * 0.5
```

Incremental on the **current joint angles**, which is different again from handstand's
increment on `data.ctrl`. Do not copy either of the other two branches.

As before: no noise at inference time, and `privileged_state` is not needed.

---

## 2. Registry entry

`PHASE6_HANDSTAND.md` introduced a policy registry. Add a third entry, `"getup"`, with
its own observation builder, action mapping and action scale. If the handstand work
has not yet landed, do that refactor first — do not add special-case branches.

---

## 3. Parity test

Same method as the other two, in `tests/test_getup_observation.py`:

1. Instantiate the `Go1Getup` environment with `impl='jax'` (the default is Warp and
   needs CUDA).
2. Reset, then step a few times with random actions so `last_act` is non-zero.
3. Copy `qpos`, `qvel` and the last action into a plain `mujoco.MjData`.
4. Build the observation locally and assert it matches the environment's `"state"` to
   floating-point tolerance, noise disabled.

Pay particular attention to the absence of the linvel block — that is the most likely
place for this one to go wrong.

---

## 4. Automatic switching

Unlike handstand, get-up triggers **automatically**. This is the whole point.

The environment's own reward code defines the conditions, so reuse its thresholds
rather than inventing new ones:

- **Upright** — squared error between the body-frame gravity vector and `[0, 0, -1]`
  is below `0.01`.
- **At standing height** — torso height (`qpos[2]`) at or near `0.275 m`; the
  environment caps and compares against that target with a `0.005` tolerance.

**Enter get-up mode when**, continuously for about 0.5 s:
- the robot is not upright (gravity error well above the threshold), **or**
- the torso height is far below `0.275` (say under `0.18`).

The 0.5 s dwell prevents a brief stumble from triggering a recovery.

**On entering:**
- Cancel any navigation goal, ignore stick input, suspend the obstacle assist.
- Set `data.ctrl` to the current joint angles (`data.qpos[7:]`) — the training reset
  does exactly this, and the policy's incremental action mapping assumes it.
- Zero the get-up policy's stored `last_action`.

**Exit get-up mode when**, continuously for about 0.5 s:
- upright (gravity error below `0.01`), **and**
- torso height within roughly `0.02` of `0.275`, **and**
- the robot is nearly stationary.

**On exiting:**
- Zero the walking policy's `last_action`.
- Hand back to walking with a zero velocity command for the first few control steps,
  so it settles before accepting stick input again.

**Hysteresis is mandatory.** Entry and exit conditions must not be the same threshold,
or the controller will oscillate between the two policies at the boundary. The dwell
times above provide this; keep them.

**Failsafe:** if get-up mode has run for more than about 10 seconds without reaching
the exit condition, give up, report "recovery failed" on the HUD, and stop issuing
commands rather than thrashing indefinitely. Provide a manual reset button as before.

---

## 5. Interaction with the other modes

- **Handstand** deliberately puts the robot in a non-upright pose. Get-up must be
  **suppressed** while handstand mode is active, or it will immediately fight it.
  Re-enable get-up when handstand mode exits — which is the natural pairing: exit a
  handstand, fall over, get up, carry on walking.
- **Navigation** should be cancelled on entering get-up, not resumed automatically.
  Report on the HUD that the goal was dropped.
- **Obstacle assist** operates on velocity commands and is meaningless here; suspend it.

---

## 6. HUD

Show the active policy at all times, and when get-up triggers, say so explicitly —
something like `RECOVERING`. For an audience this is the moment that reads as the robot
reacting on its own, and it should be unmistakable on screen.

---

## 7. Definition of done

- Dragging the robot over with the mouse causes it to detect the fall, switch to
  get-up, stand itself up, and resume walking under stick control — with no manual
  intervention.
- Works from several different fallen orientations, including on its back and on each
  side.
- The mode indicator shows the transitions clearly.
- No oscillation between get-up and walking at the threshold.
- The failsafe fires if recovery genuinely fails, instead of thrashing.
- Get-up does not trigger during handstand mode.
- All three observation parity tests pass; walking and handstand behaviour unchanged.
- 50 Hz held throughout.

---

## 8. Why this one matters most

Record a clip of it: knock the robot over, let it stand back up, walk away. That single
sequence demonstrates two learned policies and an automatic supervisor switching
between them, and it needs no explanation to land with an audience.

It is also the feature that makes the live demo survivable. Every other failure mode in
this project ends with the operator reaching for a reset button in front of people.

## 9. Conventions

Unchanged: Python 3.12, `uv`, code in `src/robotic_dog_assets/`, policy paths as config
values rather than hardcoded, commit per stage, installed source wins over this
document, report and stop at the end of each stage.

---

## Implementation notes (2026-10-20)

- `observation.py`: `build_getup_observation` = the shared block with the
  linear velocity left out (`_proprioception(..., linvel=False)`), 42 floats.
  `tests/test_getup_observation.py` checks parity against `Go1Getup` (reset
  from a fall, after random steps, the two-step action lag, gyro first).
- `controller.py`: `getup_mode()` in the `PolicyMode` registry, mapping
  `qpos[7:] + a * 0.5`; entering sets `ctrl = qpos[7:]`. `watch_fall()` is the
  supervisor (thresholds in `config.py`, GETUP_*), called once per tick.
- **Collisions.** `Go1Getup` uses `go1_mjx_fullcollisions.xml` (hips, thighs,
  calves, trunk all touch the floor); the demo model has feet (plus trunk and
  thighs in the apartment / house, nothing in flat). In get-up mode the
  controller turns on every robot collision geom and restores the walking set
  on exit. `body_contype` / `body_conaffinity` must be recomputed too: the
  broad phase filters on them, and changing only the geom bits does nothing.
- **The checkpoint does not stand.** In its own env (MJX, noise off) it rights
  the robot but ends at 0.09-0.22 m, never 0.275 m: it lies upright on its
  belly with the thighs swung back over the trunk (~4 rad). In the demo it
  rolls upright from every fall tried in 0.5-2 s. A scripted stand then
  finishes: calves folded (-2.7), thighs under the trunk (1.2), push up to the
  home pose, hold (0.4 / 1.0 / 1.0 / 0.5 s, smoothstep). 12/12 orientations
  (6 named, 6 random with random joints) stand and walk away, in flat,
  apartment and house. A checkpoint that reaches standing height by itself
  skips the scripted stand. `python -m robotic_dog_assets.check_getup <weights>`
  reports how often a checkpoint stands in its training env (16 random falls).
- Failsafe after 10 s: "recovery failed", then the old teleport stand-up.
- HUD: POLICY row reads RECOVERING; input row "none: RECOVERING, rolling
  upright / standing up"; assist and nav "suspended (recovering)"; info line
  says when a goal was dropped and how long the recovery took.
- Tests: `tests/test_getup.py` (all three scenes): every named fall recovers
  and walks away, random falls, no trigger while walking, entry dwell, no
  flapping after recovery, zero command while settling, suppressed in
  handstand, handstand refused while recovering, failsafe, reset.
