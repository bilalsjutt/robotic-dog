# Handoff — where the project stands (2026-10-19)

Read this first in a new conversation. Details live in `PLAN.md`, `PHASES.md`
(Phases 1–5), `HOUSE_PLAN.md` (realistic house, Stages 0–5) and
`PHASE6_HANDSTAND.md` (handstand); each has implementation notes and live
results under its stages.

## What the project is

A Unitree Go1 robot dog in MuJoCo, driven by a Brax PPO walking policy trained
on MuJoCo Playground (`Go1JoystickFlatTerrain`, weights in `go1_policy`). The
demo runs at 50 Hz in the passive viewer on a CPU-only laptop (Intel iGPU),
controlled by an Xbox 360 pad, the keyboard, typed commands or voice. Layers
above the policy (obstacle assist, navigation, task queue, voice / LLM) only
change the velocity command; nothing new enters the policy's observation.

## Branches

| Branch | State |
|---|---|
| `main` | Phases 1–5 (box apartment). Changes only when the operator says so. |
| `realistic-apartment` | House Stages 0–4 (Stage 4 = `36d378c`). |
| `house-stage5-handstand` | On top of it: House Stage 5 + Phase 6 handstand. All pushed. |

Work happens in the worktree
`.claude/worktrees/stage5-handstand` (branch `house-stage5-handstand`).
Commits on it: `eab5474` Stage 5, `9be423b` Phase 6, `1064fcd` live results,
`9c67fe3` voice confirmed, `ba0ce1c` keep the original handstand policy.

**Open:** PR `house-stage5-handstand` → `realistic-apartment` not yet opened:
https://github.com/bilalsjutt/robotic-dog/compare/realistic-apartment...house-stage5-handstand

## Done so far

### Phases 1–5 (on `main`)
Policy running locally at 50 Hz; gamepad + keyboard control; fall recovery
(stand back up after 1.5 s down); 24-ray sensing and obstacle assist; occupancy
grid, A* navigation to named places, stuck recovery; voice and language
commands via Groq (Whisper `whisper-large-v3-turbo` + LLM `openai/gpt-oss-120b`),
with an offline keyword parser fallback when there is no key.

### Realistic house (`HOUSE_PLAN.md`)
- Stage 0: trialled MolmoSpaces ProcTHOR-10k houses (THOR assets only, CC BY 4.0).
- Stage 1: house 930 vendored into `assets/house/` (`vendor_house.py`, with
  `ATTRIBUTION.md`), loaded with `--scene house` via `MjSpec.attach`, physics
  options kept at training values, one flat physics floor, furniture static.
- Stage 2: `OccupancyGrid` rasterises the scene's collision geometry (both scenes).
- Stage 3: `house_places.py` writes rooms, furniture places and room polygons
  into `assets/house.json`; voice input hardened (level check, prompt-echo
  discard).
- Stage 4: overhead camera + one free-camera view per room; 1 s viewer
  warm-up; loop-rate report. Live 50.1 Hz, 0 % late.
- Stage 5: tests for runtime box avoidance, unknown places, bedroom round trip.
  Live "go to the bedroom, then come back" works typed and spoken (confirmed by
  the operator).

### Phase 6 — handstand (`PHASE6_HANDSTAND.md`)
- `go1_handstand_policy` (env `Go1Handstand`): 45-dim obs (walking obs minus the
  command), `action_scale` 0.3, **incremental** mapping
  `ctrl = data.ctrl + action * 0.3`, entering sets ctrl to the home pose.
- `controller.py`: `PolicyMode` registry (`walk_mode()`, `handstand_mode()`),
  `Controller.switch(name)`, `handstand_refusal()` (must be still and upright),
  hysteretic `handstand_fallen()` timer → automatic return to walking.
- `observation.py`: shared `_proprioception()`; `build_handstand_observation`.
- `run_demo.py`: toggle under `viewer.lock()`; in handstand the command is zero
  and assist / navigation / tasks / voice actions are suspended; HUD shows the
  POLICY row.
- Live: handstand holds, trunk ≥ 0.43 m, 50 Hz.
- **Decision (operator):** use the ORIGINAL `go1_handstand_policy`, not
  `go1_handstand_finetuned`. The fine-tune adds energy/power penalties for real
  motors (sim-to-real) and only stands; in simulation power costs nothing. Path
  is `config.HANDSTAND_POLICY_PATH`. Some jitter is fine.

## How to run

```bash
cd ~/Code-Repos/robotic-dog-assets/.claude/worktrees/stage5-handstand
uv run robodog --scene house        # or --scene apartment, --no-gamepad
uv run pytest                       # tests
```

Handstand: click the right stick (button 10) or F12 — robot must be standing
still and upright; press again to walk. Other controls are in `README.md`.

## Gotchas

- `.env` in the worktree is a symlink to the main checkout's `.env`, which holds
  `GROQ_API_KEY`. Never print or commit it.
- A fresh venv lacks the menagerie meshes: copy them into
  `.venv/lib/python3.*/site-packages/mujoco_playground/external_deps/mujoco_menagerie`.
- `ENV_IMPL = "jax"` (CPU; "warp" needs CUDA). Shadow size 2048 and only one
  shadow-casting light, or the loop drops below 50 Hz.
- Every letter/digit key is taken by the MuJoCo viewer; only arrows, Home/End,
  Enter, Delete, Insert, F8–F12 are used.
- Laptop mic: keep Capture ~30 %, Boost 0, or recordings clip.

### Phase 6b — get-up (`PHASE6B_GETUP.md`, branch `phase6b-getup`)
- `go1_getup_policy` (env `Go1Getup`, 42-dim obs without linvel, ctrl =
  qpos[7:] + a * 0.5). `Controller.watch_fall()` switches to it automatically
  after a fall and back to walking; full-body collisions only in get-up mode.
- The checkpoint rolls upright but does not stand; a scripted stand finishes.
  Retrain and check with `python -m robotic_dog_assets.check_getup <weights>`.
- 10 s failsafe: teleport stand-up. Not yet checked live in the viewer.

## Still to do

- Open the PR above and have the operator hand-check the right-stick click.
- Demo-day checklist items; a get-up policy once one is trained (the
  `PolicyMode` registry makes adding it cheap — don't build it speculatively).
