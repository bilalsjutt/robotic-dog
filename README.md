# robotic-dog

A live Unitree Go1 demo in the MuJoCo viewer: a walking policy trained with
MuJoCo Playground (`Go1JoystickFlatTerrain`), driven from an Xbox 360 gamepad or
the keyboard at 50 Hz, on a CPU-only laptop.

## Run

```
uv sync
uv run robodog                      # open ground (Phase 1)
uv run robodog --scene apartment    # two rooms with furniture (Phase 2)
```

The first launch takes a few seconds while the policy compiles. Other options:

| Option | Effect |
|---|---|
| `--no-gamepad` | keyboard only |
| `--command X Y YAW` | walk with a fixed command (m/s, m/s, rad/s) |
| `--no-policy` | hold the standing pose (debugging) |

Close the window or press Ctrl+C in the terminal to quit.

## Controls

| Action | Xbox 360 pad | Keyboard |
|---|---|---|
| Walk forward / back | left stick up / down | Up / Down (each press steps the speed) |
| Step sideways | left stick left / right | Home / End |
| Turn | right stick left / right | Left / Right |
| Stop | let go of the sticks | Enter |
| Reset robot | Back | Delete |
| Pause | Start | — |
| Switch camera | Y | Insert |
| Obstacle assist on / off | A | F8 |
| Ray drawing on / off | X | F9 |
| Drop / remove a test box | B | F10 |

If the pad is unplugged mid-demo the robot stops and the keyboard takes over;
plugging the pad back in resumes it. Letter and digit keys are left alone: the
MuJoCo viewer already uses all of them. Mouse: left-drag rotates, right-drag
pans, scroll zooms.

Another gamepad may number its sticks and buttons differently. Find its numbers
with `uv run python -m robotic_dog_assets.probe_gamepad` and set them in
`src/robotic_dog_assets/config.py`.

## Apartment

Room A (4 × 4 m) and Room B (4 × 3 m) are joined by a 1.2 m doorway. The
layout, colours and camera positions live in `assets/apartment.json`. The
follow camera moves in front of any wall that would block the view and slides
back out once the way is clear. The robot cannot see: it will walk into walls,
and that is expected. A gentle bump stalls it; ramming a wall at full speed can
tip it over. If it falls, it lies on the floor and after 1.5 s stands back up
where it fell (the policy cannot get up by itself). Back (or Delete) sends it
back to the start in Room A at any time.

## Ray sensing and obstacle assist

The robot casts a fan of 24 level rays (±120°, 3 m range) from its trunk each
tick, drawn in the viewer: green when nothing is hit, yellow to red as a hit
gets closer. With the assist on, the operator's command is adjusted before it
reaches the policy: motion towards a close obstacle is slowed to a stop, the
robot slides along walls it is driven into at an angle, and it turns towards
the open side when pushed head-on. Walls alongside the robot do not slow it, so
it still goes through the doorway. The fan does not look behind the robot, so
reversing is not protected. `--assist-strength 0.5` (gentle) to `2` (strong).

The sensors never enter the policy's observation; they only change the three
command numbers (forward, sideways, turn). Learned locomotion at the bottom,
classical sensing and control above it.

## Tests

```
uv run pytest
```

These check observation parity with the training environment, policy latency,
headless walking and command tracking, input handling, and that the apartment
keeps the robot's state layout identical to training.
