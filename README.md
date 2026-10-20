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
| Cancel goal and the whole plan | LB | Enter |
| Talk (voice instruction) | hold RB, release to send | F11 to start, F11 again to send |
| Handstand on / off | click the right stick | F12 |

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
tip it over. If it falls, it gets back up by itself (see "Fall recovery"
below). Back (or Delete) sends it back to the start in Room A at any time.

## Realistic house

```
uv run robodog --scene house
```

A furnished four-room house (living room, bedroom, bathroom, kitchen, 62 m²):
house `val_930` of the ProcTHOR-10K set in [MolmoSpaces](https://github.com/allenai/molmospaces)
(Allen Institute for AI), CC BY 4.0. The files it uses (33 MB) are in
`assets/house/` with `ATTRIBUTION.md`; nothing is downloaded at run time.
`assets/house.json` holds the start position and the overhead camera.

The policy still walks on the flat training floor with the training physics
settings; the house's floors are drawn but not walked on. Furniture, drawers
and doors are fixed in place. The walls, furniture, assist, rays, camera guard,
B box and fall recovery work as in the apartment. Navigation and voice
commands need the house's map (in progress, `HOUSE_PLAN.md`).

To copy a different house from a local MolmoSpaces download:
`uv run python -m robotic_dog_assets.vendor_house MOLMO_ROOT --house N`.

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

## Autonomous navigation

In the apartment, type commands into the terminal the demo was started from
(click the terminal first; the viewer window keeps keyboard focus otherwise):

```
go to kitchen      # also: living_room, sofa, shelf, door, armchair, home
where am i
list places
stop
```

Typed instructions go through the language layer below, so free phrasing
("take me to the kitchen, then come back") works there too.

The robot plans a route, draws it on the floor in blue with a ring at the goal,
and walks there with no stick input. Any stick or arrow-key movement takes over
immediately; LB (or Enter) cancels the goal. The HUD shows the goal, the
navigator's state and the distance left. Places are in `assets/apartment.json`.

How it works, honestly:

- **Localisation is ground truth from the simulator** (the free joint's x, y
  and heading). A real robot would estimate this with odometry, an IMU or SLAM,
  and it would drift.
- **Global planning:** a 5 cm occupancy grid built from the apartment's walls
  and furniture, inflated by 0.25 m for the robot's width, with Dijkstra run
  outward from the goal (a wavefront). Cells near obstacles cost extra so routes
  stay central; the route is then simplified to a few waypoints.
- **Path following:** pure pursuit (turn first, then walk; slow into the goal;
  arrive within 0.3 m).
- **Local avoidance:** the Phase 3 ray assist stays on underneath, so obstacles
  that are not in the map (the B box) are still avoided. If the robot makes no
  progress for 3 s it adds what its rays see to the map and replans; after two
  failed replans, or 60 s, it gives up and says why.

Global plan plus local reactive avoidance is the standard split in mobile
robotics. Learned locomotion at the bottom, classical perception and planning
above it.

## Voice and language commands

Hold RB, speak, release: "go to the kitchen, then come back". The speech is
transcribed by Whisper and a language model turns it into a short list of
actions, which run one after the other. Typing the same sentence into the
terminal does the same without the microphone.

```
push-to-talk -> Whisper (Groq) -> LLM tool call -> validated actions -> navigator
```

The top-right of the HUD shows the chain: voice state (listening /
transcribing / thinking), what was heard, the plan with the running step in
[brackets], and whether the LLM or the offline fallback produced it.

**Setup:** put a Groq API key in the environment or in a git-ignored `.env`
file at the project root:

```
GROQ_API_KEY=gsk_...
```

The terminal says at start-up which mode it is in. Without a key, typed
instructions still work through the offline fallback; voice needs the key.
Recording uses `pw-record` (PipeWire), or `arecord` if that is missing.

**The LLM is not trusted with control.** It must answer with one tool call
whose only actions are `goto(place)`, `stop()`, `wait(seconds)` and
`say(text)`. Everything it returns is checked before anything moves: places
must be on the list in `assets/apartment.json`, waits are capped at 30 s, plans
at 8 steps. An unknown place ("go to the bedroom") rejects the whole plan with a
message; it is never swapped for a similar place. It never produces
velocities, coordinates or code; the navigator below decides how to move.

**When the network fails:** each call (speech and LLM) has a hard 4 s limit.
If the LLM call fails or times out, simple keyword matching over the place
names takes over ("kitchen ... come back" becomes goto kitchen, goto the
place it started from), and the HUD says so. If speech recognition fails there
is no transcript to match, so the HUD asks for the instruction to be typed.

LB, Enter, `stop`, or touching a stick cancels the current goal and clears the
rest of the plan.

## Handstand

A second trained policy (`go1_handstand_policy`, Playground `Go1Handstand`)
rears the robot up onto its front feet and holds it there. Stand still and click
the right stick (or F12); click again to walk. The HUD's POLICY row shows which
policy is driving.

- Refused, with a message, unless the robot is upright and standing still.
- Entering cancels navigation and the plan. While up, sticks, assist and
  navigation are suspended (the policy takes no command); voice and typed plans
  are refused.
- If the trunk stays below 0.2 m (or flips) for half a second the walking policy
  takes back over, and fall recovery gets it up if needed.
- To try another handstand checkpoint (same env, e.g. a fine-tuned run), point
  `HANDSTAND_POLICY_PATH` in `config.py` at it.

## Fall recovery

A third trained policy (`go1_getup_policy`, Playground `Go1Getup`) takes over
automatically when the robot falls: tilted past ~60 deg or trunk below 0.18 m
for half a second. Knock it over with the mouse (double-click the trunk,
Ctrl + right-drag) to see it. The HUD's POLICY row reads RECOVERING.

- The get-up policy rolls the robot upright from any fall (back, sides, nose,
  tail) in 0.5-2 s. The current checkpoint then lies upright on its belly
  instead of standing, so a scripted motion finishes the job: fold the calves,
  swing the thighs under the trunk, push up to the standing pose. A checkpoint
  that stands by itself skips that step; check one with
  `uv run python -m robotic_dog_assets.check_getup path/to/weights`.
- Once it is upright at standing height and still for half a second, the
  walking policy takes back over with a zero command for 0.4 s, then the sticks
  work again. Whole recovery: about 3-5 s.
- Entering drops any navigation goal and plan (the HUD says so); sticks, assist,
  voice and typed plans wait until it stands. Never triggers in handstand mode.
- Failsafe: after 10 s without standing it gives up, says "recovery failed"
  and resets to standing where it fell. Back / Delete resets at any time.
- Get-up was trained with every leg part touching the floor; walking only with
  the feet. The controller switches the robot's collision set with the mode, so
  each policy sees the contacts it was trained with.

## Tests

```
uv run pytest
```

These check observation parity with the training environment, policy latency,
headless walking and command tracking, input handling, and that the apartment
keeps the robot's state layout identical to training.
