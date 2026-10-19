# Go1 Demo — Phases 3 to 6

Continuation of `PLAN.md`. Phases 1 and 2 are complete: the trained Go1 policy runs
locally at 50 Hz in the MuJoCo viewer, driven by gamepad or keyboard, inside a
two-room apartment with walls and furniture, with switchable cameras and an on-screen
HUD.

Phases here are ordered by dependency. **Each phase ends with a hand-verified demo and
a commit. Do not begin a phase before the previous one is confirmed working by the
operator, not merely by tests passing.**

---

## Architecture rule that governs every phase below

The trained policy is a **locomotion controller**. Its input is a 48-dim observation
whose last three numbers are a velocity command: forward, sideways, turn. It has no
perception and no memory of the world.

Everything added from here on is a **layer above the policy that decides what that
velocity command should be**. In block form:

```
voice / text  ->  task planner  ->  path planner  ->  obstacle assist  ->  policy  ->  joints
   (Ph 5)           (Ph 5)            (Ph 4)             (Ph 3)          (done)
```

**No sensor data, map data, or planner output may ever be concatenated into the
policy's observation vector.** The policy was trained on exactly 48 inputs with a
fixed meaning; adding to it does not "give the robot more senses", it destroys the
input format and the robot will fail completely. Every new signal influences the robot
only by changing the three command numbers.

This is also the honest architecture to describe publicly: learned locomotion at the
bottom, classical perception and planning above it, language at the top. That is how
real quadrupeds are built.

---

# PHASE 3 — Ray-cast sensing and obstacle assist

Give the robot simulated distance sensors, draw them, and use them to stop it walking
into walls — while the operator is still driving.

## 3.1 Sensing

New module `sensors.py`.

- Use MuJoCo's ray casting (`mujoco.mj_ray`). Verify the exact signature in the
  installed version before use; it returns a distance (negative when nothing is hit)
  and writes the hit geom id to an output argument.
- Cast a horizontal fan of rays from the robot's torso: suggested 24 rays spanning
  ±120° in front, maximum range 3.0 m. Tune after seeing it.
- Origin: the IMU site or torso centre, at standing height, with the rays kept
  horizontal in the **world** frame rather than the body frame, so that pitching and
  rolling while walking does not make the rays sweep the floor and ceiling. Rotate
  only by the robot's yaw.
- **Self-hit problem.** `mj_ray`'s `bodyexclude` argument excludes a single body, but
  the Go1 has many (trunk, four thighs, four calves). Do not try to exclude them one
  at a time. Instead, in `scene.py`, assign all apartment geoms (walls, furniture) to
  a dedicated geom group, and pass a `geomgroup` mask to `mj_ray` that selects only
  that group. Rays then see the apartment and nothing else. Set `flg_static=1`, since
  the walls are static geoms.
- Return a numpy array of distances, with the max range substituted where nothing was
  hit, so downstream code never sees a negative number.
- Run at the 50 Hz control rate. 24 rays is cheap; if the loop rate drops, cast every
  other step and reuse the last reading.

## 3.2 Visualisation

Draw the rays in the viewer. This is not optional polish — an audience cannot see a
sensor, so an invisible perception layer looks like nothing was added.

- Use `viewer.user_scn` and build line geoms (`mujoco.mjv_initGeom` plus the connector
  helper) each frame, resetting `user_scn.ngeom` at the top of the loop.
- Colour by distance: rays that hit nothing in one colour, near hits in another, so
  proximity reads at a glance.
- Toggle the drawing separately from the assist behaviour, so all four combinations
  can be demonstrated.

## 3.3 Assist layer

New module `assist.py`. Signature roughly
`adjust(command, ray_distances) -> command`.

Behaviour:

- Identify the minimum distance within a forward-facing cone.
- Scale the forward component down as that distance shrinks, reaching zero at a stop
  distance (start with 0.45 m and tune).
- Add a lateral and yaw correction away from the closest obstacle, so the robot slides
  along a wall rather than halting dead against it.
- Low-pass filter the output. Raw per-step corrections make the robot jitter, which
  looks broken and can destabilise the gait.
- Always clamp the result to the trained command ranges from `config.py`.
- Expose a strength parameter so the assist can be made gentle or aggressive.

**The main tuning risk: doorways.** A naive repulsion field will refuse to enter a
1.0 m doorway, because walls are close on both sides. The robot will hover in front of
the gap and oscillate. Mitigations, in order of preference:

1. Only repel from rays closer than a threshold, and compute the forward slowdown from
   the rays in a narrow forward cone rather than the whole fan — so near-parallel walls
   either side do not stop forward motion.
2. Detect a traversable gap: if a contiguous span of rays reports a free corridor wider
   than the robot plus a margin, suppress the lateral repulsion and allow the robot
   through.

Getting through the doorway with assist enabled is a Phase 3 acceptance criterion, so
budget tuning time for it.

## 3.4 Controls

- Gamepad button: toggle assist on/off.
- Gamepad button: toggle ray drawing.
- HUD must show assist state, ray drawing state, and the current minimum forward
  distance in metres.

## 3.x Implementation notes (added while building)

- Rays start at the trunk body origin, level, rotated by heading only;
  `mj_multiRay` with a geom-group mask selecting group 1, where `scene.py` now puts
  walls and furniture. ~25 µs for 24 rays, so they run every tick.
- The assist does not use a single forward-cone minimum. Instead it caps the
  component of the commanded velocity towards *each* ray, by that ray's clearance
  (ray distance minus the body's extent in that direction). Walls parallel to the
  motion therefore cost nothing (doorway passes), and driving into a wall at an
  angle leaves the tangential part, which is the slide. Repulsion only from rays
  under 0.25 m clearance; yaw towards the open side when forward is being blocked.
- The fan sees ±120°, not behind. Found in testing: repulsion off a sofa ahead-left
  backed the robot blindly into the wall behind it, so the assist never adds
  backward motion the operator did not ask for. Reversing is unprotected.
- Toggles: A assist, X rays, B drops/removes a spare box 1.3 m ahead (a static
  geom kept under the floor; moving it changes no state layout). Keyboard F8/F9/F10.
- Tuned values: stop at 0.15 m clearance (~0.47 m from the trunk centre), start
  slowing at 0.8 m, output low-passed with factor 0.15 per tick.

## 3.5 Definition of done

- Rays are visible and clearly track the robot as it turns.
- Assist OFF: driving at a wall produces a collision, exactly as in Phase 2.
- Assist ON: the same stick input slows the robot and it stops short of the wall, or
  slides along it, without jitter and without falling over.
- Assist ON: the robot can still be driven through the doorway between rooms.
- 50 Hz held with rays and drawing enabled.
- The robot reacts to a wall it has no map of — confirm by adding a box to the scene
  at runtime, or by driving into furniture that was not part of any configuration.

**This is the moment the robot stops being blind. Record a clip of assist off versus
assist on at the same wall; it is the clearest demonstration in the whole project.**

---

# PHASE 4 — Autonomous navigation

Pick a destination; the robot gets there by itself.

## 4.1 Where the robot's position comes from — be honest about this

Position and heading are read from the free joint in `qpos` — ground truth from the
simulator. A real robot would estimate this with wheel odometry, IMU integration, or
SLAM, all of which drift.

Say so in the README and when presenting. "Localisation is ground truth from the
simulator; perception of obstacles is ray-cast; the path planner and controller are
classical; locomotion is learned" is an accurate system description and is more
impressive than vagueness, because it shows the layers are understood.

## 4.2 Map and planner

New module `navigation.py`.

- Build a 2D occupancy grid (suggested 5 cm cells) by querying the scene geometry for
  the static boxes in the apartment geom group, and marking their footprints occupied.
- Inflate obstacles by the robot's half-width plus a margin (roughly 0.25 m) so the
  planner never routes the body through a gap it cannot fit.
- Plan with A* or a wavefront/BFS expansion. The map is tiny; performance is a
  non-issue.
- Simplify the resulting cell path into a short list of waypoints.
- Replan on demand, not every step. Once per second, or when the robot deviates or
  gets stuck, is plenty.

Keep Phase 3's ray assist active underneath the planner, so anything not in the map —
furniture that was moved, an object added at runtime — is still avoided locally. That
split, global plan plus local reactive avoidance, is the standard robotics
architecture and is worth naming as such in the README.

## 4.3 Path following

- Pure-pursuit style controller: look ahead to a point on the path, compute heading
  error, emit a turn command proportional to it and a forward command reduced when the
  heading error is large (turn first, then walk).
- Clamp to trained command ranges.
- Arrival: within 0.3 m of the final waypoint, then command zero velocity.
- **Stuck detection:** if displacement over the last 3 seconds is below a threshold
  while a non-zero command is being issued, replan; after two failed replans, abort and
  report. Without this, a wedged robot will push into a wall indefinitely during a demo.
- **Timeout:** abort any goal after a configurable limit (start at 60 s).

## 4.4 Destinations and control

- `locations.py` or a small config: named places with coordinates — `kitchen`,
  `bedroom`, `living_room`, `door`, `home`. Pick names matching the apartment layout.
- Text input while the demo runs: read commands on a background thread and pass them to
  the control loop through a queue. **Never block the 50 Hz loop on input.**
- Supported text commands at this stage: `go to <name>`, `stop`, `where am I`,
  `list places`.
- Gamepad: a button to abort the current goal and return to manual driving. Manual
  stick input should also immediately override autonomy — the operator must always be
  able to take over.
- HUD: current goal, distance remaining, planner state (idle / planning / driving /
  stuck / arrived).
- Draw the planned path in the viewer as a line strip, using the same `user_scn`
  mechanism as the rays. Seeing the route appear is most of what makes this legible to
  an audience.

## 4.x Implementation notes (added while building)

- `navigation.py`: `OccupancyGrid` (scenery group geoms, the runtime box
  deliberately excluded), `Planner` (scipy csgraph Dijkstra from the goal over an
  8-connected grid with a clearance cost; a new goal costs ~1 ms, a path from the
  current position ~3 ms, so it re-extracts every second without a hitch),
  `pursue` (pure pursuit), `Navigator` (state machine, stuck/timeout, replans).
- Places live in `assets/apartment.json` under `places` (the apartment has a
  living room and a kitchen, no bedroom): home, living_room, sofa, shelf, door,
  kitchen, armchair. Each is tested to fit the robot at any heading.
- Stuck replans add the rays' hits (within 2 m) to the map, so an unmapped
  obstacle that blocks the route is planned around, and a fully blocked doorway
  ends in "no route ... way is blocked" rather than pushing forever.
- `textinput.py` reads the terminal on a daemon thread into a queue; the loop
  drains it each tick. Disabled when stdin is not a terminal.
- Override: any non-zero stick/key command or LB / Enter cancels the goal.

## 4.5 Definition of done

- `go to kitchen` typed while the demo runs makes the robot plan, drive through the
  doorway, avoid furniture and stop within 0.3 m, with no stick input.
- Works from at least three different starting positions, including the other room.
- The planned path is drawn and updates on replan.
- Moving the goal or issuing a new command mid-journey works.
- Blocking the robot's path with an unmapped obstacle makes it avoid locally rather
  than walk into it.
- Abort button and manual override both work mid-journey.
- 50 Hz held.

---

# PHASE 5 — Voice and language commands

Speak or type a natural instruction; an LLM turns it into a sequence of navigation
goals.

## 5.1 Pipeline

```
push-to-talk  ->  Whisper (Groq)  ->  LLM  ->  validated action list  ->  Phase 4 planner
```

- **Push-to-talk on a gamepad button.** Do not build always-on listening: an event
  room is noisy and a false trigger during a live demo is embarrassing.
- Speech to text through Groq's Whisper API, reusing the existing dictation setup.
- The LLM receives: the transcript, the list of known location names, the robot's
  current location, and whether it is currently busy.

## 5.2 The LLM must not be trusted with control

- Require **structured output** — a JSON schema or tool-call definition — never free
  text parsed with string matching.
- The only actions it may emit: `goto(location_name)`, `stop()`, `wait(seconds)`,
  `say(text)`. Nothing else.
- `location_name` must be validated against the known-locations whitelist before
  execution. Reject and report anything else.
- `wait` seconds must be bounded.
- The LLM must never emit raw velocities, joint targets, coordinates, or code. The
  layer below it decides how to move; the LLM only decides where to go.
- Sequences must be queued and executed one at a time, with the abort button clearing
  the whole queue.

## 5.3 Live-demo robustness

The event venue's network will be unreliable. Design for it.

- Hard timeout on both the speech and LLM calls (3–5 s). On timeout, say so on the HUD
  and fall back.
- **Offline fallback:** simple keyword matching over the location names, used
  automatically when the network fails. "kitchen" in the transcript means go to the
  kitchen. Crude, but it keeps the demo alive.
- Text entry always available as an alternative to speech.
- Show the transcript and the parsed action list on the HUD so the audience can see the
  chain working, and so a misheard word is visibly a transcription problem rather than
  an apparently random robot.

## 5.x Implementation notes (added while building)

- `language.py`: `validate` (the whitelist), `keyword_plan` (offline fallback),
  `GroqClient` (Whisper `whisper-large-v3-turbo`, chat `openai/gpt-oss-120b`
  at low reasoning effort; Llama 3.3 is no longer offered by Groq
  with a forced `submit_plan` tool call; models set in `config.py`) and
  `Interpreter` (worker thread; every network call runs under a hard 4 s
  `future.result(timeout)` so a hung connection is abandoned, not waited on).
- `voice.py`: push-to-talk records with `pw-record` / `arecord` as a child
  process, 16 kHz mono WAV, discarded below 0.3 s, stopped automatically at
  15 s, deleted after transcription.
- `tasks.py`: `TaskQueue` runs the actions one at a time on top of the Phase 4
  `Navigator`. A failed or cancelled goto drops the rest of the plan; a new
  instruction replaces the old plan.
- RB is hold-to-talk on the pad. The viewer's key callback has no release
  event, so F11 toggles on the keyboard (F6/F7 are taken by the viewer).
- "Come back" means the place nearest the robot when the instruction was
  given; the LLM is told that place and whether the robot is busy.
- The apartment has no bedroom, so "go to the bedroom, then come back" is the
  unknown-place case; "go to the kitchen, then come back" is the two-part case.
- The Groq key comes from `GROQ_API_KEY` or a git-ignored `.env`. The existing
  dictation setup's key was not read; set the variable to reuse it.
- Typed instructions use the same pipeline as speech. stop / where am i /
  list places / help are still answered locally without the network.
- Offline, voice cannot work (no transcript to keyword-match); typed
  instructions do. A local Whisper model would fix that if needed.

## 5.4 Definition of done

- Spoken "go to the kitchen" drives the robot there.
- A two-part instruction — "go to the bedroom, then come back" — queues and executes
  both legs.
- An instruction naming an unknown place is rejected with a clear message, not a crash
  and not an invented destination.
- Network disabled: the offline fallback still handles a simple command.
- The abort button stops execution and clears the queue at any point.
- The HUD shows transcript and parsed actions.

---

# PHASE 6 — Additional policies (optional)

Independent of phases 3 to 5. Can be done at any point, but needs a Colab GPU session.

## 6.1 Get-up policy

- Train `Go1Getup` in MuJoCo Playground using the same workflow as the walking policy.
  Save the parameters alongside `go1_policy`.
- **Each policy has its own observation format.** Do not assume the get-up policy takes
  the same 48-dim vector. Read its environment file and write a separate observation
  builder, with its own parity test, exactly as in Phase 1 section 1.5.
- Refactor to a policy registry: each entry pairs a parameter set with its own
  observation builder, and the control loop asks the active entry for an action.
- Automatic switching: when the torso height stays low and the gravity vector shows the
  body is not upright for more than about half a second, switch to get-up; when upright
  and stable again, switch back to walking. Hysteresis is needed or it will flap
  between the two.

## 6.2 Handstand policy

- Train `Go1Handstand` the same way.
- Trigger on a gamepad button rather than automatically.
- Return to walking when the button is pressed again or the robot becomes unstable.

## 6.3 Definition of done

- Knocking the robot over with a mouse drag results in it standing up by itself.
- The handstand button works from a standing start and recovers afterwards.
- All observation parity tests pass, one per policy.

---

# Demo-day checklist

Independent of the phases; do this once Phase 3 or later is working.

- **Record a backup video of every demo mode.** Laptops, projectors and gamepads fail.
  A video that plays is better than a live demo that does not.
- Verify the whole thing on the actual projector resolution beforehand. Font sizes and
  HUD text that are readable on a laptop often are not at the back of a room.
- Disable screen blanking and automatic suspend.
- Test the gamepad on battery power, not just plugged into mains.
- Have the offline fallback path tested with the network actually switched off.
- A single command to launch the demo, with no arguments to remember.
- Know how to reset the robot and restart the demo in under ten seconds.

---

# Conventions

Unchanged from `PLAN.md`:

- Python 3.12, `uv`; add dependencies with `uv add`.
- Code lives in `src/robotic_dog_assets/`; run via the console script entry point.
- Commit at the end of each numbered stage.
- Where this document and the installed MuJoCo Playground source disagree, the
  installed source wins — say so rather than silently following this document.
- Report at the end of each phase and wait for hand-verification before starting the
  next.
