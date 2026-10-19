# Realistic house — plan

Branch: `realistic-apartment`. Replaces the hand-built box apartment with a real
looking furnished house, while keeping everything from Phases 1–5 working
(policy, assist, navigation, voice). The box apartment stays available as
`--scene apartment`; the new one is `--scene house`.

Architecture rule from PHASES.md still holds: the house only changes what the
robot walks in and what the layers above the policy see. Nothing enters the
48-dim observation.

## Source: MolmoSpaces (Allen AI), option A

- AI2-THOR scenes already converted to MuJoCo MJCF by Allen AI: iTHOR (120
  hand-made rooms) and ProcTHOR-10k (procedurally generated multi-room houses
  built from the hand-made THOR furniture). Collision meshes made with CoACD.
- Code Apache 2.0. THOR scenes and assets CC BY 4.0: attribution required,
  commercial use allowed. **Only THOR-based sets are used** (`ithor`,
  `procthor-10k`); the Objaverse-based sets contain non-commercial assets.
- Hosted on Hugging Face (`allenai/molmospaces`, 13 TB in total); only the
  files of one chosen house are fetched, not the dataset or the package.

Rejected: ReplicaCAD (Habitat format, needs full mesh and collision
conversion), AWS RoboMaker small house (Gazebo SDF/DAE, archived), RoboCasa
(kitchens only, ~5 GB), building our own from Poly Haven CC0 models (we would
be the designers).

## Stages

Each stage ends with a commit on `realistic-apartment`. `main` changes only
when the operator says so.

### Stage 0 — Trial (nothing in the demo changes)

- Fetch 3–4 small ProcTHOR-10k houses (3–5 rooms) and one iTHOR living room
  into a scratch folder.
- For each: load it with the Go1 attached, and measure
  - viewer loop rate at 50 Hz with shadows on the Intel iGPU;
  - number of geoms, meshes, textures and the on-disk size;
  - whether the robot stands and walks on the floor without tripping;
  - whether a ceiling has to be removed for the overhead camera.
- Report screenshots and numbers; the operator picks the house.

#### Stage 0 results

- Data: scenes are `mujoco/scenes/procthor-10k-val/20251217/shards/00000.tar`
  (82 MB, 1000 houses, 20–90 KB each: walls, room floors, layout JSON); the
  furniture is the shared THOR library `mujoco/objects/thor/20251117`
  (1.35 GB without the 225 MB sky-box package, 2.9 GB unpacked). Scene XML
  references it as `../../objects/thor/...`. Layout JSON `x, z` = MuJoCo
  `x, y`.
- 314 of 1000 houses have kitchen, living room, bedroom and bathroom in ≤ 5
  rooms. Trialled the four smallest: 708 (5 rooms, 51 m²), 453 (58 m²),
  5 (60 m²), 930 (62 m²).
- Loading: house attached to the training spec with MjSpec, so the policy's
  physics options are kept (the house's impratio, cone, integrator and
  noslip are discarded). Every joint deleted (furniture, drawers, doors
  static); collision hulls remapped to the wall bits and hidden group 4; the
  house's floor plane removed (ours is used) and ours made invisible, because
  the house's floor meshes sit 2 cm below it. Sky-box texture dropped.
- Per house: ~1350–1750 geoms (~240 visible, rest collision hulls), 800–1400
  meshes, 50–60 textures, 90–110 MB texture memory, compile 3.3–3.8 s.
- Walk check (headless, open-loop turn/walk 14 s, no assist): no falls in
  any house; physics 15–18× real time.
- Frame rate: two shadow-casting lights (ours + the house's sun) gave
  41–47 Hz. With only one light casting shadows, all four hold 50.0 Hz at
  shadow size 2048 (≤ 2.5 % of ticks over 20 ms, one-time texture upload
  hitch at start-up).

### Stage 1 — Load the house (`--scene house`)

- Build the scene with MjSpec: house MJCF + Go1 from the training spec, then
  the same training edits as the other scenes.
- Collision bits as in the apartment: a flat walking floor (contype 1) for the
  feet; walls and furniture contype 1 / conaffinity 2 so they hit the trunk
  and thigh bumpers; scenery in geom group 1 so rays and the camera guard see
  it.
- The policy was trained on a flat plane: walking happens on one flat floor;
  the house's own floor meshes are visual only (no thresholds to trip on).
- Furniture made static (no free joints), doors opened or removed, ceiling
  removed, small clutter dropped if it costs frame rate.
- Assets stored locally so the demo runs offline at the venue, with an
  attribution file (CC BY 4.0). If they are too big for git, a pinned one-time
  fetch script instead.

#### Stage 1 notes

- House 930 chosen. `vendor_house.py` copies it and the 1054 library files it
  references (33 MB) into `assets/house/`, same relative layout, with
  `ATTRIBUTION.md`. `assets/house.json`: scene path, start, overhead camera.
- `scene.build_house()`: training spec + house via `MjSpec.attach`. The
  house's simulation options are set to the training values before attaching,
  so the policy's physics is unchanged (tested field by field). The start
  keyframe is moved before attaching (attach rebuilds keyframes).
- Rays and the camera guard see the hidden house hulls through
  `SCENERY_MASK` (groups 1 and 4).
- The hinged inner doors are authored open, so deleting their joints leaves
  them open; the front double door to outside stays shut.
- Live: 49.4 Hz over a 35 s run including the start-up texture upload.

### Stage 2 — Map from the scene

- Generalise `OccupancyGrid`: instead of rasterising our hand-placed boxes,
  sample the scene's collision geometry in a height band at the robot's body
  height into the same 5 cm grid. Planner, path following and stuck recovery
  stay unchanged.
- Space under tables is marked blocked by default (calmer demo), with an
  option to allow it.

#### Stage 2 notes

- `OccupancyGrid` now rasterises the compiled model's static collision
  geometry for both scenes: every scenery collision geom (groups 1 and 4)
  that reaches into 0.04–1.0 m above the floor is projected to a convex
  floor outline (mesh vertices, or primitive corners) and fills every 5 cm
  cell it overlaps. Rugs are below the band, table tops inside it (no walking
  under tables), door lintels above it (doorways open).
- House map: 206 × 170 cells, built in 0.25 s. Apartment tests unchanged.
- Closed loop in the house with room-centre goals: seven trips covering
  every room and doorway, all arrived, zero body contacts, no stuck replans
  (living room → bathroom, 11 m, 15 s).

### Stage 3 — Named places

- Places from the house's room labels (kitchen, bedroom, bathroom, living
  room) and large furniture (bed, sofa, fridge, TV), each with a free standing
  spot found automatically, written to an editable JSON like `apartment.json`.
- Voice and typed commands pick up the new names automatically, so "go to the
  bedroom, then come back" works as PHASES.md wrote it.

#### Stage 3 notes

- `house_places.py` writes places and room polygons into `assets/house.json`:
  rooms (living_room, kitchen, bedroom, bathroom) at the free spot nearest
  each room's centroid; furniture (bed, desk, dresser, toilet, sink, fridge,
  counter, tv, dining_table) at the free spot nearest the object, in the same
  room, ≥ 0.4 m from anything; plus home. Hand-editable.
- Rooms are now data for both scenes (`rooms` in `apartment.json` too);
  "where am i" names the room from the polygons.
- `--scene house` runs the navigator and the voice / language layer with the
  house's places, so "go to the bedroom, then come back" works as PHASES.md
  wrote it. Live: typed instruction via the LLM, both legs driven, 49.6 Hz.
- Voice found broken live: this laptop's internal mic at Capture 100 % +
  Internal Mic Boost +20 dB records a flat line at full scale, and Whisper
  answered with its own prompt ("Robot dog.", "Places and"), which then
  replaced the running trip. Fixed in the demo: recordings are level-checked
  before sending (clipping / silence reported on the HUD), prompt echoes are
  discarded, and say-only plans never cancel a trip. The system gain itself
  is the operator's setting (Capture 30, Boost 0 measured clean).

### Stage 4 — Sensors, cameras, frame rate

- Rays and the camera guard include the house geometry.
- Overhead camera plus one fixed camera per room.
- Shadow size and texture sizes tuned to hold 50 Hz.

#### Stage 4 notes

- Rays, the map and the camera guard already used the house's collision hulls
  (`SCENERY_MASK`, groups 1 and 4) from Stage 1.
- `house_places.py` also writes the cameras into `assets/house.json`: an
  overhead camera sized to the whole house, and one view per room, chosen from
  the room's corners and wall midpoints by a ray fan (longest clear view).
- Room views are free-camera presets (`camera.apply_view`), not model cameras:
  fixed cameras inside the house caused 1 s rendering stalls in the passive
  viewer. Insert / Y cycles tracking > overhead > rooms > free.
- 1 s of rendering before the control loop starts, so the first texture upload
  (~100 MB) doesn't stall the first ticks. The loop-rate line now also reports
  late ticks and the slowest tick.
- Shadow map stays at `config.SHADOW_SIZE` = 2048 with the house's own lights
  not casting shadows (Stage 1); textures are unchanged. Live (2026-10-19,
  real viewer, ~42 s in the house, tracking camera): 50.1 Hz, 0% late loops,
  slowest loop 20 ms.

### Stage 5 — Tests and live check

- Existing tests run against the house: places fit the robot, every place
  reaches every other, room-to-room drives without contact, the runtime box is
  avoided, unknown places are rejected.
- Live run: spoken "go to the bedroom, then come back" at 50 Hz.

#### Stage 5 notes

- Already covered by Stages 2-3: places fit the robot at any heading, every
  place reaches every other, room-to-room and furniture drives without contact.
- Added: the runtime box dropped on two house routes (home > kitchen, home >
  bedroom) is driven around with no contact; unknown places (`garage`, and the
  apartment's `sofa`) are rejected with the list of house places; "go to the
  bedroom, then come back" runs end to end through the task queue (both legs,
  no contact, back within the arrive radius).
- Live (2026-10-19, real viewer, keyboard, instruction typed rather than
  spoken, offline keyword parser): "go to the bedroom, then come back" planned
  goto bedroom > goto home, both legs arrived (6.7 m, 6.5 m), loop 50.1 Hz.
  Still open: the same instruction spoken through the microphone and the Groq
  path, which needs the operator's voice and key.

## Risks

- **Frame rate** on the integrated GPU: Stage 0 measures it first. Fallbacks:
  drop decor objects, smaller textures, smaller shadow map.
- **Floors and thresholds** tripping a policy trained on a flat plane: one
  flat physics floor, house floors visual only.
- **Licensing**: THOR-based content only, attribution file shipped with the
  assets.
