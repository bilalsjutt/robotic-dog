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

### Stage 2 — Map from the scene

- Generalise `OccupancyGrid`: instead of rasterising our hand-placed boxes,
  sample the scene's collision geometry in a height band at the robot's body
  height into the same 5 cm grid. Planner, path following and stuck recovery
  stay unchanged.
- Space under tables is marked blocked by default (calmer demo), with an
  option to allow it.

### Stage 3 — Named places

- Places from the house's room labels (kitchen, bedroom, bathroom, living
  room) and large furniture (bed, sofa, fridge, TV), each with a free standing
  spot found automatically, written to an editable JSON like `apartment.json`.
- Voice and typed commands pick up the new names automatically, so "go to the
  bedroom, then come back" works as PHASES.md wrote it.

### Stage 4 — Sensors, cameras, frame rate

- Rays and the camera guard include the house geometry.
- Overhead camera plus one fixed camera per room.
- Shadow size and texture sizes tuned to hold 50 Hz.

### Stage 5 — Tests and live check

- Existing tests run against the house: places fit the robot, every place
  reaches every other, room-to-room drives without contact, the runtime box is
  avoided, unknown places are rejected.
- Live run: spoken "go to the bedroom, then come back" at 50 Hz.

## Risks

- **Frame rate** on the integrated GPU: Stage 0 measures it first. Fallbacks:
  drop decor objects, smaller textures, smaller shadow map.
- **Floors and thresholds** tripping a policy trained on a flat plane: one
  flat physics floor, house floors visual only.
- **Licensing**: THOR-based content only, attribution file shipped with the
  assets.
