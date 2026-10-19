"""Build the two-room apartment around the training robot with MjSpec.

Starts from the exact scene XML the policy was trained in (floor, feet sensors,
keyframes), adds static walls and furniture from assets/apartment.json, then
applies the same model edits as Go1Env. Walls and furniture are geoms on the
worldbody with no joints, so qpos / qvel / sensor layouts are unchanged
(tests/test_scene.py checks this).

Collision bits (PLAN.md 2.1). MuJoCo collides two geoms when
(a.contype & b.conaffinity) || (b.contype & a.conaffinity):

  floor (unchanged)            contype 1  conaffinity 0   -> feet, trunk, thighs
  feet (unchanged)             contype 0  conaffinity 1   -> floor, walls
  trunk + thigh collision      contype 2  conaffinity 1   -> floor, walls
  walls / furniture            contype 1  conaffinity 2   -> feet, trunk, thighs

Self-collisions stay off, as in training. Trunk/thigh-floor contact is on so a
fallen robot lies on the floor instead of sinking through it; while walking
those geoms never reach the floor (tests/test_scene.py checks), so the policy
sees the same contacts as in training.
"""

import json
import warnings

import mujoco
import numpy as np

from robotic_dog_assets import config, model

LAYOUT_PATH = config.PROJECT_ROOT / "assets" / "apartment.json"

ROBOT_CONTYPE = 2
ROBOT_CONAFFINITY = 1  # Matches the floor's contype: lie on it when fallen.
WALL_CONTYPE = 1
WALL_CONAFFINITY = 2
_COLLISION_GROUP = 3  # Robot collision geoms; visual meshes are group 2.
# Walls and furniture get their own geom group, so ray casts (sensors.py) can
# select the apartment and nothing else: not the robot, not the floor (group 0).
SCENERY_GROUP = 1  # Visible by default in the viewer.
# The house's collision hulls are hidden (its visual meshes are what shows), but
# the rays and the map must still see them.
HOUSE_COLLISION_GROUP = 4
SCENERY_MASK = np.isin(np.arange(6), [SCENERY_GROUP, HOUSE_COLLISION_GROUP]).astype(np.uint8)

# A spare box, hidden under the floor, that the operator can drop in front of
# the robot at runtime: an obstacle no configuration knows about.
OBSTACLE = "obstacle"
OBSTACLE_SIZE = np.array([0.5, 0.5, 0.6])
_OBSTACLE_HIDDEN = np.array([0.0, 0.0, -5.0])


def _training_spec() -> mujoco.MjSpec:
    from mujoco_playground._src.locomotion.go1 import base
    from mujoco_playground._src.locomotion.go1 import go1_constants

    assets = base.get_assets()
    xml = go1_constants.task_to_xml("flat_terrain").read_text()
    return mujoco.MjSpec.from_string(xml, include=assets, assets=assets)


def _is_bumper(geom: mujoco.MjsGeom) -> bool:
    body = geom.parent.name
    return geom.group == _COLLISION_GROUP and (
        body == "trunk" or body.endswith("_thigh")
    )


def _enable_body_collisions(spec: mujoco.MjSpec) -> None:
    for geom in spec.geoms:
        if _is_bumper(geom):
            geom.contype = ROBOT_CONTYPE
            geom.conaffinity = ROBOT_CONAFFINITY


def _add_static_box(spec, name, center, half_size, rgba) -> None:
    spec.worldbody.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=center,
        size=half_size,
        rgba=rgba,
        contype=WALL_CONTYPE,
        conaffinity=WALL_CONAFFINITY,
        group=SCENERY_GROUP,
    )


def _add_walls(spec, layout) -> None:
    height, thickness = layout["wall_height"], layout["wall_thickness"]
    for wall in layout["walls"]:
        start, end = np.asarray(wall["from"]), np.asarray(wall["to"])
        length = np.linalg.norm(end - start) + thickness  # Close the corners.
        horizontal = abs(end[0] - start[0]) >= abs(end[1] - start[1])
        half = [length / 2, thickness / 2] if horizontal else [thickness / 2, length / 2]
        center = [*((start + end) / 2), height / 2]
        _add_static_box(
            spec, f"wall_{wall['name']}", center, [*half, height / 2],
            layout["wall_rgba"],
        )


def _add_furniture(spec, layout) -> None:
    for item in layout["furniture"]:
        size = np.asarray(item["size"])
        _add_static_box(
            spec, item["name"], [*item["pos"], size[2] / 2], size / 2, item["rgba"]
        )


def _look_at_quat(pos, target) -> np.ndarray:
    """Camera quat looking from pos to target with world z up (cameras view -z)."""
    forward = np.asarray(target, float) - np.asarray(pos, float)
    forward /= np.linalg.norm(forward)
    x_axis = np.cross(forward, [0.0, 0.0, 1.0])
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(-forward, x_axis)
    mat = np.column_stack([x_axis, y_axis, -forward])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat.flatten())
    return quat


def _add_cameras(spec, layout) -> None:
    cams = layout["cameras"]
    overhead = cams["overhead"]
    # Default camera orientation already looks straight down with +y up.
    spec.worldbody.add_camera(
        name="overhead", pos=overhead["pos"], fovy=overhead["fovy"]
    )
    corner = cams["corner"]
    spec.worldbody.add_camera(
        name="corner",
        pos=corner["pos"],
        quat=_look_at_quat(corner["pos"], corner["target"]),
        fovy=corner["fovy"],
    )


def _set_floor_colour(spec, layout) -> None:
    # The training floor is pure white, which blows out on a projector.
    texture = spec.texture("groundplane")
    texture.rgb1, texture.rgb2 = layout["floor_rgb"]


def _move_start(spec, layout) -> None:
    """Start (and reset) the robot in Room A: shift the free joint of "home"."""
    home = spec.key("home")
    qpos = np.array(home.qpos)
    qpos[:2] = layout["robot_start"]
    home.qpos = qpos


def load_layout(path=LAYOUT_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


def build_apartment(layout: dict | None = None) -> mujoco.MjModel:
    layout = layout or load_layout()
    spec = _training_spec()
    _enable_body_collisions(spec)
    _add_walls(spec, layout)
    _add_furniture(spec, layout)
    _add_static_box(
        spec, OBSTACLE, _OBSTACLE_HIDDEN, OBSTACLE_SIZE / 2, [0.55, 0.3, 0.65, 1]
    )
    _add_cameras(spec, layout)
    _set_floor_colour(spec, layout)
    _move_start(spec, layout)
    mj_model = spec.compile()
    model.apply_training_edits(mj_model)
    return mj_model


def has_obstacle(mj_model: mujoco.MjModel) -> bool:
    return mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, OBSTACLE) >= 0


def obstacle_placed(mj_model: mujoco.MjModel) -> bool:
    return mj_model.geom(OBSTACLE).pos[2] > 0


def toggle_obstacle(
    mj_model: mujoco.MjModel, mj_data: mujoco.MjData, distance: float = 1.3
) -> bool:
    """Drop the spare box `distance` m ahead of the robot, or hide it again.

    Static world geom: moving it changes no state layout. geom_xpos picks up the
    new position on the next mj_step / mj_forward. Returns True if now placed.
    """
    geom = mj_model.geom(OBSTACLE)
    if obstacle_placed(mj_model):
        geom.pos[:] = _OBSTACLE_HIDDEN
        return False
    trunk = mj_data.body("trunk")
    heading = trunk.xmat.reshape(3, 3)[:2, 0]
    heading = heading / np.linalg.norm(heading)
    geom.pos[:2] = trunk.xpos[:2] + distance * heading
    geom.pos[2] = OBSTACLE_SIZE[2] / 2
    return True


# --- Realistic house (HOUSE_PLAN.md) -------------------------------------------------

HOUSE_LAYOUT_PATH = config.PROJECT_ROOT / "assets" / "house.json"


def load_house_layout(path=HOUSE_LAYOUT_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


def _house_spec(path) -> mujoco.MjSpec:
    """The MolmoSpaces house, made static and given this demo's collision bits."""
    house = mujoco.MjSpec.from_file(str(path))
    # Static: furniture, drawers and doors keep the pose they are authored in
    # (the hinged doors are authored open). Also keeps the state layout the
    # policy's observation code expects: only the robot moves.
    for joint in list(house.joints):
        house.delete(joint)
    house.delete(house.geom("floor"))  # Ours has the training contact parameters.
    for texture in list(house.textures):  # Only seen through windows; not copied.
        if texture.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            house.delete(texture)
    for light in house.lights:
        # A second shadow-casting light costs ~5 ms a frame on the iGPU; the
        # robot's own spotlight keeps its shadow.
        light.castshadow = False
    for geom in house.geoms:
        if geom.contype or geom.conaffinity:
            geom.contype, geom.conaffinity = WALL_CONTYPE, WALL_CONAFFINITY
            geom.group = HOUSE_COLLISION_GROUP
    return house


def _match_settings(house: mujoco.MjSpec, spec: mujoco.MjSpec) -> None:
    """Give the house the training scene's simulation settings.

    Attach keeps the parent's values anyway; matching them first means the
    policy runs with exactly the physics it was trained with, and attach has
    nothing to complain about.
    """
    for field in ("impratio", "noslip_iterations", "integrator", "cone", "jacobian",
                  "gravity", "timestep"):
        setattr(house.option, field, getattr(spec.option, field))
    house.visual.map.znear = spec.visual.map.znear
    house.njmax, house.nconmax = spec.njmax, spec.nconmax


def build_house(layout: dict | None = None) -> mujoco.MjModel:
    layout = layout or load_house_layout()
    spec = _training_spec()
    _enable_body_collisions(spec)
    # Walk on the training floor (flat, training contact parameters) but show
    # the house's own floors, which sit 2 cm below it.
    spec.geom("floor").rgba = [0, 0, 0, 0]
    _move_start(spec, layout)  # Before attaching: attach rebuilds the keyframe.
    house = _house_spec(config.PROJECT_ROOT / "assets" / layout["scene"])
    _match_settings(house, spec)
    with warnings.catch_warnings():
        # "Child without asset dict": the house loads its files from disk.
        warnings.simplefilter("ignore")
        spec.attach(house, prefix="house/", frame=spec.worldbody.add_frame())
    _add_static_box(
        spec, OBSTACLE, _OBSTACLE_HIDDEN, OBSTACLE_SIZE / 2, [0.55, 0.3, 0.65, 1]
    )
    overhead = layout["cameras"]["overhead"]
    spec.worldbody.add_camera(name="overhead", pos=overhead["pos"], fovy=overhead["fovy"])
    # layout["cameras"]["rooms"] are viewer presets (camera.apply_view), not
    # model cameras.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mj_model = spec.compile()
    model.apply_training_edits(mj_model)
    return mj_model


SCENES = {
    "flat": model.load_model,
    "apartment": build_apartment,
    "house": build_house,
}
# Scenes with a layout file (places and rooms), i.e. where navigation works.
LAYOUTS = {"apartment": load_layout, "house": load_house_layout}


def load_scene(name: str) -> mujoco.MjModel:
    return SCENES[name]()
