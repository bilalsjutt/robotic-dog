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

import mujoco
import numpy as np

from robotic_dog_assets import config, model

LAYOUT_PATH = config.PROJECT_ROOT / "assets" / "apartment.json"

ROBOT_CONTYPE = 2
ROBOT_CONAFFINITY = 1  # Matches the floor's contype: lie on it when fallen.
WALL_CONTYPE = 1
WALL_CONAFFINITY = 2
_COLLISION_GROUP = 3  # Robot collision geoms; visual meshes are group 2.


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
    _add_cameras(spec, layout)
    _set_floor_colour(spec, layout)
    _move_start(spec, layout)
    mj_model = spec.compile()
    model.apply_training_edits(mj_model)
    return mj_model


SCENES = {
    "flat": model.load_model,
    "apartment": build_apartment,
}


def load_scene(name: str) -> mujoco.MjModel:
    return SCENES[name]()
