"""Suggest named places for the house and write them into assets/house.json.

  uv run python -m robotic_dog_assets.house_places

Rooms come from the house's layout (ProcTHOR room polygons), furniture from its
object list. Each place is a spot the robot can stand on: for a room the free
cell nearest the middle of the room, for furniture the free cell nearest the
object, inside the same room, with at least STAND_CLEARANCE to anything. The
result is ordinary JSON: edit it by hand afterwards if a spot looks wrong.
"""

import json
import re

import numpy as np

from robotic_dog_assets import config, navigation, scene

STAND_CLEARANCE = 0.4  # m from the robot's centre to anything.
CAMERA_HEIGHT = 2.2  # m: room views sit just under the 2.5 m walls,
CAMERA_INSET = 0.35  # this far in from a corner or wall,
CAMERA_FOVY = 45  # (the viewer's free-camera field of view)
# and look past the room's middle (this fraction of the way again) at this height.
VIEW_BEYOND = 0.4
VIEW_HEIGHT = 0.5
OVERHEAD_FOVY = 55

# Object types worth naming, and the place name each gets.
FURNITURE = {
    "Bed": "bed",
    "Toilet": "toilet",
    "Sink": "sink",
    "Fridge": "fridge",
    "Countertop": "counter",
    "TV_Stand": "tv",
    "RoboTHOR_dresser": "dresser",
}
# Objects whose name depends on the room they are in.
BY_ROOM = {("Dining_Table", "Bedroom"): "desk", ("Dining_Table", "LivingRoom"): "dining_table"}
ROOM_NAMES = {"LivingRoom": "living_room", "Kitchen": "kitchen", "Bedroom": "bedroom",
              "Bathroom": "bathroom"}


def house_json(layout: dict) -> dict:
    return json.loads(
        (config.PROJECT_ROOT / "assets" / layout["scene"]).with_suffix(".json").read_text()
    )


def room_polygons(source: dict) -> dict[str, list[list[float]]]:
    """Room name -> floor polygon in MuJoCo x, y (the layout's x, z)."""
    return {
        ROOM_NAMES.get(room["roomType"], room["roomType"].lower()):
            [[round(p["x"], 3), round(p["z"], 3)] for p in room["floorPolygon"]]
        for room in source["rooms"]
    }


def polygon_centroid(polygon) -> np.ndarray:
    p = np.asarray(polygon)
    x, y = p[:, 0], p[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    area = cross.sum() / 2
    return np.array([((x + np.roll(x, -1)) * cross).sum(), ((y + np.roll(y, -1)) * cross).sum()]) / (6 * area)


def _furniture_name(asset_id: str, room: str) -> str | None:
    for prefix, name in FURNITURE.items():
        if asset_id.startswith(prefix):
            return name
    kind = re.sub(r"(_\d+)+$", "", asset_id)
    for (prefix, in_room), name in BY_ROOM.items():
        if kind.startswith(prefix) and room == in_room:
            return name
    return None


def suggest(mj_model, layout: dict) -> tuple[dict, dict]:
    source = house_json(layout)
    rooms = room_polygons(source)
    grid = navigation.OccupancyGrid(mj_model)
    ok = grid.clearance >= STAND_CLEARANCE
    cells = np.argwhere(ok)
    centres = grid.centre(cells)
    room_of_cell = np.array([navigation.room_at(rooms, c) or "" for c in centres])

    def spot(target, room):
        candidates = room_of_cell == room
        distance = np.linalg.norm(centres[candidates] - target, axis=1)
        return [round(float(v), 2) for v in centres[candidates][np.argmin(distance)]]

    places = {"home": [float(v) for v in layout["robot_start"]]}
    for room, polygon in rooms.items():
        places[room] = spot(polygon_centroid(polygon), room)
    for obj in source["objects"]:
        xy = np.array([obj["position"]["x"], obj["position"]["z"]])
        room = navigation.room_at(rooms, xy)
        name = _furniture_name(obj["assetId"], {v: k for k, v in ROOM_NAMES.items()}.get(room, ""))
        if name and name not in places:
            places[name] = spot(xy, room)
    return places, rooms


def _view_score(mj_model, mj_data, mask, pos, target) -> float:
    """Mean unobstructed fraction of a fan of rays across the camera's view."""
    import mujoco

    view = target - pos
    reach = np.linalg.norm(view)
    yaw, pitch = np.arctan2(view[1], view[0]), np.arcsin(view[2] / reach)
    fractions = []
    for d_yaw in np.radians(np.linspace(-30, 30, 9)):
        for d_pitch in np.radians([-10, 0, 10]):
            a, e = yaw + d_yaw, pitch + d_pitch
            direction = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
            hit = mujoco.mj_ray(mj_model, mj_data, pos, direction, mask, 1, -1,
                                np.zeros(1, np.int32))
            fractions.append(1.0 if hit < 0 else min(hit / reach, 1.0))
    return float(np.mean(fractions))


def room_cameras(mj_model, rooms) -> dict:
    """One camera per room: the spot by a corner or wall that sees most of the room."""
    import mujoco

    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_kinematics(mj_model, mj_data)
    mask = scene.SCENERY_MASK.copy()
    mask[0] = 1  # The house's visual meshes too: doors and frames block the view.
    cameras = {}
    for room, polygon in rooms.items():
        polygon = np.asarray(polygon, float)
        target = np.append(polygon_centroid(polygon), 0.3)
        candidates = [*polygon, *((polygon + np.roll(polygon, -1, axis=0)) / 2)]
        best, best_score = None, -1.0
        for spot in candidates:
            towards = target[:2] - spot
            pos = np.append(spot + CAMERA_INSET * towards / np.linalg.norm(towards), CAMERA_HEIGHT)
            if navigation.room_at(rooms, pos) != room:
                continue  # A reflex corner of an L-shaped room.
            # Prefer a long view (see the whole room) that nothing blocks.
            score = _view_score(mj_model, mj_data, mask, pos, target) * np.linalg.norm(target - pos)
            if score > best_score:
                best, best_score = pos, score
        if best is not None:
            # Look across the room, not down at its middle: with the free
            # camera's narrow field of view a steep look shows only floor.
            across = target[:2] + VIEW_BEYOND * (target[:2] - best[:2])
            if navigation.room_at(rooms, across) != room:
                across = target[:2]
            aim = np.append(across, VIEW_HEIGHT)
            cameras[room] = {"pos": [round(float(v), 2) for v in best],
                             "target": [round(float(v), 2) for v in aim], "fovy": CAMERA_FOVY}
    return cameras


def overhead_camera(rooms) -> dict:
    """Above the middle of the house, high enough to see all of it in 16:9."""
    corners = np.concatenate([np.asarray(p, float) for p in rooms.values()])
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    half = (hi - lo) / 2 + 1.5  # Walls are 2.5 m tall: their tops sit nearer the camera.
    tan_v = np.tan(np.radians(OVERHEAD_FOVY / 2))
    height = max(half[1] / tan_v, half[0] / (tan_v * 16 / 9))
    return {"pos": [*(round(float(v), 2) for v in (lo + hi) / 2), round(float(height), 1)],
            "fovy": OVERHEAD_FOVY}


def main() -> None:
    layout = scene.load_house_layout()
    mj_model = scene.build_house(layout)
    places, rooms = suggest(mj_model, layout)
    layout["places"], layout["rooms"] = places, rooms
    layout["cameras"] = {"overhead": overhead_camera(rooms),
                         "rooms": room_cameras(mj_model, rooms)}
    text = json.dumps(layout, indent=2)
    # Keep each coordinate pair and polygon on one line.
    text = re.sub(r"\[\s+(-?[\d.]+(?:,\s+-?[\d.]+)*)\s+\]",
                  lambda m: "[" + re.sub(r",\s+", ", ", m.group(1)) + "]", text)
    text = re.sub(r"\[\s+((?:\[[^\[\]]+\],?\s*)+)\]",
                  lambda m: "[" + re.sub(r"\s+", " ", m.group(1)).strip() + "]", text)
    scene.HOUSE_LAYOUT_PATH.write_text(text + "\n")
    for name, xy in places.items():
        print(f"{name:14s} {xy}")


if __name__ == "__main__":
    main()
