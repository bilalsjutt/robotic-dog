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


def main() -> None:
    layout = scene.load_house_layout()
    places, rooms = suggest(scene.build_house(layout), layout)
    layout["places"], layout["rooms"] = places, rooms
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
