"""Viewer cameras: the switchable list, and keeping the tracking camera out of walls.

The tracking camera orbits the trunk at a fixed distance, so near a wall it ends
up inside or behind it and the view fills with wall. CameraGuard casts a ray
from the robot towards the camera each tick and pulls the camera in front of
anything in the way, then eases it back out once the path is clear.
"""

import mujoco
import numpy as np

# Scene cameras, in cycling order, used when the model has them.
FIXED_CAMERAS = ("overhead", "corner")
# Room views (the house) are not model cameras but presets for the free camera:
# same picture, and the operator can still orbit and zoom from it.

TRACKING_DISTANCE = 2.5
# 30 degrees down puts the camera ~1.5 m up, above the 1.2 m walls.
TRACKING_ELEVATION = -30.0

# Geom groups 0 (floor, house visuals), 1 (walls, furniture) and 4 (house
# collision hulls) block the camera. The robot's own geoms are in groups 2
# (visual) and 3 (collision).
_BLOCKING_GROUPS = np.array([1, 1, 0, 0, 1, 0], dtype=np.uint8)


def camera_names(mj_model: mujoco.MjModel, views: dict | None = None) -> list[str]:
    """Cycling order: tracking, the scene's fixed cameras, room views, free."""
    fixed = [
        name for name in FIXED_CAMERAS
        if mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, name) >= 0
    ]
    return ["tracking", *fixed, *(views or {}), "free"]


def apply_view(cam: mujoco.MjvCamera, pos, target) -> None:
    """Point the free camera from pos at target."""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    forward = target - pos
    distance = np.linalg.norm(forward)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = target
    cam.distance = distance
    cam.azimuth = np.degrees(np.arctan2(forward[1], forward[0]))
    cam.elevation = np.degrees(np.arcsin(forward[2] / distance))


def set_camera(cam: mujoco.MjvCamera, mj_model: mujoco.MjModel, name: str,
               views: dict | None = None) -> None:
    """Call inside viewer.lock()."""
    if views and name in views:
        apply_view(cam, views[name]["pos"], views[name]["target"])
    elif name == "tracking":
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = mj_model.body("trunk").id
    elif name == "free":
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    else:
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = mj_model.camera(name).id


def camera_offset(cam: mujoco.MjvCamera) -> np.ndarray:
    """Unit vector from the look-at point to a free/tracking camera."""
    azimuth, elevation = np.radians(cam.azimuth), np.radians(cam.elevation)
    forward = np.array([
        np.cos(elevation) * np.cos(azimuth),
        np.cos(elevation) * np.sin(azimuth),
        np.sin(elevation),
    ])
    return -forward


class CameraGuard:
    """Keeps the tracking camera on the robot's side of walls and furniture.

    The distance the operator picks (mouse scroll) is remembered and restored
    once nothing is in the way.
    """

    MARGIN = 0.2  # Stay this far in front of the blocking surface (m).
    MIN_DISTANCE = 0.5
    EASE_OUT = 0.05  # Fraction of the gap closed per tick when backing out.

    def __init__(self, mj_model: mujoco.MjModel, mj_data: mujoco.MjData):
        self.mj_model = mj_model
        self.mj_data = mj_data
        self.preferred = TRACKING_DISTANCE
        self._last_set = None
        self._geomid = np.zeros(1, dtype=np.int32)

    def clear_distance(self, pivot: np.ndarray, direction: np.ndarray) -> float:
        """Distance from pivot along direction to the first blocking geom, or inf."""
        hit = mujoco.mj_ray(
            self.mj_model, self.mj_data, pivot, direction, _BLOCKING_GROUPS,
            1, -1, self._geomid,
        )
        return np.inf if hit < 0 else hit

    def update(self, cam: mujoco.MjvCamera) -> None:
        """Call inside viewer.lock(), once per tick."""
        if cam.type != mujoco.mjtCamera.mjCAMERA_TRACKING:
            self._last_set = None
            return
        if self._last_set is not None and abs(cam.distance - self._last_set) > 1e-6:
            self.preferred = cam.distance  # The operator zoomed.

        pivot = self.mj_data.subtree_com[cam.trackbodyid]
        clear = self.clear_distance(pivot, camera_offset(cam))
        # MIN_DISTANCE only while it fits; in a tight spot (robot backed onto a
        # wall) sit halfway to the wall rather than inside it.
        floor = min(self.MIN_DISTANCE, clear / 2)
        target = max(floor, min(self.preferred, clear - self.MARGIN))
        if target < cam.distance:
            distance = target  # Something is in the way: jump in front of it.
        else:
            distance = cam.distance + self.EASE_OUT * (target - cam.distance)
        cam.distance = distance
        self._last_set = distance
