"""Simulated range sensor: a horizontal fan of rays cast from the trunk.

The rays stay level in the world frame and turn only with the robot's yaw, so
the trunk pitching and rolling while walking does not sweep them into the floor.
They select only the scenery geom group (walls, furniture, the runtime box), so
they never hit the robot itself or the floor.

The readings never enter the policy's observation. They only change the velocity
command, through assist.py (PHASES.md, "Architecture rule").
"""

import mujoco
import numpy as np

from robotic_dog_assets import config, scene

# Ray colours (RGBA): nothing hit, and the near / far ends of a hit.
_RGBA_CLEAR = np.array([0.2, 0.75, 0.35, 0.5], dtype=np.float32)
_RGBA_NEAR = np.array([0.95, 0.15, 0.1, 0.9], dtype=np.float32)
_RGBA_FAR = np.array([0.95, 0.8, 0.1, 0.7], dtype=np.float32)
_NEAR = 0.6  # Hits at or nearer than this (m) are fully red.
_LINE_WIDTH = 3.0  # Pixels.


def heading(mj_data: mujoco.MjData, body: str = "trunk") -> float:
    """Yaw of the body's x-axis in the world frame (rad)."""
    xmat = mj_data.body(body).xmat.reshape(3, 3)
    return float(np.arctan2(xmat[1, 0], xmat[0, 0]))


class RangeSensor:
    def __init__(
        self,
        mj_model: mujoco.MjModel,
        mj_data: mujoco.MjData,
        n_rays: int = config.RAY_COUNT,
        fan_deg: float = config.RAY_FAN_DEG,
        max_range: float = config.RAY_RANGE,
    ):
        self.mj_model = mj_model
        self.mj_data = mj_data
        self.max_range = max_range
        # Relative to the heading; 0 straight ahead, positive to the left.
        self.angles = np.radians(np.linspace(-fan_deg, fan_deg, n_rays))
        self.distances = np.full(n_rays, max_range)
        self.origin = np.zeros(3)
        self._trunk = mj_model.body("trunk").id
        self._dirs = np.zeros((n_rays, 3))
        self._geomid = np.zeros(n_rays, dtype=np.int32)
        self._dist = np.zeros(n_rays)

    def read(self) -> np.ndarray:
        """Cast the fan from the trunk's current pose; distances in metres."""
        self.origin = self.mj_data.xpos[self._trunk].copy()
        world_angles = heading(self.mj_data) + self.angles
        self._dirs[:, 0] = np.cos(world_angles)
        self._dirs[:, 1] = np.sin(world_angles)
        mujoco.mj_multiRay(
            self.mj_model, self.mj_data, self.origin, self._dirs.reshape(-1),
            scene.SCENERY_MASK, 1, -1, self._geomid, self._dist, None,
            len(self.angles), self.max_range,
        )
        hit = (self._dist >= 0) & (self._dist < self.max_range)
        self.distances = np.where(hit, self._dist, self.max_range)
        return self.distances

    def hit_points(self, within: float | None = None) -> np.ndarray:
        """World x-y of the last read's hits (optionally only those nearer than within)."""
        limit = self.max_range if within is None else min(within, self.max_range)
        near = self.distances < limit
        return self.origin[:2] + self.distances[near, None] * self._dirs[near, :2]

    def draw(self, scn: mujoco.MjvScene) -> None:
        """Append one line per ray to a viewer scene (e.g. viewer.user_scn)."""
        for direction, distance in zip(self._dirs, self.distances):
            if scn.ngeom >= scn.maxgeom:
                return
            end = self.origin + distance * direction
            if distance >= self.max_range:
                rgba = _RGBA_CLEAR
            else:
                t = np.clip((distance - _NEAR) / (self.max_range - _NEAR), 0, 1)
                rgba = (1 - t) * _RGBA_NEAR + t * _RGBA_FAR
            geom = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                np.eye(3).reshape(-1), rgba,
            )
            mujoco.mjv_connector(
                geom, mujoco.mjtGeom.mjGEOM_LINE, _LINE_WIDTH, self.origin, end
            )
            scn.ngeom += 1
