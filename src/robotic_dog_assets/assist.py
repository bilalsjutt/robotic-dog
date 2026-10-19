"""Obstacle assist: adjust the operator's velocity command from ray distances.

Sits between the operator and the policy and only ever changes the three command
numbers (PHASES.md, "Architecture rule"). Per tick:

1. Clearance per ray: ray distance minus the robot's own extent in that
   direction (rays start at the trunk centre; the body is ~0.64 x 0.30 m).
2. Speed limit per ray: the part of the commanded velocity heading towards a
   ray may not exceed a limit that shrinks to zero at STOP_CLEARANCE. Only the
   component *into* an obstacle is removed, so the robot slides along a wall
   driven at an angle, and walls parallel to the motion (corridor, doorway
   sides) do not slow it at all.
3. Repulsion from rays closer than REPEL_CLEARANCE only, so a 1.2 m doorway,
   with ~0.45 m clearance each side, is not pushed against; inside the doorway
   it gently centres the robot.
   Never adds backward motion: the fan does not see behind the robot.
4. Yaw towards the more open side when forward motion is being blocked, so a
   robot pushed head-on at a wall turns to run along it.
5. Low-pass filter, then clamp to the trained command ranges.
"""

import numpy as np

from robotic_dog_assets import config

# Robot half-extent from the trunk centre (m): nose/tail and flanks.
HALF_LENGTH = 0.32
HALF_WIDTH = 0.15

STOP_CLEARANCE = 0.15  # No motion towards an obstacle this close (~0.47 m from centre).
SLOW_CLEARANCE = 0.8  # Start slowing at this clearance (scaled by strength).
REPEL_CLEARANCE = 0.25  # Push away only from obstacles nearer than this (scaled).
REPEL_GAIN = 0.4  # m/s at zero clearance (scaled).
YAW_GAIN = 0.8  # rad/s when fully blocked with one side wide open (scaled).
FRONT_CONE = np.radians(20.0)  # For the HUD's "ahead" distance.
SMOOTHING = 0.15  # Low-pass factor per 50 Hz tick (1 = no filtering); ~0.13 s.
MOVING = 0.05  # m/s; below this the operator is not driving, so no repulsion.


def body_extent(angles: np.ndarray) -> np.ndarray:
    """Distance from the trunk centre to the edge of the body's footprint box."""
    c, s = np.abs(np.cos(angles)), np.abs(np.sin(angles))
    with np.errstate(divide="ignore"):
        return np.minimum(
            np.where(c > 1e-9, HALF_LENGTH / c, np.inf),
            np.where(s > 1e-9, HALF_WIDTH / s, np.inf),
        )


class Assist:
    def __init__(
        self,
        ray_angles: np.ndarray,
        limits: np.ndarray,
        strength: float = config.ASSIST_STRENGTH,
    ):
        self.angles = np.asarray(ray_angles, dtype=np.float64)
        self.directions = np.column_stack([np.cos(self.angles), np.sin(self.angles)])
        self.extent = body_extent(self.angles)
        self.limits = np.asarray(limits, dtype=np.float64)
        self.strength = strength
        self._output = None
        self._front = np.abs(self.angles) <= FRONT_CONE
        self._left = (self.angles > 0) & (self.angles <= np.pi / 2)
        self._right = (self.angles < 0) & (self.angles >= -np.pi / 2)

    def reset(self) -> None:
        self._output = None

    def clearance(self, distances: np.ndarray) -> np.ndarray:
        return np.asarray(distances) - self.extent

    def front_clearance(self, distances: np.ndarray) -> float:
        """Nearest obstacle ahead, measured from the robot's nose (m)."""
        return float(self.clearance(distances)[self._front].min())

    def target(self, command: np.ndarray, distances: np.ndarray) -> np.ndarray:
        """The unfiltered adjusted command."""
        command = np.asarray(command, dtype=np.float64)
        clear = self.clearance(distances)
        slow = SLOW_CLEARANCE * self.strength
        repel = REPEL_CLEARANCE * self.strength
        v = command[:2].copy()

        # 2. Cap the velocity component towards each ray. Two passes, since
        # removing one component can add a little towards a neighbour.
        allowed = self.limits[0] * np.clip(
            (clear - STOP_CLEARANCE) / max(slow - STOP_CLEARANCE, 1e-6), 0.0, 1.0
        )
        for _ in range(2):
            for direction, cap in zip(self.directions, allowed):
                towards = v @ direction
                if towards > cap:
                    v -= (towards - cap) * direction

        # 3. Repel from very close obstacles, only while the operator drives.
        speed = np.linalg.norm(command[:2])
        if speed > MOVING:
            closeness = np.clip((repel - clear) / max(repel, 1e-6), 0.0, 1.0)
            push = REPEL_GAIN * self.strength * min(1.0, speed / 0.3)
            v -= push * (closeness[:, None] * self.directions).sum(axis=0)

        # The fan cannot see behind the robot: never add backward motion the
        # operator did not ask for (repulsion off a wall ahead-left would
        # otherwise back the robot blindly into whatever is behind it).
        v[0] = max(v[0], min(command[0], 0.0))

        # 4. Turn towards the open side when forward motion is being blocked.
        yaw = command[2]
        if command[0] > 0.1:
            blocked = np.clip((command[0] - v[0]) / command[0], 0.0, 1.0)
            open_left = clear[self._left].min()
            open_right = clear[self._right].min()
            yaw += YAW_GAIN * self.strength * blocked * np.tanh(
                (open_left - open_right) / 0.3
            )

        out = np.array([v[0], v[1], yaw])
        return np.clip(out, -self.limits, self.limits)

    def adjust(self, command: np.ndarray, distances: np.ndarray) -> np.ndarray:
        target = self.target(command, distances)
        if self._output is None:
            self._output = target
        else:
            self._output = self._output + SMOOTHING * (target - self._output)
        self._output = np.clip(self._output, -self.limits, self.limits)
        return self._output.astype(np.float32)
