"""One 50 Hz control tick: observation -> policy -> PD targets -> physics.

Shared by the viewer loop and the headless tests, so both run the same code.
"""

import mujoco
import numpy as np

from robotic_dog_assets import config, model
from robotic_dog_assets.observation import build_observation


class Controller:
    def __init__(self, mj_model: mujoco.MjModel, mj_data: mujoco.MjData, policy=None):
        self.mj_model = mj_model
        self.mj_data = mj_data
        self.policy = policy  # None: hold the default pose.
        self.default_pose = model.default_pose(mj_model)
        self.action_scale = model.action_scale()
        self.n_substeps = model.n_substeps()
        self.reset()

    def reset(self) -> None:
        model.reset_to_home(self.mj_model, self.mj_data)
        self._clear_actions()

    def _clear_actions(self) -> None:
        # Two-deep buffer: the obs carries the action from two ticks ago, as in
        # training (see observation.py, "Action lag").
        self._last_action = np.zeros(self.mj_model.nu, dtype=np.float32)
        self._lagged_action = np.zeros(self.mj_model.nu, dtype=np.float32)

    def compute_ctrl(self, command: np.ndarray) -> np.ndarray:
        """Read sensors and run the policy. Does not touch the physics."""
        if self.policy is None:
            return self.default_pose
        obs = build_observation(
            self.mj_model, self.mj_data, self._lagged_action, command
        )
        action = self.policy.act(obs)
        self._lagged_action, self._last_action = self._last_action, action
        return self.default_pose + action * self.action_scale

    def apply(self, ctrl: np.ndarray) -> None:
        """Set PD targets and advance physics by one control period."""
        self.mj_data.ctrl[:] = ctrl
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.mj_model, self.mj_data)

    def has_fallen(self) -> bool:
        # Same criterion as the training env's termination: torso upside down.
        upvector = self.mj_data.sensor("upvector").data
        return upvector[2] < 0.0

    def is_down(self) -> bool:
        """Tipped over or slumped to the floor: past what the policy can recover."""
        upvector = self.mj_data.sensor("upvector").data
        return (
            upvector[2] < config.DOWN_UPRIGHTNESS
            or self.mj_data.qpos[2] < config.DOWN_HEIGHT
        )

    def stand_up(self) -> None:
        """Stand the robot up where it lies, facing the same way.

        If the standing pose would overlap a wall or furniture there, try nearby
        spots; if none is clear, go back to the start.
        """
        d = self.mj_data
        here, yaw = d.qpos[:2].copy(), _yaw(d.qpos[3:7])
        sim_time = d.time
        for offset in _nearby_offsets():
            model.reset_to_home(self.mj_model, d)
            d.qpos[:2] = here + offset
            d.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
            mujoco.mj_forward(self.mj_model, d)
            if not self.overlaps_scenery():
                break
        else:
            model.reset_to_home(self.mj_model, d)
        d.time = sim_time
        self._clear_actions()

    def overlaps_scenery(self) -> bool:
        """Any robot geom penetrating a static non-floor geom (after mj_forward)."""
        m, d = self.mj_model, self.mj_data
        floor = m.geom("floor").id
        for contact in d.contact[: d.ncon]:
            g1, g2 = contact.geom1, contact.geom2
            world1, world2 = m.geom_bodyid[g1] == 0, m.geom_bodyid[g2] == 0
            if world1 != world2 and floor not in (g1, g2) and contact.dist < 0:
                return True
        return False


def _yaw(quat: np.ndarray) -> float:
    w, x, y, z = quat
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _nearby_offsets():
    """(0, 0), then rings of 8 points out to 1 m."""
    yield np.zeros(2)
    for radius in (0.25, 0.5, 0.75, 1.0):
        for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            yield radius * np.array([np.cos(angle), np.sin(angle)])
