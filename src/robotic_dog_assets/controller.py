"""One 50 Hz control tick: observation -> policy -> PD targets -> physics.

Shared by the viewer loop and the headless tests, so both run the same code.
"""

import mujoco
import numpy as np

from robotic_dog_assets import model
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
