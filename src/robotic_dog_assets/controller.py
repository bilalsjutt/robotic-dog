"""One 50 Hz control tick: observation -> policy -> PD targets -> physics.

Shared by the viewer loop and the headless tests, so both run the same code.

Each trained policy is a PolicyMode: how to build its observation and how its
action becomes PD targets. The tick asks the active mode for both, so adding a
policy means adding a mode, not branches in the loop (PHASE6_HANDSTAND.md).
"""

from dataclasses import dataclass
from typing import Callable

import mujoco
import numpy as np

from robotic_dog_assets import config, model
from robotic_dog_assets.observation import build_handstand_observation, build_observation

WALK = "walk"
HANDSTAND = "handstand"


def _absolute(ctrl, default_pose, action, scale):
    """Joystick.step: targets recomputed from the default pose every step."""
    return default_pose + action * scale


def _incremental(ctrl, default_pose, action, scale):
    """Handstand.step: each step nudges the existing targets (data.ctrl)."""
    return ctrl + action * scale


@dataclass(frozen=True)
class PolicyMode:
    name: str
    policy: object | None  # Policy.act(obs) -> action; None holds the default pose.
    observe: Callable  # (mj_model, mj_data, lagged_action, command) -> obs
    to_ctrl: Callable  # (ctrl, default_pose, action, scale) -> new ctrl
    action_scale: float
    takes_command: bool


def walk_mode(policy=None) -> PolicyMode:
    return PolicyMode(WALK, policy, build_observation, _absolute,
                      model.action_scale(), takes_command=True)


def handstand_mode(policy) -> PolicyMode:
    return PolicyMode(
        HANDSTAND, policy,
        lambda m, d, lagged, command: build_handstand_observation(m, d, lagged),
        _incremental, model.action_scale(config.HANDSTAND_ENV_NAME), takes_command=False,
    )


class Controller:
    def __init__(self, mj_model: mujoco.MjModel, mj_data: mujoco.MjData, policy=None,
                 handstand_policy=None):
        self.mj_model = mj_model
        self.mj_data = mj_data
        self.modes = {WALK: walk_mode(policy)}
        if handstand_policy is not None:
            self.modes[HANDSTAND] = handstand_mode(handstand_policy)
        self.default_pose = model.default_pose(mj_model)
        self.n_substeps = model.n_substeps()
        self.reset()

    @property
    def policy(self):
        return self.mode.policy

    def reset(self) -> None:
        model.reset_to_home(self.mj_model, self.mj_data)
        self.mode = self.modes[WALK]
        self._clear_actions()

    def _clear_actions(self) -> None:
        # Two-deep buffer: the obs carries the action from two ticks ago, as in
        # training (see observation.py, "Action lag").
        self._last_action = np.zeros(self.mj_model.nu, dtype=np.float32)
        self._lagged_action = np.zeros(self.mj_model.nu, dtype=np.float32)
        self._fallen_ticks = 0

    def switch(self, name: str) -> None:
        """Hand the robot to another policy, from whatever state it is in."""
        self.mode = self.modes[name]
        self._clear_actions()
        if name == HANDSTAND:
            # The handstand's actions are increments on data.ctrl; its training
            # reset started them from the home pose, not the walker's last targets.
            self.mj_data.ctrl[:] = self.default_pose

    def handstand_refusal(self) -> str | None:
        """Why the robot may not start a handstand now, or None if it may."""
        if HANDSTAND not in self.modes:
            return "no handstand policy loaded"
        trunk = self.mj_data.qvel[:6]
        if self.mj_data.sensor("upvector").data[2] < config.HANDSTAND_MIN_UPRIGHTNESS:
            return "handstand refused: not upright"
        if (np.linalg.norm(trunk[:3]) > config.HANDSTAND_MAX_SPEED
                or abs(trunk[5]) > config.HANDSTAND_MAX_YAW_RATE):
            return "handstand refused: stand still first"
        return None

    def handstand_fallen(self) -> bool:
        """Call once per tick in handstand mode: fallen for HANDSTAND_FALLEN_DELAY."""
        height = self.mj_data.qpos[2]
        flipped = (self.mj_data.sensor("upvector").data[2]
                   < config.HANDSTAND_FLIPPED_UPRIGHTNESS)
        if height < config.HANDSTAND_FALLEN_HEIGHT or flipped:
            self._fallen_ticks += 1
        elif height > config.HANDSTAND_RECOVERED_HEIGHT:
            self._fallen_ticks = 0
        return self._fallen_ticks * model.ctrl_dt() >= config.HANDSTAND_FALLEN_DELAY

    def compute_ctrl(self, command: np.ndarray) -> np.ndarray:
        """Read sensors and run the active policy. Does not touch the physics."""
        mode = self.mode
        if mode.policy is None:
            return self.default_pose
        obs = mode.observe(self.mj_model, self.mj_data, self._lagged_action, command)
        action = mode.policy.act(obs)
        self._lagged_action, self._last_action = self._last_action, action
        return mode.to_ctrl(self.mj_data.ctrl.copy(), self.default_pose, action,
                            mode.action_scale)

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
        self.mode = self.modes[WALK]  # Standing on four feet again.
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
