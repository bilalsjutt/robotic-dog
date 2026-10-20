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

from robotic_dog_assets import config, model, scene
from robotic_dog_assets.observation import (
    build_getup_observation,
    build_handstand_observation,
    build_observation,
)

WALK = "walk"
HANDSTAND = "handstand"
GETUP = "getup"


def _absolute(mj_data, default_pose, action, scale):
    """Joystick.step: targets recomputed from the default pose every step."""
    return default_pose + action * scale


def _incremental(mj_data, default_pose, action, scale):
    """Handstand.step: each step nudges the existing targets (data.ctrl)."""
    return mj_data.ctrl + action * scale


def _from_joints(mj_data, default_pose, action, scale):
    """Getup.step: each step offsets the CURRENT joint angles (qpos[7:])."""
    return mj_data.qpos[7:] + action * scale


@dataclass(frozen=True)
class PolicyMode:
    name: str
    policy: object | None  # Policy.act(obs) -> action; None holds the default pose.
    observe: Callable  # (mj_model, mj_data, lagged_action, command) -> obs
    to_ctrl: Callable  # (mj_data, default_pose, action, scale) -> new ctrl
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


def getup_mode(policy) -> PolicyMode:
    return PolicyMode(
        GETUP, policy,
        lambda m, d, lagged, command: build_getup_observation(m, d, lagged),
        _from_joints, model.action_scale(config.GETUP_ENV_NAME), takes_command=False,
    )


# What watch_fall() reports to the demo loop.
RECOVERING = "recovering"  # Fallen: the get-up policy has taken over.
RECOVERED = "recovered"  # Standing again: the walking policy is back.
RECOVERY_FAILED = "recovery failed"  # Get-up timed out: stood up by teleport.
STOOD_UP = "stood up"  # No get-up policy: stood up by teleport.


class Controller:
    def __init__(self, mj_model: mujoco.MjModel, mj_data: mujoco.MjData, policy=None,
                 handstand_policy=None, getup_policy=None):
        self.mj_model = mj_model
        self.mj_data = mj_data
        self.modes = {WALK: walk_mode(policy)}
        if handstand_policy is not None:
            self.modes[HANDSTAND] = handstand_mode(handstand_policy)
        if getup_policy is not None:
            self.modes[GETUP] = getup_mode(getup_policy)
        self.default_pose = model.default_pose(mj_model)
        self.n_substeps = model.n_substeps()
        self._robot_geoms = _robot_collision_geoms(mj_model)
        self._walk_contype = mj_model.geom_contype[self._robot_geoms].copy()
        self._walk_conaffinity = mj_model.geom_conaffinity[self._robot_geoms].copy()
        self.reset()

    @property
    def policy(self):
        return self.mode.policy

    def reset(self) -> None:
        model.reset_to_home(self.mj_model, self.mj_data)
        self._set_mode(WALK)
        self._clear_actions()

    def _set_mode(self, name: str) -> None:
        self.mode = self.modes[name]
        self._full_body_collisions(name == GETUP)

    def _full_body_collisions(self, on: bool) -> None:
        """Get-up was trained with every leg geom touching the floor
        (go1_mjx_fullcollisions.xml); walking only with the feet. Without its
        calves and hips on the floor the get-up policy has nothing to push
        against and stays crouched, so they collide only in get-up mode."""
        m, geoms = self.mj_model, self._robot_geoms
        if on:
            m.geom_contype[geoms] = scene.ROBOT_CONTYPE
            m.geom_conaffinity[geoms] = scene.ROBOT_CONAFFINITY
        else:
            m.geom_contype[geoms] = self._walk_contype
            m.geom_conaffinity[geoms] = self._walk_conaffinity
        # The broad phase filters on per-body masks that the compiler ORs
        # together from the geoms; recompute them, or nothing changes.
        for body in np.unique(m.geom_bodyid[geoms]):
            in_body = m.geom_bodyid == body
            m.body_contype[body] = np.bitwise_or.reduce(m.geom_contype[in_body])
            m.body_conaffinity[body] = np.bitwise_or.reduce(m.geom_conaffinity[in_body])

    def _clear_actions(self) -> None:
        # Two-deep buffer: the obs carries the action from two ticks ago, as in
        # training (see observation.py, "Action lag").
        self._last_action = np.zeros(self.mj_model.nu, dtype=np.float32)
        self._lagged_action = np.zeros(self.mj_model.nu, dtype=np.float32)
        self._fallen_ticks = 0
        self._down_ticks = 0  # watch_fall's dwell counters.
        self._standing_ticks = 0
        self._getup_ticks = 0
        self._rolled_ticks = 0
        self._settle_ticks = 0
        self._stand_targets = None  # Scripted stand: one PD target per tick.

    def switch(self, name: str) -> None:
        """Hand the robot to another policy, from whatever state it is in."""
        self._set_mode(name)
        self._clear_actions()
        if name == HANDSTAND:
            # The handstand's actions are increments on data.ctrl; its training
            # reset started them from the home pose, not the walker's last targets.
            self.mj_data.ctrl[:] = self.default_pose
        elif name == GETUP:
            # Its training reset set ctrl to the joint angles it started from.
            self.mj_data.ctrl[:] = self.mj_data.qpos[7:]

    def handstand_refusal(self) -> str | None:
        """Why the robot may not start a handstand now, or None if it may."""
        if HANDSTAND not in self.modes:
            return "no handstand policy loaded"
        if self.mode.name == GETUP:
            return "handstand refused: recovering from a fall"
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

    def gravity_error(self) -> float:
        """Getup's orientation error: 0 upright, 2 on its side, 4 on its back."""
        imu = self.mj_data.site_xmat[self.mj_model.site("imu").id].reshape(3, 3)
        # Body-frame gravity is imu.T @ (0, 0, -1) = -imu[2].
        return float(np.sum(np.square(imu[2] - [0.0, 0.0, 1.0])))

    @property
    def settling(self) -> bool:
        """The walker has just taken over from get-up and gets no command yet."""
        return self._settle_ticks > 0

    def watch_fall(self) -> str | None:
        """Call once per tick after apply(). Detects a fall, hands the robot to
        the get-up policy and back; returns one of the events above, or None.

        Both hand-overs need their condition held for a dwell time, and the
        enter and exit thresholds are far apart, so the two policies cannot
        flap at a boundary. Never acts in handstand mode: the handstand is
        meant to be tilted, and has its own fall test (handstand_fallen).
        """
        name = self.mode.name
        if name == HANDSTAND:
            self._down_ticks = 0
            return None
        dt = model.ctrl_dt()
        d = self.mj_data
        if name == GETUP:
            self._getup_ticks += 1
            if self._getup_ticks * dt >= config.GETUP_TIMEOUT:
                self.stand_up()
                return RECOVERY_FAILED
            still = (np.linalg.norm(d.qvel[:3]) < config.GETUP_STILL_SPEED
                     and np.linalg.norm(d.qvel[3:6]) < config.GETUP_STILL_RATE)
            if self._stand_targets is None:
                rolled = still and self.gravity_error() < config.GETUP_ROLLED_ERROR
                self._rolled_ticks = self._rolled_ticks + 1 if rolled else 0
                low = d.qpos[2] < config.GETUP_TARGET_HEIGHT - config.GETUP_HEIGHT_TOLERANCE
                if low and self._rolled_ticks * dt >= config.GETUP_ROLLED_DELAY:
                    self._stand_targets = list(self._stand_up_targets())
                    self._standing_ticks = 0
                    return None
            elif not self._stand_targets and self.gravity_error() > config.GETUP_ROLLED_ERROR:
                # The stand finished but tipped it: let the policy roll it again.
                getup_ticks = self._getup_ticks
                self.switch(GETUP)
                self._getup_ticks = getup_ticks  # The timeout still counts.
                return None
            standing = (
                self.gravity_error() < config.GETUP_UPRIGHT_ERROR
                and abs(d.qpos[2] - config.GETUP_TARGET_HEIGHT) < config.GETUP_HEIGHT_TOLERANCE
                and still
            )
            self._standing_ticks = self._standing_ticks + 1 if standing else 0
            if self._standing_ticks * dt >= config.GETUP_EXIT_DELAY:
                getup_ticks = self._getup_ticks
                self.switch(WALK)
                self._getup_ticks = getup_ticks  # For recovery_time.
                self._settle_ticks = round(config.GETUP_SETTLE / dt)
                return RECOVERED
            return None
        if self._settle_ticks:
            return None
        if GETUP in self.modes:
            fallen = (self.gravity_error() > config.GETUP_ENTER_ERROR
                      or d.qpos[2] < config.GETUP_ENTER_HEIGHT)
            delay = config.GETUP_ENTER_DELAY
        else:
            fallen, delay = self.is_down(), config.STAND_UP_DELAY
        self._down_ticks = self._down_ticks + 1 if fallen else 0
        if self._down_ticks * dt < delay:
            return None
        if GETUP in self.modes:
            self.switch(GETUP)
            return RECOVERING
        self.stand_up()
        return STOOD_UP

    def _stand_up_targets(self):
        """PD targets, one per tick, from the current pose to standing."""
        home = self.default_pose.reshape(4, 3)
        start = self.mj_data.qpos[7:].reshape(4, 3).copy()
        fold = start.copy()
        fold[:, 0] = home[:, 0]
        fold[:, 2] = config.GETUP_FOLD_CALF
        tuck = fold.copy()
        tuck[:, 1] = config.GETUP_TUCK_THIGH
        poses = [start, fold, tuck, home, home]
        for a, b, seconds in zip(poses, poses[1:], config.GETUP_STAND_STAGES):
            n = max(1, round(seconds / model.ctrl_dt()))
            for i in range(1, n + 1):
                s = i / n
                s = s * s * (3 - 2 * s)  # Smoothstep: no jerk at either end.
                yield (a + (b - a) * s).ravel()

    @property
    def recovery_phase(self) -> str:
        """For the HUD, while in get-up mode."""
        return "rolling upright" if self._stand_targets is None else "standing up"

    @property
    def recovery_time(self) -> float:
        return self._getup_ticks * model.ctrl_dt()

    @property
    def falling(self) -> bool:
        """Down, and about to be recovered (for the HUD)."""
        return self._down_ticks > 0

    def compute_ctrl(self, command: np.ndarray) -> np.ndarray:
        """Read sensors and run the active policy. Does not touch the physics."""
        mode = self.mode
        if self._settle_ticks:
            self._settle_ticks -= 1
            command = np.zeros_like(command)
        if self._stand_targets is not None:
            if self._stand_targets:
                return self._stand_targets.pop(0)
            return self.default_pose  # Done: hold until watch_fall hands over.
        if mode.policy is None:
            return self.default_pose
        obs = mode.observe(self.mj_model, self.mj_data, self._lagged_action, command)
        action = mode.policy.act(obs)
        self._lagged_action, self._last_action = self._last_action, action
        return mode.to_ctrl(self.mj_data, self.default_pose, action,
                            mode.action_scale).copy()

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
        self._set_mode(WALK)  # Walking collisions for the overlap test, too.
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


def _robot_collision_geoms(mj_model: mujoco.MjModel) -> np.ndarray:
    """The robot's collision geoms (feet included), not its visual meshes."""
    trunk = mj_model.body("trunk").id
    return np.flatnonzero(
        (mj_model.body_rootid[mj_model.geom_bodyid] == trunk)
        & (mj_model.geom_group == scene.COLLISION_GROUP)
    )


def _yaw(quat: np.ndarray) -> float:
    w, x, y, z = quat
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _nearby_offsets():
    """(0, 0), then rings of 8 points out to 1 m."""
    yield np.zeros(2)
    for radius in (0.25, 0.5, 0.75, 1.0):
        for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            yield radius * np.array([np.cos(angle), np.sin(angle)])
