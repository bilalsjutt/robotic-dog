"""Load the Go1 model exactly as the training environment built it.

The Playground env edits the MjModel in Python after loading the XML (timestep,
PD gains, ccd_iterations). Taking `env.mj_model` from the registry is the only
way to be sure those edits are present, so everything goes through here.
"""

import functools

import mujoco
import numpy as np

from robotic_dog_assets import config


@functools.cache
def load_env(noise_level: float | None = None):
    """Return the Playground Go1 joystick env on the JAX/CPU implementation."""
    from mujoco_playground import registry

    env_cfg = registry.get_default_config(config.ENV_NAME)
    env_cfg.impl = config.ENV_IMPL
    if noise_level is not None:
        env_cfg.noise_config.level = noise_level
    return registry.load(config.ENV_NAME, config=env_cfg)


def load_model() -> mujoco.MjModel:
    return load_env().mj_model


def env_config():
    return load_env()._config


def ctrl_dt() -> float:
    return env_config().ctrl_dt


def n_substeps() -> int:
    return load_env().n_substeps


def action_scale() -> float:
    return env_config().action_scale


def command_limits() -> np.ndarray:
    """Max |command| per component (x_vel, y_vel, yaw_vel) seen in training."""
    return np.asarray(env_config().command_config.a, dtype=np.float64)


def default_pose(mj_model: mujoco.MjModel) -> np.ndarray:
    return mj_model.keyframe("home").qpos[7:].copy()


def reset_to_home(mj_model: mujoco.MjModel, mj_data: mujoco.MjData) -> None:
    mujoco.mj_resetDataKeyframe(mj_model, mj_data, mj_model.keyframe("home").id)
    mujoco.mj_forward(mj_model, mj_data)
