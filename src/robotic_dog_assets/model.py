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
def load_env(noise_level: float | None = None, env_name: str = config.ENV_NAME):
    """Return a Playground Go1 env (default: the joystick) on the JAX/CPU implementation."""
    from mujoco_playground import registry

    env_cfg = registry.get_default_config(env_name)
    env_cfg.impl = config.ENV_IMPL
    if noise_level is not None:
        env_cfg.noise_config.level = noise_level
    return registry.load(env_name, config=env_cfg)


def load_model() -> mujoco.MjModel:
    return load_env().mj_model


def apply_training_edits(mj_model: mujoco.MjModel) -> None:
    """The edits Go1Env.__init__ makes after loading the XML (go1/base.py).

    For models compiled outside the env (the apartment scene). tests/test_scene.py
    checks the result against env.mj_model, so the two cannot drift apart.
    """
    cfg = env_config()
    mj_model.opt.timestep = cfg.sim_dt
    mj_model.opt.ccd_iterations = 20
    mj_model.dof_damping[6:] = cfg.Kd
    mj_model.actuator_gainprm[:, 0] = cfg.Kp
    mj_model.actuator_biasprm[:, 1] = -cfg.Kp


def env_config(env_name: str = config.ENV_NAME):
    return load_env(env_name=env_name)._config


def ctrl_dt() -> float:
    return env_config().ctrl_dt


def n_substeps() -> int:
    return load_env().n_substeps


def action_scale(env_name: str = config.ENV_NAME) -> float:
    return env_config(env_name).action_scale


def command_limits() -> np.ndarray:
    """Max |command| per component (x_vel, y_vel, yaw_vel) seen in training."""
    return np.asarray(env_config().command_config.a, dtype=np.float64)


def default_pose(mj_model: mujoco.MjModel) -> np.ndarray:
    return mj_model.keyframe("home").qpos[7:].copy()


def reset_to_home(mj_model: mujoco.MjModel, mj_data: mujoco.MjData) -> None:
    mujoco.mj_resetDataKeyframe(mj_model, mj_data, mj_model.keyframe("home").id)
    mujoco.mj_forward(mj_model, mj_data)
