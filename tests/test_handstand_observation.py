"""Parity: build_handstand_observation on a plain MjData must equal Go1Handstand's obs.

Same method as test_observation.py. If this fails, the handstand policy thrashes
and collapses without raising any error.
"""

import jax
import mujoco
import numpy as np
import pytest

from robotic_dog_assets import config, model
from robotic_dog_assets.observation import (
    HANDSTAND_OBS_SIZE,
    build_handstand_observation,
    build_observation,
)

ATOL = 1e-4  # MJX (float32) vs CPU MuJoCo (float64).
N_STEPS = 10


@pytest.fixture(scope="module")
def env():
    return model.load_env(noise_level=0.0, env_name=config.HANDSTAND_ENV_NAME)


@pytest.fixture(scope="module")
def reset_state(env):
    return jax.jit(env.reset)(jax.random.PRNGKey(0))


@pytest.fixture(scope="module")
def stepped(env, reset_state):
    """Steps with random actions. Go1Handstand keeps no last_last_act, so the
    actions are recorded here: actions[-2] is what the obs should carry."""
    step = jax.jit(env.step)
    state = reset_state
    rng = np.random.default_rng(0)
    actions = []
    for _ in range(N_STEPS):
        action = rng.uniform(-1.0, 1.0, size=env.action_size).astype(np.float32)
        state = step(state, action)
        actions.append(action)
    return state, actions


def _env_obs(state) -> np.ndarray:
    return np.asarray(state.obs["state"])


def test_sizes(env):
    assert env.observation_size["state"] == (HANDSTAND_OBS_SIZE,)
    assert env.action_size == 12


def test_noise_disabled(env, reset_state):
    obs_again = env._get_obs(reset_state.data, dict(reset_state.info), None)["state"]
    np.testing.assert_array_equal(_env_obs(reset_state), np.asarray(obs_again))


def test_same_physics_as_the_walking_env(env):
    """One demo model serves both policies only if training edited it the same way."""
    walk = model.load_model()
    hand = env.mj_model
    assert (hand.nq, hand.nv, hand.nu) == (walk.nq, walk.nv, walk.nu)
    assert hand.opt.timestep == walk.opt.timestep
    assert env.n_substeps == model.n_substeps()
    np.testing.assert_array_equal(hand.actuator_gainprm, walk.actuator_gainprm)
    np.testing.assert_array_equal(hand.actuator_biasprm, walk.actuator_biasprm)
    np.testing.assert_array_equal(hand.dof_damping, walk.dof_damping)
    np.testing.assert_array_equal(hand.keyframe("home").qpos, walk.keyframe("home").qpos)


def test_reset_state_matches(env, reset_state):
    mj_model = env.mj_model
    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[:] = np.asarray(reset_state.data.qpos)
    mj_data.qvel[:] = np.asarray(reset_state.data.qvel)
    mujoco.mj_forward(mj_model, mj_data)

    obs = build_handstand_observation(
        mj_model, mj_data, np.asarray(reset_state.info["last_act"])
    )
    np.testing.assert_allclose(obs, _env_obs(reset_state), atol=ATOL)


def test_stepped_state_matches(env, stepped):
    """Slicing and ordering after real steps with non-zero actions.

    Sensors are copied as-is (they describe the pre-integration state after
    mj_step). The action slot holds the action from two steps ago.
    """
    state, actions = stepped
    lagged = actions[-2]
    mj_model = env.mj_model
    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[:] = np.asarray(state.data.qpos)
    mj_data.qvel[:] = np.asarray(state.data.qvel)
    mj_data.sensordata[:] = np.asarray(state.data.sensordata)
    mj_data.site_xmat[:] = np.asarray(state.data.site_xmat).reshape(-1, 9)

    obs = build_handstand_observation(mj_model, mj_data, lagged)
    np.testing.assert_allclose(obs, _env_obs(state), atol=ATOL)


def test_action_slot_lags_two_steps(stepped):
    """Pin the lag down, so a Playground upgrade that changes it fails."""
    state, actions = stepped
    obs_action = _env_obs(state)[33:45]
    np.testing.assert_array_equal(obs_action, actions[-2])
    np.testing.assert_array_equal(np.asarray(state.info["last_act"]), actions[-1])
    assert not np.allclose(obs_action, actions[-1])


def test_is_the_walking_obs_without_the_command(env, stepped):
    state, actions = stepped
    mj_model = env.mj_model
    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[:] = np.asarray(state.data.qpos)
    mj_data.qvel[:] = np.asarray(state.data.qvel)
    mujoco.mj_forward(mj_model, mj_data)
    walk = build_observation(mj_model, mj_data, actions[-2], np.ones(3, np.float32))
    hand = build_handstand_observation(mj_model, mj_data, actions[-2])
    np.testing.assert_array_equal(walk[:HANDSTAND_OBS_SIZE], hand)


def test_cpu_step_matches_mjx_step(env, reset_state):
    """One step on CPU MuJoCo vs MJX, with the incremental action mapping:
    ctrl = previous ctrl + action * 0.3 (not default_pose + ...)."""
    action = np.full(env.action_size, 0.3, dtype=np.float32)
    mjx_state = jax.jit(env.step)(reset_state, action)

    mj_model = env.mj_model
    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[:] = np.asarray(reset_state.data.qpos)
    mj_data.qvel[:] = np.asarray(reset_state.data.qvel)
    mj_data.ctrl[:] = np.asarray(reset_state.data.ctrl)
    mujoco.mj_forward(mj_model, mj_data)
    scale = model.action_scale(config.HANDSTAND_ENV_NAME)
    assert scale == 0.3
    mj_data.ctrl[:] = mj_data.ctrl + action * scale
    for _ in range(env.n_substeps):
        mujoco.mj_step(mj_model, mj_data)

    np.testing.assert_allclose(mj_data.ctrl, np.asarray(mjx_state.data.ctrl), atol=1e-6)
    obs = build_handstand_observation(
        mj_model, mj_data, np.asarray(reset_state.info["last_act"])
    )
    np.testing.assert_allclose(obs, _env_obs(mjx_state), atol=5e-2)


def test_reset_ctrl_is_the_home_pose(env, reset_state):
    """What the controller must set on entering handstand mode."""
    np.testing.assert_allclose(
        np.asarray(reset_state.data.ctrl), model.default_pose(env.mj_model), atol=1e-6
    )
