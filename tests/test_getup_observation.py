"""Parity: build_getup_observation on a plain MjData must equal Go1Getup's obs.

Same method as test_observation.py. The get-up obs has no linear velocity: it
starts at the gyro. A builder that kept the walking layout would be off by
three slots everywhere and the policy would flail without raising any error.
"""

import jax
import mujoco
import numpy as np
import pytest

from robotic_dog_assets import config, model
from robotic_dog_assets.observation import (
    GETUP_OBS_SIZE,
    build_getup_observation,
    build_handstand_observation,
)

ATOL = 1e-4  # MJX (float32) vs CPU MuJoCo (float64).
N_STEPS = 10


@pytest.fixture(scope="module")
def env():
    return model.load_env(noise_level=0.0, env_name=config.GETUP_ENV_NAME)


@pytest.fixture(scope="module")
def reset_state(env):
    # Key 1 drops the robot from 0.5 m in a random orientation (drop_from_height_prob).
    return jax.jit(env.reset)(jax.random.PRNGKey(1))


@pytest.fixture(scope="module")
def stepped(env, reset_state):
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


def _copy(env, state, sensors=True):
    mj_model = env.mj_model
    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[:] = np.asarray(state.data.qpos)
    mj_data.qvel[:] = np.asarray(state.data.qvel)
    if sensors:
        mj_data.sensordata[:] = np.asarray(state.data.sensordata)
        mj_data.site_xmat[:] = np.asarray(state.data.site_xmat).reshape(-1, 9)
    else:
        mujoco.mj_forward(mj_model, mj_data)
    return mj_model, mj_data


def test_sizes(env):
    assert env.observation_size["state"] == (GETUP_OBS_SIZE,)
    assert env.action_size == 12


def test_noise_disabled(env, reset_state):
    obs_again = env._get_obs(reset_state.data, dict(reset_state.info))["state"]
    np.testing.assert_array_equal(_env_obs(reset_state), np.asarray(obs_again))


def test_same_physics_as_the_walking_env(env):
    """Same gains, timestep and home pose: one demo model serves all policies."""
    walk = model.load_model()
    getup = env.mj_model
    assert (getup.nq, getup.nv, getup.nu) == (walk.nq, walk.nv, walk.nu)
    assert getup.opt.timestep == walk.opt.timestep
    assert env.n_substeps == model.n_substeps()
    np.testing.assert_array_equal(getup.actuator_gainprm, walk.actuator_gainprm)
    np.testing.assert_array_equal(getup.actuator_biasprm, walk.actuator_biasprm)
    np.testing.assert_array_equal(getup.dof_damping, walk.dof_damping)
    np.testing.assert_array_equal(getup.keyframe("home").qpos, walk.keyframe("home").qpos)
    assert model.action_scale(config.GETUP_ENV_NAME) == 0.5


def test_reset_state_matches(env, reset_state):
    """Sensors copied: the robot is still tumbling after the reset's settle
    steps, so mj_forward would re-read the gyro at a different instant."""
    assert np.asarray(reset_state.data.qpos)[2] < 0.2  # Fallen, not standing.
    mj_model, mj_data = _copy(env, reset_state)
    obs = build_getup_observation(mj_model, mj_data, np.asarray(reset_state.info["last_act"]))
    np.testing.assert_allclose(obs, _env_obs(reset_state), atol=ATOL)


def test_stepped_state_matches(env, stepped):
    """After real steps with non-zero actions; the action slot lags two steps."""
    state, actions = stepped
    mj_model, mj_data = _copy(env, state)
    obs = build_getup_observation(mj_model, mj_data, actions[-2])
    np.testing.assert_allclose(obs, _env_obs(state), atol=ATOL)


def test_action_slot_lags_two_steps(stepped):
    state, actions = stepped
    obs_action = _env_obs(state)[30:42]
    np.testing.assert_array_equal(obs_action, actions[-2])
    np.testing.assert_array_equal(np.asarray(state.info["last_act"]), actions[-1])


def test_starts_at_the_gyro_not_the_linear_velocity(env, stepped):
    """The handstand obs minus its first three slots (local_linvel)."""
    state, actions = stepped
    mj_model, mj_data = _copy(env, state)
    hand = build_handstand_observation(mj_model, mj_data, actions[-2])
    getup = build_getup_observation(mj_model, mj_data, actions[-2])
    np.testing.assert_array_equal(getup, hand[3:])
    np.testing.assert_allclose(getup[:3], mj_data.sensor("gyro").data, atol=1e-6)


def test_cpu_step_matches_mjx_step(env):
    """One step with the get-up mapping: ctrl = current joint angles + action * 0.5.

    From a standing reset (key 2): one step of a tumbling, many-contact fall
    diverges between MJX and CPU MuJoCo for reasons unrelated to the mapping.
    """
    reset_state = jax.jit(env.reset)(jax.random.PRNGKey(2))
    assert np.asarray(reset_state.data.qpos)[2] > 0.25
    action = np.full(env.action_size, 0.3, dtype=np.float32)
    mjx_state = jax.jit(env.step)(reset_state, action)

    mj_model, mj_data = _copy(env, reset_state, sensors=False)
    mj_data.ctrl[:] = mj_data.qpos[7:] + action * model.action_scale(config.GETUP_ENV_NAME)
    for _ in range(env.n_substeps):
        mujoco.mj_step(mj_model, mj_data)

    np.testing.assert_allclose(mj_data.ctrl, np.asarray(mjx_state.data.ctrl), atol=1e-5)
    obs = build_getup_observation(mj_model, mj_data, np.asarray(reset_state.info["last_act"]))
    # Gravity and joint angles. Joint velocities differ by up to ~1 rad/s after
    # one step: the two contact solvers disagree on the full-collision legs.
    np.testing.assert_allclose(obs[3:18], _env_obs(mjx_state)[3:18], atol=5e-2)
