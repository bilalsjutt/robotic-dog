"""Parity: build_observation on a plain MjData must equal the Playground env's obs.

If this fails, the policy will twitch and collapse without raising any error.
"""

import jax
import mujoco
import numpy as np
import pytest

from robotic_dog_assets import model
from robotic_dog_assets.observation import build_observation

ATOL = 1e-4  # MJX (float32) vs CPU MuJoCo (float64).
N_STEPS = 10


@pytest.fixture(scope="module")
def env():
    return model.load_env(noise_level=0.0)


@pytest.fixture(scope="module")
def reset_state(env):
    return jax.jit(env.reset)(jax.random.PRNGKey(0))


@pytest.fixture(scope="module")
def stepped_state(env, reset_state):
    step = jax.jit(env.step)
    state = reset_state
    rng = np.random.default_rng(0)
    for _ in range(N_STEPS):
        action = rng.uniform(-1.0, 1.0, size=env.action_size).astype(np.float32)
        state = step(state, action)
    return state


def _env_obs(state) -> np.ndarray:
    return np.asarray(state.obs["state"])


def test_noise_disabled(env, reset_state):
    # Same state, two obs computations: identical only if no noise is added.
    obs_again = env._get_obs(reset_state.data, dict(reset_state.info))["state"]
    np.testing.assert_array_equal(_env_obs(reset_state), np.asarray(obs_again))


def test_reset_state_matches(env, reset_state):
    """CPU sensors recomputed from qpos/qvel match MJX's (reset ran forward)."""
    mj_model = env.mj_model
    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[:] = np.asarray(reset_state.data.qpos)
    mj_data.qvel[:] = np.asarray(reset_state.data.qvel)
    mujoco.mj_forward(mj_model, mj_data)

    obs = build_observation(
        mj_model,
        mj_data,
        np.asarray(reset_state.info["last_act"]),
        np.asarray(reset_state.info["command"]),
    )
    np.testing.assert_allclose(obs, _env_obs(reset_state), atol=ATOL)


def test_stepped_state_matches(env, stepped_state):
    """Slicing and ordering, with non-zero actions, after real steps.

    Sensors are copied as-is rather than recomputed: after mj_step they describe
    the pre-integration state, so mj_forward would legitimately differ.

    The action slot holds info["last_last_act"], not info["last_act"]: step()
    builds the obs before updating last_act (see observation.py, "Action lag").
    """
    lagged = np.asarray(stepped_state.info["last_last_act"])
    assert np.abs(lagged).max() > 0.1
    mj_model = env.mj_model
    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[:] = np.asarray(stepped_state.data.qpos)
    mj_data.qvel[:] = np.asarray(stepped_state.data.qvel)
    mj_data.sensordata[:] = np.asarray(stepped_state.data.sensordata)
    mj_data.site_xmat[:] = np.asarray(stepped_state.data.site_xmat).reshape(-1, 9)

    obs = build_observation(
        mj_model, mj_data, lagged, np.asarray(stepped_state.info["command"])
    )
    np.testing.assert_allclose(obs, _env_obs(stepped_state), atol=ATOL)


def test_action_slot_lags_two_steps(env, stepped_state):
    """Pin the training quirk down, so a Playground upgrade that changes it fails."""
    obs_action = _env_obs(stepped_state)[33:45]
    np.testing.assert_array_equal(
        obs_action, np.asarray(stepped_state.info["last_last_act"])
    )
    assert not np.allclose(obs_action, np.asarray(stepped_state.info["last_act"]))


def test_cpu_step_matches_mjx_step(env, reset_state):
    """One policy step on CPU MuJoCo vs MJX from the same state.

    Catches timing mistakes (e.g. an extra mj_forward, or wrong substep count)
    that copying sensordata would hide. Looser tolerance: the two engines'
    solvers differ slightly.
    """
    action = np.full(env.action_size, 0.3, dtype=np.float32)
    mjx_state = jax.jit(env.step)(reset_state, action)

    mj_model = env.mj_model
    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[:] = np.asarray(reset_state.data.qpos)
    mj_data.qvel[:] = np.asarray(reset_state.data.qvel)
    mj_data.ctrl[:] = np.asarray(reset_state.data.ctrl)
    mujoco.mj_forward(mj_model, mj_data)
    mj_data.ctrl[:] = model.default_pose(mj_model) + action * model.action_scale()
    for _ in range(model.n_substeps()):
        mujoco.mj_step(mj_model, mj_data)

    # The action slot lags: after the first step it still holds reset's zeros.
    obs = build_observation(
        mj_model,
        mj_data,
        np.asarray(reset_state.info["last_act"]),
        np.asarray(reset_state.info["command"]),
    )
    np.testing.assert_allclose(obs, _env_obs(mjx_state), atol=5e-2)
