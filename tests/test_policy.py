"""Smoke test: Policy.act on our observation == Brax inference on the env's obs."""

import jax
import mujoco
import numpy as np
import pytest

from robotic_dog_assets import model
from robotic_dog_assets.observation import build_observation
from robotic_dog_assets.policy import Policy


@pytest.fixture(scope="module")
def policy():
    return Policy()


def test_act_matches_env_obs(policy):
    env = model.load_env(noise_level=0.0)
    state = jax.jit(env.reset)(jax.random.PRNGKey(1))

    mj_model = env.mj_model
    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[:] = np.asarray(state.data.qpos)
    mj_data.qvel[:] = np.asarray(state.data.qvel)
    mujoco.mj_forward(mj_model, mj_data)
    obs = build_observation(
        mj_model,
        mj_data,
        np.asarray(state.info["last_act"]),
        np.asarray(state.info["command"]),
    )

    ours = policy.act(obs)
    theirs = policy.act(np.asarray(state.obs["state"]))
    assert ours.shape == (env.action_size,)
    assert np.all(np.abs(ours) <= 1.0)
    np.testing.assert_allclose(ours, theirs, atol=1e-3)


def test_latency_under_control_period(policy):
    obs = np.zeros(48, dtype=np.float32)
    for _ in range(200):
        policy.act(obs)
    assert np.percentile(policy.latencies[-200:], 95) < model.ctrl_dt() / 4
