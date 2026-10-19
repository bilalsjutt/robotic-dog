"""Load the trained PPO policy and expose act(obs) -> action.

Rebuilds the network exactly as the Colab notebook did: the Playground's tuned
Brax PPO network_factory, with running_statistics.normalize. The saved params are
(normalizer, policy, value); the normalizer is required.
"""

import functools
import time

import jax
import jax.numpy as jp
import numpy as np
from brax.io import model as brax_model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from mujoco_playground.config import locomotion_params

from robotic_dog_assets import config
from robotic_dog_assets import model


class Policy:
    def __init__(self, policy_path=config.POLICY_PATH, env_name=config.ENV_NAME):
        env = model.load_env(env_name=env_name)
        ppo_params = locomotion_params.brax_ppo_config(env_name)
        network_factory = functools.partial(
            ppo_networks.make_ppo_networks, **ppo_params.network_factory
        )
        ppo_network = network_factory(
            env.observation_size,
            env.action_size,
            preprocess_observations_fn=running_statistics.normalize,
        )
        params = brax_model.load_params(str(policy_path))
        inference_fn = ppo_networks.make_inference_fn(ppo_network)(
            params, deterministic=True
        )
        # The policy reads only obs["state"]; privileged_state is not needed.
        self._jit_fn = jax.jit(lambda obs: inference_fn({"state": obs}, None)[0])
        self.latencies: list[float] = []

        # Compile now, so the first viewer frame doesn't freeze for seconds.
        self.obs_size = env.observation_size["state"][0]
        self._jit_fn(jp.zeros(self.obs_size)).block_until_ready()

    def act(self, obs: np.ndarray) -> np.ndarray:
        start = time.perf_counter()
        action = np.asarray(self._jit_fn(jp.asarray(obs)))
        self.latencies.append(time.perf_counter() - start)
        return action

    def latency_report(self) -> str:
        if not self.latencies:
            return "policy latency: no calls"
        ms = np.asarray(self.latencies) * 1e3
        return (
            f"policy latency: mean {ms.mean():.2f} ms, "
            f"p95 {np.percentile(ms, 95):.2f} ms over {len(ms)} calls"
        )
