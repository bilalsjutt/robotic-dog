"""Check a get-up policy in its own training env before using it in the demo.

    uv run python -m robotic_dog_assets.check_getup [weights]  (default: config path)

Rolls the policy out from random falls in Go1Getup (noise off, as the demo
runs it) and reports how many episodes end standing: upright and within
GETUP_HEIGHT_TOLERANCE of 0.275 m. A policy that passes most of them stands
up by itself and needs no scripted finish (controller._stand_up_targets).
"""

import sys
from pathlib import Path

import jax
import numpy as np

from robotic_dog_assets import config, model
from robotic_dog_assets.policy import Policy

EPISODES = 16
SECONDS = 5.0


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0]) if argv else config.GETUP_POLICY_PATH
    env = model.load_env(noise_level=0.0, env_name=config.GETUP_ENV_NAME)
    policy = Policy(path, config.GETUP_ENV_NAME)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    stood = 0
    for episode in range(EPISODES):
        state = reset(jax.random.PRNGKey(episode))
        for _ in range(round(SECONDS / env.dt)):
            state = step(state, policy.act(np.asarray(state.obs["state"])))
        gravity = np.asarray(env.get_gravity(state.data))
        error = float(np.sum(np.square(gravity - [0.0, 0.0, -1.0])))
        height = float(state.data.qpos[2])
        ok = (error < config.GETUP_UPRIGHT_ERROR
              and abs(height - config.GETUP_TARGET_HEIGHT) < config.GETUP_HEIGHT_TOLERANCE)
        stood += ok
        print(f"episode {episode:2d}: height {height:.3f} m, gravity error {error:.4f}"
              f"  {'STANDING' if ok else '-'}")
    print(f"{path.name}: stood up in {stood}/{EPISODES} episodes")


if __name__ == "__main__":
    main()
