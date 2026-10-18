"""Live Go1 demo: MuJoCo viewer + 50 Hz control loop."""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from robotic_dog_assets import model
from robotic_dog_assets.controller import Controller


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="robodog", description=__doc__)
    parser.add_argument(
        "--command",
        nargs=3,
        type=float,
        metavar=("X_VEL", "Y_VEL", "YAW_VEL"),
        help="fixed command instead of live input (m/s, m/s, rad/s)",
    )
    parser.add_argument(
        "--no-policy",
        action="store_true",
        help="hold the default pose instead of running the policy (debugging)",
    )
    return parser.parse_args(argv)


def clamp_command(command: np.ndarray) -> np.ndarray:
    limits = model.command_limits()
    return np.clip(command, -limits, limits).astype(np.float32)


def main(argv=None) -> None:
    args = parse_args(argv)

    mj_model = model.load_model()
    mj_data = mujoco.MjData(mj_model)
    policy = None
    if not args.no_policy:
        from robotic_dog_assets.policy import Policy

        print("loading policy and compiling...")
        policy = Policy()
    controller = Controller(mj_model, mj_data, policy)

    command = clamp_command(np.asarray(args.command or [0.0, 0.0, 0.0]))
    if args.command and not np.allclose(command, args.command):
        print(f"command clamped to trained range: {command}")
    ctrl_dt = model.ctrl_dt()

    loop_times = []
    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        next_tick = time.perf_counter()
        while viewer.is_running():
            tick_start = time.perf_counter()

            with viewer.lock():
                ctrl = controller.compute_ctrl(command)
                controller.apply(ctrl)
            viewer.sync()

            # Hold 50 Hz wall-clock; never free-run.
            next_tick += ctrl_dt
            sleep = next_tick - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_tick = time.perf_counter()  # Fell behind; don't try to catch up.
            loop_times.append(time.perf_counter() - tick_start)

    if loop_times:
        dts = np.asarray(loop_times[1:] or loop_times)
        print(f"loop rate: {1.0 / dts.mean():.1f} Hz (target {1.0 / ctrl_dt:.0f} Hz)")
    if policy is not None:
        print(policy.latency_report())


if __name__ == "__main__":
    main()
