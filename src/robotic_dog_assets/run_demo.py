"""Live Go1 demo: MuJoCo viewer + 50 Hz control loop."""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from robotic_dog_assets import model


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="robodog", description=__doc__)
    parser.add_argument(
        "--no-policy",
        action="store_true",
        help="hold the default pose instead of running the policy (debugging)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    mj_model = model.load_model()
    mj_data = mujoco.MjData(mj_model)
    model.reset_to_home(mj_model, mj_data)

    default_pose = model.default_pose(mj_model)
    ctrl_dt = model.ctrl_dt()
    n_substeps = model.n_substeps()

    loop_times = []
    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        next_tick = time.perf_counter()
        while viewer.is_running():
            tick_start = time.perf_counter()

            ctrl = default_pose  # Stage 1: no policy yet.

            with viewer.lock():
                mj_data.ctrl[:] = ctrl
                for _ in range(n_substeps):
                    mujoco.mj_step(mj_model, mj_data)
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


if __name__ == "__main__":
    main()
