"""Live Go1 demo: MuJoCo viewer + 50 Hz control loop."""

import argparse
import os
import sys
import time

# Use GLFW's X11 build (XWayland), not its Wayland one. Under Wayland the
# viewer's buffer swap waits for a compositor frame callback that never comes
# while the window is hidden or occluded, which froze the whole demo (and the
# window had no title bar). Must be set before mujoco.viewer imports glfw.
os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402

from robotic_dog_assets import config, model, scene  # noqa: E402
from robotic_dog_assets.controller import Controller  # noqa: E402
from robotic_dog_assets.gamepad import OperatorInput  # noqa: E402

HELP_TEXT = (
    "Gamepad: left stick move/strafe, right stick turn, Y camera, Back reset, "
    "Start pause\n"
    "Keyboard: arrows move/turn, Home/End strafe, Enter stop, Delete reset, "
    "Insert camera"
)
# Scene cameras, in cycling order, used when the model has them.
FIXED_CAMERAS = ("overhead", "corner")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="robodog", description=__doc__)
    parser.add_argument(
        "--scene",
        choices=sorted(scene.SCENES),
        default="flat",
        help="flat: open ground (Phase 1); apartment: two rooms with furniture",
    )
    parser.add_argument(
        "--command",
        nargs=3,
        type=float,
        metavar=("X_VEL", "Y_VEL", "YAW_VEL"),
        help="fixed command instead of live input (m/s, m/s, rad/s)",
    )
    parser.add_argument(
        "--no-gamepad", action="store_true", help="keyboard input only"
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


def camera_names(mj_model: mujoco.MjModel) -> list[str]:
    fixed = [
        name for name in FIXED_CAMERAS
        if mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, name) >= 0
    ]
    return ["tracking", *fixed, "free"]


def set_camera(viewer, mj_model: mujoco.MjModel, name: str) -> None:
    """Call inside viewer.lock()."""
    cam = viewer.cam
    if name == "tracking":
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = mj_model.body("trunk").id
    elif name == "free":
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    else:
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = mj_model.camera(name).id


def overlay(source: str, command: np.ndarray, paused: bool, camera: str):
    status = "PAUSED" if paused else source
    text = (
        f"forward  {command[0]:+.2f} m/s\n"
        f"sideways {command[1]:+.2f} m/s\n"
        f"turn     {command[2]:+.2f} rad/s"
    )
    return [
        (mujoco.mjtFontScale.mjFONTSCALE_200, mujoco.mjtGridPos.mjGRID_TOPLEFT,
         "input\n\n\n\ncamera", f"{status}\n{text}\n{camera}"),
        (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
         HELP_TEXT, None),
    ]


def main(argv=None) -> None:
    args = parse_args(argv)

    mj_model = scene.load_scene(args.scene)
    mj_model.vis.quality.shadowsize = config.SHADOW_SIZE
    mj_data = mujoco.MjData(mj_model)
    policy = None
    if not args.no_policy:
        from robotic_dog_assets.policy import Policy

        print("loading policy and compiling...")
        policy = Policy()
    controller = Controller(mj_model, mj_data, policy)

    fixed_command = None
    if args.command:
        fixed_command = clamp_command(np.asarray(args.command))
        if not np.allclose(fixed_command, args.command):
            print(f"command clamped to trained range: {fixed_command}")
    operator = OperatorInput(
        model.command_limits(),
        use_gamepad=not args.no_gamepad and fixed_command is None,
    )
    print(f"input: {'fixed ' + str(fixed_command) if fixed_command is not None else operator.source}")
    ctrl_dt = model.ctrl_dt()

    cameras = camera_names(mj_model)
    camera = 0
    paused = False
    loop_times = []
    try:
        with mujoco.viewer.launch_passive(
            mj_model, mj_data, key_callback=operator.keyboard.key_callback
        ) as viewer:
            with viewer.lock():
                viewer.cam.distance, viewer.cam.elevation = 2.5, -20.0
                set_camera(viewer, mj_model, cameras[camera])
            next_tick = time.perf_counter()
            while viewer.is_running():
                tick_start = time.perf_counter()

                command, events = operator.poll()
                if fixed_command is not None:
                    command = fixed_command
                command = command.astype(np.float32)
                if "pause" in events:
                    paused = not paused

                with viewer.lock():
                    if "camera" in events:
                        camera = (camera + 1) % len(cameras)
                        set_camera(viewer, mj_model, cameras[camera])
                    if "reset" in events:
                        controller.reset()
                    if not paused:
                        ctrl = controller.compute_ctrl(command)
                        controller.apply(ctrl)
                viewer.set_texts(overlay(
                    "fixed command" if fixed_command is not None else operator.source,
                    command,
                    paused,
                    cameras[camera],
                ))
                viewer.sync()

                # Hold 50 Hz wall-clock; never free-run.
                next_tick += ctrl_dt
                sleep = next_tick - time.perf_counter()
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    next_tick = time.perf_counter()  # Fell behind; don't try to catch up.
                loop_times.append(time.perf_counter() - tick_start)

    except KeyboardInterrupt:
        pass  # Ctrl+C in the terminal quits too.

    if loop_times:
        dts = np.asarray(loop_times[1:] or loop_times)
        print(f"loop rate: {1.0 / dts.mean():.1f} Hz (target {1.0 / ctrl_dt:.0f} Hz)")
    if policy is not None:
        print(policy.latency_report())
    # mujoco.viewer runs glfw.init on its own thread but registers glfw.terminate
    # with atexit, so interpreter shutdown terminates GLFW from the wrong thread
    # and crashes (TLS assertion / heap corruption). All work is done; skip it.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
