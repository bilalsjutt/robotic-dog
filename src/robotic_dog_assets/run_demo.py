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
from robotic_dog_assets.camera import (  # noqa: E402
    TRACKING_DISTANCE,
    TRACKING_ELEVATION,
    CameraGuard,
    camera_names,
    set_camera,
)
from robotic_dog_assets.assist import Assist  # noqa: E402
from robotic_dog_assets.controller import Controller  # noqa: E402
from robotic_dog_assets.gamepad import OperatorInput  # noqa: E402
from robotic_dog_assets.sensors import RangeSensor  # noqa: E402

HELP_TEXT = (
    "Gamepad: left stick move/strafe, right stick turn, A assist, X rays, B box, "
    "Y camera, Back reset, Start pause\n"
    "Keyboard: arrows move/turn, Home/End strafe, Enter stop, Delete reset, "
    "Insert camera, F8 assist, F9 rays, F10 box"
)


def on_off(flag: bool) -> str:
    return "ON" if flag else "off"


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
        "--assist-strength",
        type=float,
        default=config.ASSIST_STRENGTH,
        help="obstacle assist strength: 0.5 gentle, 1 default, 2 strong",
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


def overlay(
    source: str,
    command: np.ndarray,
    paused: bool,
    camera: str,
    down: bool,
    assist_on: bool,
    rays_on: bool,
    ahead: float,
):
    """command is what the policy receives, i.e. after the assist."""
    status = "PAUSED" if paused else "FELL: standing up..." if down else source
    ahead_text = f"{ahead:.2f} m" if ahead < config.RAY_RANGE - 0.5 else "clear"
    labels = "input\nforward\nsideways\nturn\ncamera\nassist\nrays\nahead"
    values = (
        f"{status}\n"
        f"{command[0]:+.2f} m/s\n"
        f"{command[1]:+.2f} m/s\n"
        f"{command[2]:+.2f} rad/s\n"
        f"{camera}\n{on_off(assist_on)}\n{on_off(rays_on)}\n{ahead_text}"
    )
    return [
        (mujoco.mjtFontScale.mjFONTSCALE_200, mujoco.mjtGridPos.mjGRID_TOPLEFT,
         labels, values),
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

    sensor = RangeSensor(mj_model, mj_data)
    assist = Assist(sensor.angles, model.command_limits(), args.assist_strength)
    assist_on, rays_on = config.ASSIST_ON_AT_START, config.RAYS_ON_AT_START
    ahead = config.RAY_RANGE
    cameras = camera_names(mj_model)
    camera_guard = CameraGuard(mj_model, mj_data)
    stand_up_ticks = round(config.STAND_UP_DELAY / model.ctrl_dt())
    down_ticks = 0
    camera = 0
    paused = False
    loop_times = []
    try:
        with mujoco.viewer.launch_passive(
            mj_model, mj_data, key_callback=operator.keyboard.key_callback
        ) as viewer:
            with viewer.lock():
                viewer.cam.distance = TRACKING_DISTANCE
                viewer.cam.elevation = TRACKING_ELEVATION
                set_camera(viewer.cam, mj_model, cameras[camera])
            next_tick = time.perf_counter()
            while viewer.is_running():
                tick_start = time.perf_counter()

                command, events = operator.poll()
                if fixed_command is not None:
                    command = fixed_command
                command = command.astype(np.float32)
                if "pause" in events:
                    paused = not paused
                if "assist" in events:
                    assist_on = not assist_on
                    assist.reset()
                if "rays" in events:
                    rays_on = not rays_on

                with viewer.lock():
                    if "camera" in events:
                        camera = (camera + 1) % len(cameras)
                        set_camera(viewer.cam, mj_model, cameras[camera])
                    if "obstacle" in events and scene.has_obstacle(mj_model):
                        scene.toggle_obstacle(mj_model, mj_data)
                        # Positions only (no sensors), so the box shows up and
                        # is seen by the rays even while paused.
                        mujoco.mj_kinematics(mj_model, mj_data)
                    if "reset" in events:
                        controller.reset()
                        assist.reset()
                        down_ticks = 0
                    distances = sensor.read()
                    ahead = assist.front_clearance(distances)
                    if assist_on:
                        command = assist.adjust(command, distances)
                    viewer.user_scn.ngeom = 0
                    if rays_on:
                        sensor.draw(viewer.user_scn)
                    if not paused:
                        ctrl = controller.compute_ctrl(command)
                        controller.apply(ctrl)
                        down_ticks = down_ticks + 1 if controller.is_down() else 0
                        if down_ticks >= stand_up_ticks:
                            controller.stand_up()
                            down_ticks = 0
                    camera_guard.update(viewer.cam)
                viewer.set_texts(overlay(
                    "fixed command" if fixed_command is not None else operator.source,
                    command,
                    paused,
                    cameras[camera],
                    down_ticks > 0,
                    assist_on,
                    rays_on,
                    ahead,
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
