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
from robotic_dog_assets.controller import (  # noqa: E402
    GETUP,
    HANDSTAND,
    RECOVERED,
    RECOVERING,
    RECOVERY_FAILED,
    STOOD_UP,
    WALK,
    Controller,
)
from robotic_dog_assets.gamepad import OperatorInput  # noqa: E402
from robotic_dog_assets.language import GroqClient, Interpreter  # noqa: E402
from robotic_dog_assets.navigation import (  # noqa: E402
    SENSED_RANGE,
    Navigator,
    draw_route,
    load_places,
    load_rooms,
    overrides,
)
from robotic_dog_assets.sensors import RangeSensor  # noqa: E402
from robotic_dog_assets.tasks import TaskQueue  # noqa: E402
from robotic_dog_assets.textinput import HELP as TEXT_HELP  # noqa: E402
from robotic_dog_assets.textinput import TextCommands  # noqa: E402
from robotic_dog_assets.voice import MAX_SECONDS as MAX_TALK  # noqa: E402
from robotic_dog_assets.voice import Recorder, level_problem  # noqa: E402

HELP_TEXT = (
    "Gamepad: left stick move/strafe, right stick turn, A assist, X rays, B box, "
    "Y camera, LB cancel plan, RB hold to talk, RS click handstand, Back reset, "
    "Start pause\n"
    "Keyboard: arrows move/turn, Home/End strafe, Enter stop, Delete reset, "
    "Insert camera, F8 assist, F9 rays, F10 box, F11 talk on/off, F12 handstand\n"
    "Terminal: any instruction ('go to the kitchen, then come back'), stop, "
    "where am i, list places"
)
_HEARD_CHARS = 60
SUSPENDED = {HANDSTAND: "suspended (handstand)", GETUP: "suspended (recovering)"}
WARM_UP = 1.0  # s of rendering, robot not stepped, before the control loop.


def busy_text(tasks, navigator) -> str:
    """What the robot is doing, for the language model's context."""
    if tasks.busy:
        return f"running the plan {tasks.describe()}"
    if navigator.active:
        return f"going to {navigator.status.goal}"
    return ""


def handle_text(command, navigator, tasks, interpreter, mj_data, operator) -> str:
    """Run one typed command; returns the reply for the terminal and HUD."""
    verb, arg = command
    if verb == "help":
        return TEXT_HELP
    if navigator is None:
        return "navigation needs a map: run with --scene house or --scene apartment"
    if verb == "stop":
        operator.keyboard.stop()
        tasks.clear()
        return navigator.cancel("stopped")
    if verb == "where":
        return navigator.where(mj_data)
    if verb == "list":
        return "places: " + ", ".join(navigator.places)
    interpreter.submit_text(arg, navigator.nearest_place(mj_data), busy_text(tasks, navigator))
    return f'understanding "{arg}"...'


def apply_result(result, tasks, operator) -> str:
    """Queue an interpreted instruction; returns the message to show."""
    via = result.source + (f" ({result.note})" if result.note else "")
    print(f'heard: "{result.transcript}"  via: {via or "-"}')
    if result.error:
        return result.error
    operator.keyboard.stop()  # A stale key latch would count as an override.
    tasks.load(result.actions)
    if all(a.kind == "say" for a in result.actions):
        return f'says: "{tasks.said}"'
    return "plan: " + " > ".join(map(str, result.actions))


def voice_state(recorder, interpreter) -> str:
    if recorder.recording:
        return f"LISTENING {recorder.elapsed:.1f}s"
    if interpreter.state:
        return interpreter.state + "..."
    if not interpreter.online:
        return "offline: type instructions"
    if not recorder.available:
        return "no microphone recorder: type instructions"
    return "hold RB (or F11) to talk"


def on_off(flag: bool) -> str:
    return "ON" if flag else "off"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="robodog", description=__doc__)
    parser.add_argument(
        "--scene",
        choices=sorted(scene.SCENES),
        default="flat",
        help="flat: open ground (Phase 1); apartment: two rooms with furniture; "
        "house: furnished four-room house (MolmoSpaces)",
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
    nav_status=None,
    message: str = "",
    language=None,
    policy: str = WALK,
    recovery: str = "",
):
    """command is what the policy receives, i.e. after the assist.

    recovery: what get-up mode is doing ("rolling upright"), shown as input.
    """
    suspended = SUSPENDED.get(policy)
    status = "PAUSED" if paused else "FELL: about to recover..." if down else source
    if policy == HANDSTAND and not paused:
        status = "none: the handstand takes no command"
    elif policy == GETUP and not paused:
        status = f"none: RECOVERING, {recovery}"
    ahead_text = f"{ahead:.2f} m" if ahead < config.RAY_RANGE - 0.5 else "clear"
    labels = "POLICY\ninput\nforward\nsideways\nturn\ncamera\nassist\nrays\nahead"
    values = (
        f"{'RECOVERING' if policy == GETUP else policy.upper()}\n{status}\n"
        f"{command[0]:+.2f} m/s\n"
        f"{command[1]:+.2f} m/s\n"
        f"{command[2]:+.2f} rad/s\n"
        f"{camera}\n{suspended or on_off(assist_on)}\n"
        f"{on_off(rays_on)}\n{ahead_text}"
    )
    if nav_status is not None:
        labels += "\ngoal\nnav"
        remaining = (
            f" {nav_status.remaining:.1f} m"
            if nav_status.state in ("driving", "stuck") else ""
        )
        nav_text = suspended or f"{nav_status.state}{remaining}"
        values += f"\n{nav_status.goal or '-'}\n{nav_text}"
    texts = [
        (mujoco.mjtFontScale.mjFONTSCALE_200, mujoco.mjtGridPos.mjGRID_TOPLEFT,
         labels, values),
        (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
         HELP_TEXT, None),
    ]
    if language is not None:
        voice, heard, plan, via = language
        if len(heard) > _HEARD_CHARS:
            heard = heard[: _HEARD_CHARS - 3] + "..."
        texts.append((
            mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPRIGHT,
            "voice\nheard\nplan\nvia\ninfo",
            f"{voice}\n{heard or '-'}\n{plan}\n{via or '-'}\n{message or '-'}",
        ))
    elif message:
        texts.append((mujoco.mjtFontScale.mjFONTSCALE_150,
                      mujoco.mjtGridPos.mjGRID_TOPRIGHT, message, None))
    return texts


def main(argv=None) -> None:
    args = parse_args(argv)

    mj_model = scene.load_scene(args.scene)
    mj_model.vis.quality.shadowsize = config.SHADOW_SIZE
    mj_data = mujoco.MjData(mj_model)
    policy = handstand_policy = getup_policy = None
    if not args.no_policy:
        from robotic_dog_assets.policy import Policy

        print("loading policy and compiling...")
        policy = Policy()
        if config.HANDSTAND_POLICY_PATH.exists():
            print("loading handstand policy and compiling...")
            handstand_policy = Policy(config.HANDSTAND_POLICY_PATH, config.HANDSTAND_ENV_NAME)
        else:
            print(f"no handstand policy at {config.HANDSTAND_POLICY_PATH}: handstand off")
        if config.GETUP_POLICY_PATH.exists():
            print("loading get-up policy and compiling...")
            getup_policy = Policy(config.GETUP_POLICY_PATH, config.GETUP_ENV_NAME)
        else:
            print(f"no get-up policy at {config.GETUP_POLICY_PATH}: falls end in a reset")
    controller = Controller(mj_model, mj_data, policy, handstand_policy, getup_policy)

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
    navigator = None
    if args.scene in scene.LAYOUTS:
        layout = scene.LAYOUTS[args.scene]()
        navigator = Navigator(mj_model, load_places(layout), rooms=load_rooms(layout))
    views = layout["cameras"].get("rooms", {}) if args.scene in scene.LAYOUTS else {}
    tasks = TaskQueue(navigator) if navigator is not None else None
    api_key = config.groq_api_key()
    interpreter = Interpreter(
        navigator.places if navigator is not None else [],
        GroqClient(api_key) if api_key else None,
    )
    recorder = Recorder()
    if navigator is not None:
        print("language: " + (
            f"Groq ({config.LLM_MODEL}, {config.WHISPER_MODEL})" if api_key
            else "offline keyword matching (set GROQ_API_KEY for voice and the LLM)"
        ))
    heard, via = "", ""
    text = TextCommands()
    if text.enabled:
        print(f"type in this terminal while the demo runs. {TEXT_HELP}")
    message = ""
    cameras = camera_names(mj_model, views)
    camera_guard = CameraGuard(mj_model, mj_data)
    camera = 0
    paused = False
    loop_times = []
    try:
        with mujoco.viewer.launch_passive(
            mj_model, mj_data, key_callback=operator.keyboard.key_callback,
            # Hide the viewer's side panels so the scene fills the window
            # (Tab / Shift+Tab still bring them back).
            show_left_ui=False, show_right_ui=False,
        ) as viewer:
            with viewer.lock():
                viewer.cam.distance = TRACKING_DISTANCE
                viewer.cam.elevation = TRACKING_ELEVATION
                set_camera(viewer.cam, mj_model, cameras[camera], views)
            # Let the viewer draw its first frames before the clock starts: the
            # first frames upload every texture (~100 MB in the house) and would
            # otherwise stall the first control ticks.
            warm_up_end = time.perf_counter() + WARM_UP
            while viewer.is_running() and time.perf_counter() < warm_up_end:
                viewer.sync()
                time.sleep(ctrl_dt)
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
                manual = command

                with viewer.lock():
                    if "camera" in events:
                        camera = (camera + 1) % len(cameras)
                        set_camera(viewer.cam, mj_model, cameras[camera], views)
                    if "obstacle" in events and scene.has_obstacle(mj_model):
                        scene.toggle_obstacle(mj_model, mj_data)
                        # Positions only (no sensors), so the box shows up and
                        # is seen by the rays even while paused.
                        mujoco.mj_kinematics(mj_model, mj_data)
                    if "handstand" in events:
                        if controller.mode.name == HANDSTAND:
                            controller.switch(WALK)
                            message = "walking again"
                        elif (refusal := controller.handstand_refusal()) is not None:
                            message = refusal
                        else:
                            if navigator is not None:
                                navigator.cancel("handstand")
                                tasks.clear()
                            operator.keyboard.stop()
                            assist.reset()
                            controller.switch(HANDSTAND)
                            message = "HANDSTAND: navigation and assist suspended"
                        print(message)
                    # Handstand and get-up take no command: sticks, navigation,
                    # tasks and the assist all wait.
                    no_command = not controller.mode.takes_command
                    if no_command:
                        command = manual = np.zeros(3, np.float32)
                    if "reset" in events:
                        controller.reset()
                        assist.reset()
                        if navigator is not None:
                            message = navigator.cancel("reset")
                        if tasks is not None:
                            tasks.clear()
                    for typed in text.poll():
                        message = handle_text(
                            typed, navigator, tasks, interpreter, mj_data, operator
                        )
                        print(message)
                    if navigator is not None:
                        talk = [e for e in events if e.startswith("talk")]
                        if recorder.recording and recorder.elapsed > MAX_TALK:
                            talk.append("talk_end")
                        for event in talk:
                            starting = event == "talk_start" or (
                                event == "talk_toggle" and not recorder.recording
                            )
                            if starting and not interpreter.online:
                                message = "voice needs GROQ_API_KEY: type the instruction"
                            elif starting and not recorder.start():
                                message = message if recorder.available else (
                                    "no pw-record or arecord: type the instruction")
                            elif not starting and recorder.recording:
                                wav = recorder.stop()
                                problem = wav and level_problem(wav)
                                if wav is None:
                                    message = "too short: hold the button while speaking"
                                elif problem:
                                    message = problem
                                    wav.unlink(missing_ok=True)
                                else:
                                    interpreter.submit_audio(
                                        wav, navigator.nearest_place(mj_data),
                                        busy_text(tasks, navigator),
                                    )
                        for result in interpreter.poll():
                            heard = result.transcript
                            via = result.source + (
                                f" ({result.note})" if result.note else "")
                            if controller.mode.name == HANDSTAND:
                                message = "navigation suspended in handstand: RS / F12 to walk"
                            elif controller.mode.name == GETUP:
                                message = "recovering from a fall: give the instruction again after"
                            else:
                                message = apply_result(result, tasks, operator)
                            print(message)
                    if navigator is not None and (navigator.active or tasks.busy) and overrides(
                        manual, events
                    ):
                        tasks.clear()
                        message = navigator.cancel("manual override")
                        print(message)
                    distances = sensor.read()
                    ahead = assist.front_clearance(distances)
                    no_command = not controller.mode.takes_command  # reset leaves it.
                    handstand = controller.mode.name == HANDSTAND
                    if tasks is not None and not paused and not no_command:
                        update = tasks.update(mj_data)
                        if update and update != message:
                            message = update
                            print(message)
                    if navigator is not None and not paused and not no_command:
                        was = navigator.status.state
                        auto = navigator.update(mj_data, sensor.hit_points(SENSED_RANGE))
                        if auto is not None:
                            command = auto.astype(np.float32)
                        if navigator.status.state != was and navigator.status.message:
                            message = navigator.status.message
                            print(message)
                    if assist_on and not no_command:  # It acts on velocity commands.
                        command = assist.adjust(command, distances)
                    viewer.user_scn.ngeom = 0
                    if rays_on:
                        sensor.draw(viewer.user_scn)
                    if navigator is not None and navigator.active:
                        draw_route(viewer.user_scn, navigator.path, navigator.goal_xy)
                    if not paused:
                        ctrl = controller.compute_ctrl(command)
                        controller.apply(ctrl)
                        if handstand:
                            # Nose-down reads as "down" to the walking check:
                            # the handstand has its own fall test.
                            if controller.handstand_fallen():
                                controller.switch(WALK)
                                message = "handstand: fell, walking policy back"
                                print(message)
                        fall = controller.watch_fall()  # Does nothing in handstand.
                        if fall == RECOVERING:
                            operator.keyboard.stop()
                            assist.reset()
                            message = "RECOVERING: fell over, getting back up"
                            if navigator is not None and (navigator.active or tasks.busy):
                                tasks.clear()
                                navigator.cancel("fell over")
                                message += " (goal dropped)"
                        elif fall == RECOVERED:
                            message = (f"back on its feet in {controller.recovery_time:.1f} s:"
                                       " walking")
                        elif fall == RECOVERY_FAILED:
                            message = "recovery failed: reset to standing"
                        elif fall == STOOD_UP:
                            message = "fell: reset to standing"
                        if fall:
                            print(message)
                    camera_guard.update(viewer.cam)
                viewer.set_texts(overlay(
                    "autopilot" if navigator is not None and navigator.active
                    else "fixed command" if fixed_command is not None
                    else operator.source,
                    command,
                    paused,
                    cameras[camera],
                    controller.falling,
                    assist_on,
                    rays_on,
                    ahead,
                    navigator.status if navigator is not None else None,
                    message,
                    None if navigator is None else (
                        voice_state(recorder, interpreter), heard, tasks.describe(), via
                    ),
                    controller.mode.name,
                    controller.recovery_phase,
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
        print(f"loop rate: {1.0 / dts.mean():.1f} Hz (target {1.0 / ctrl_dt:.0f} Hz), "
              f"late ticks {(dts > ctrl_dt * 1.05).mean() * 100:.1f}%, "
              f"slowest {dts.max() * 1000:.0f} ms")
    if policy is not None:
        print(policy.latency_report())
    if handstand_policy is not None and handstand_policy.latencies:
        print("handstand " + handstand_policy.latency_report())
    if getup_policy is not None and getup_policy.latencies:
        print("get-up " + getup_policy.latency_report())
    # mujoco.viewer runs glfw.init on its own thread but registers glfw.terminate
    # with atexit, so interpreter shutdown terminates GLFW from the wrong thread
    # and crashes (TLS assertion / heap corruption). All work is done; skip it.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
