"""Phase 3: ray sensing and obstacle assist (PHASES.md 3.5)."""

import mujoco
import numpy as np
import pytest

from robotic_dog_assets import config, model, scene
from robotic_dog_assets.assist import STOP_CLEARANCE, Assist, body_extent
from robotic_dog_assets.controller import Controller
from robotic_dog_assets.observation import OBS_SIZE, build_observation
from robotic_dog_assets.policy import Policy
from robotic_dog_assets.sensors import RangeSensor

LIMITS = np.array([1.5, 0.8, 1.2])


@pytest.fixture(scope="module")
def apt_model():
    return scene.build_apartment()


def _place(m, d, xy, yaw=0.0, pitch=0.0):
    model.reset_to_home(m, d)
    d.qpos[:2] = xy
    # yaw about z, then pitch about the body y-axis.
    qyaw = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    qpitch = np.array([np.cos(pitch / 2), 0, np.sin(pitch / 2), 0])
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, qyaw, qpitch)
    d.qpos[3:7] = quat
    mujoco.mj_forward(m, d)


def _ray_towards(sensor, degrees):
    return int(np.argmin(np.abs(sensor.angles - np.radians(degrees))))


# --- Sensing ---------------------------------------------------------------------


def test_fan_shape():
    m = scene.build_apartment()
    sensor = RangeSensor(m, mujoco.MjData(m))
    assert len(sensor.angles) == config.RAY_COUNT
    np.testing.assert_allclose(np.degrees(sensor.angles[[0, -1]]), [-120, 120])


def test_ranges_at_start(apt_model):
    d = mujoco.MjData(apt_model)
    _place(apt_model, d, [-1.0, 0.0])
    sensor = RangeSensor(apt_model, d)
    dist = sensor.read()
    assert np.all(dist > 0) and np.all(dist <= config.RAY_RANGE)
    assert dist.min() > 0.5, "a ray hit the robot itself"
    # Ahead: through the doorway; the island is 4.45 m away, beyond range.
    assert dist[_ray_towards(sensor, 0)] == config.RAY_RANGE
    # Left: sofa front face at y = 1.2 (ray ~88.7 deg, so 1.2 / cos(1.3 deg)).
    assert dist[_ray_towards(sensor, 90)] == pytest.approx(1.2, abs=0.02)
    # Right: south wall inner face at y = -1.95.
    assert dist[_ray_towards(sensor, -90)] == pytest.approx(1.95, abs=0.02)


def test_rays_turn_with_yaw(apt_model):
    d = mujoco.MjData(apt_model)
    _place(apt_model, d, [-1.0, 0.0], yaw=np.pi / 2)  # Facing +y: the sofa.
    sensor = RangeSensor(apt_model, d)
    ahead = sensor.read()[_ray_towards(sensor, 0)]
    assert ahead == pytest.approx(1.2, abs=0.05)


def test_rays_stay_level_when_pitched(apt_model):
    d = mujoco.MjData(apt_model)
    sensor = RangeSensor(apt_model, d)
    _place(apt_model, d, [-1.0, 0.0], yaw=np.pi / 2)
    level = sensor.read().copy()
    _place(apt_model, d, [-1.0, 0.0], yaw=np.pi / 2, pitch=np.radians(20))
    np.testing.assert_allclose(sensor.read(), level, atol=0.02)


def test_runtime_box_is_seen(apt_model):
    m = scene.build_apartment()  # Own copy: the box moves the model.
    d = mujoco.MjData(m)
    _place(m, d, [-1.0, 0.0])
    sensor = RangeSensor(m, d)
    assert sensor.read()[_ray_towards(sensor, 0)] == config.RAY_RANGE
    assert scene.toggle_obstacle(m, d, distance=1.3)
    mujoco.mj_kinematics(m, d)
    near_face = 1.3 - scene.OBSTACLE_SIZE[0] / 2
    assert sensor.read()[_ray_towards(sensor, 0)] == pytest.approx(near_face, abs=0.03)
    assert not scene.toggle_obstacle(m, d)
    mujoco.mj_kinematics(m, d)
    assert sensor.read()[_ray_towards(sensor, 0)] == config.RAY_RANGE


def test_state_layout_unchanged_by_scenery_group(apt_model):
    train = model.load_model()
    assert (apt_model.nq, apt_model.nv, apt_model.nu) == (train.nq, train.nv, train.nu)
    d = mujoco.MjData(apt_model)
    model.reset_to_home(apt_model, d)
    obs = build_observation(apt_model, d, np.zeros(12, np.float32), np.zeros(3, np.float32))
    assert obs.shape == (OBS_SIZE,)  # Rays never enter the observation.


def test_ray_drawing(apt_model):
    d = mujoco.MjData(apt_model)
    _place(apt_model, d, [-1.0, 0.0])
    sensor = RangeSensor(apt_model, d)
    sensor.read()
    scn = mujoco.MjvScene(apt_model, 100)
    scn.ngeom = 0
    sensor.draw(scn)
    assert scn.ngeom == config.RAY_COUNT
    clear = scn.geoms[_ray_towards(sensor, 0)].rgba
    near = scn.geoms[_ray_towards(sensor, 90)].rgba
    assert not np.allclose(clear, near)


# --- Assist, open loop ------------------------------------------------------------


def _assist():
    m = scene.build_apartment()
    return Assist(RangeSensor(m, mujoco.MjData(m)).angles, LIMITS)


def test_open_space_leaves_command_alone():
    assist = _assist()
    far = np.full(len(assist.angles), config.RAY_RANGE)
    for command in ([1.0, 0, 0], [0.5, -0.4, 0.8], [-1.0, 0.2, 0]):
        np.testing.assert_allclose(assist.target(command, far), command, atol=1e-9)


def test_wall_ahead_stops_forward():
    assist = _assist()
    dist = np.full(len(assist.angles), config.RAY_RANGE)
    front = np.abs(assist.angles) < np.radians(50)
    dist[front] = body_extent(assist.angles[front]) + STOP_CLEARANCE * 0.5
    out = assist.target([1.5, 0, 0], dist)
    assert out[0] <= 1e-6


def test_parallel_walls_do_not_slow_forward():
    """Doorway / corridor: walls 0.45 m clear on both flanks, open ahead."""
    assist = _assist()
    lateral = 0.6  # Wall distance from the centreline.
    with np.errstate(divide="ignore"):
        dist = np.where(
            np.abs(np.sin(assist.angles)) > 1e-6,
            lateral / np.abs(np.sin(assist.angles)),
            config.RAY_RANGE,
        )
    dist = np.minimum(dist, config.RAY_RANGE)
    out = assist.target([1.0, 0, 0], dist)
    assert out[0] == pytest.approx(1.0, abs=0.05)
    assert abs(out[1]) < 0.05


def test_never_adds_backward_motion():
    assist = _assist()
    dist = np.full(len(assist.angles), 0.3)  # Hemmed in on every sensed side.
    assert assist.target([0.0, 0.8, 0], dist)[0] >= 0.0
    assert assist.target([0.6, 0.0, 0], dist)[0] >= 0.0


def test_output_clamped():
    assist = _assist()
    dist = np.full(len(assist.angles), 0.2)
    for _ in range(50):
        out = assist.adjust(np.array([1.5, 0.8, 1.2]), dist)
        assert np.all(np.abs(out) <= LIMITS + 1e-6)


# --- Closed loop -----------------------------------------------------------------


@pytest.fixture(scope="module")
def rig(apt_model):
    d = mujoco.MjData(apt_model)
    controller = Controller(apt_model, d, Policy())
    sensor = RangeSensor(apt_model, d)
    return controller, sensor, Assist(sensor.angles, model.command_limits())


def _drive(rig, command, seconds, start=None, yaw=0.0, assist_on=True):
    controller, sensor, assist = rig
    m, d = controller.mj_model, controller.mj_data
    controller.reset()
    assist.reset()
    if start is not None:
        _place(m, d, start, yaw)
    bumpers = set(np.flatnonzero(m.geom_contype == scene.ROBOT_CONTYPE))
    scenery = set(np.flatnonzero(m.geom_group == scene.SCENERY_GROUP))
    contacts, sent = 0, []
    for _ in range(int(seconds / model.ctrl_dt())):
        distances = sensor.read()
        out = np.asarray(command, np.float32)
        if assist_on:
            out = assist.adjust(out, distances)
        sent.append(out)
        controller.apply(controller.compute_ctrl(out))
        assert not controller.is_down(), f"fell at t={d.time:.2f}s"
        pairs = {(c.geom1, c.geom2) for c in d.contact[: d.ncon]}
        if any((a in bumpers and b in scenery) or (b in bumpers and a in scenery)
               for a, b in pairs):
            contacts += 1
    return contacts, np.asarray(sent)


def test_assist_off_collides_like_phase_2(rig):
    contacts, _ = _drive(rig, [1.0, 0, 0], 8.0, assist_on=False)
    assert contacts > 0


@pytest.mark.parametrize(
    "command, start, yaw",
    [([1.0, 0, 0], None, 0.0), ([1.5, 0, 0], None, 0.0),
     ([1.0, 0, 0], [0.9, 0.0], np.pi / 2), ([1.0, 0, 0], [-1.0, -0.5], -np.pi / 4),
     ([0, 0.8, 0], None, 0.0)],
    ids=["island", "island_fast", "wall_head_on", "wall_45deg", "strafe_sofa"],
)
def test_assist_on_avoids_contact(rig, command, start, yaw):
    contacts, sent = _drive(rig, command, 8.0, start, yaw)
    assert contacts == 0
    # No chatter once settled: per-tick command changes stay small.
    assert np.abs(np.diff(sent[-100:], axis=0)).max() < 0.15


@pytest.mark.parametrize(
    "start, yaw", [([-1.0, 0.3], 0.0), ([-1.0, -0.3], 0.0), ([-0.5, -0.5], np.radians(15))],
    ids=["offset_left", "offset_right", "angled"],
)
def test_assist_on_drives_through_doorway(rig, start, yaw):
    controller = rig[0]
    contacts, _ = _drive(rig, [1.0, 0, 0], 6.0, start, yaw)
    assert controller.mj_data.qpos[0] > 2.5, "did not get into Room B"
    assert contacts == 0


def test_assist_stops_for_runtime_box():
    m = scene.build_apartment()  # Own copy: the box moves the model.
    d = mujoco.MjData(m)
    controller = Controller(m, d, Policy())
    sensor = RangeSensor(m, d)
    rig = (controller, sensor, Assist(sensor.angles, model.command_limits()))
    controller.reset()
    scene.toggle_obstacle(m, d, distance=1.5)  # In the open, before the doorway.
    contacts, sent = _drive(rig, [1.0, 0, 0], 5.0)
    # It brakes in front of the box, then sidesteps and walks round it.
    assert contacts == 0
    assert sent[:, 0].min() < 0.2, "never braked for the box"
    assert np.abs(sent[:, 1]).max() > 0.2, "never stepped aside"
