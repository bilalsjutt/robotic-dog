"""The apartment must look exactly like the training model to the policy.

Static walls add no degrees of freedom; these tests prove nothing shifted, then
drive the robot headless through the doorway and into furniture and a wall.
"""

import mujoco
import numpy as np
import pytest

from robotic_dog_assets import model, scene
from robotic_dog_assets.controller import Controller
from robotic_dog_assets.observation import build_observation
from robotic_dog_assets.policy import Policy


@pytest.fixture(scope="module")
def train_model():
    return model.load_model()


@pytest.fixture(scope="module")
def apt_model():
    return scene.build_apartment()


@pytest.fixture(scope="module")
def layout():
    return scene.load_layout()


def _names(m, obj, count):
    return [mujoco.mj_id2name(m, obj, i) for i in range(count)]


def test_same_state_layout(train_model, apt_model):
    for attr in ["nq", "nv", "nu", "na", "nsensordata", "njnt", "nbody"]:
        assert getattr(apt_model, attr) == getattr(train_model, attr), attr
    obj = mujoco.mjtObj
    assert _names(apt_model, obj.mjOBJ_JOINT, apt_model.njnt) == _names(
        train_model, obj.mjOBJ_JOINT, train_model.njnt
    )
    assert _names(apt_model, obj.mjOBJ_ACTUATOR, apt_model.nu) == _names(
        train_model, obj.mjOBJ_ACTUATOR, train_model.nu
    )
    assert _names(apt_model, obj.mjOBJ_SENSOR, apt_model.nsensor) == _names(
        train_model, obj.mjOBJ_SENSOR, train_model.nsensor
    )
    for attr in ["jnt_qposadr", "jnt_dofadr", "actuator_trnid", "sensor_adr", "sensor_dim"]:
        np.testing.assert_array_equal(
            getattr(apt_model, attr), getattr(train_model, attr), err_msg=attr
        )
    np.testing.assert_array_equal(
        model.default_pose(apt_model), model.default_pose(train_model)
    )


def test_same_training_edits(train_model, apt_model):
    assert apt_model.opt.timestep == train_model.opt.timestep
    assert apt_model.opt.ccd_iterations == train_model.opt.ccd_iterations
    for attr in ["dof_damping", "actuator_gainprm", "actuator_biasprm", "body_mass"]:
        np.testing.assert_array_equal(
            getattr(apt_model, attr), getattr(train_model, attr), err_msg=attr
        )


def test_flat_spec_reproduces_env_model(train_model):
    """apply_training_edits + the training XML == env.mj_model (no drift)."""
    flat = scene._training_spec().compile()
    model.apply_training_edits(flat)
    for attr in ["dof_damping", "actuator_gainprm", "actuator_biasprm", "geom_size"]:
        np.testing.assert_array_equal(
            getattr(flat, attr), getattr(train_model, attr), err_msg=attr
        )
    assert flat.opt.timestep == train_model.opt.timestep


def _body_geoms(m, body_id):
    return np.flatnonzero(m.geom_bodyid == body_id)


def test_collision_bits(train_model, apt_model):
    # Geom ids shift (world geoms come first), so compare body by body.
    for body_id in range(1, train_model.nbody):
        body = train_model.body(body_id).name
        train_geoms = _body_geoms(train_model, body_id)
        apt_geoms = _body_geoms(apt_model, body_id)
        assert len(train_geoms) == len(apt_geoms), body
        for tg, ag in zip(train_geoms, apt_geoms):
            bumper = train_model.geom_group[tg] == 3 and (
                body == "trunk" or body.endswith("_thigh")
            )
            if bumper:
                assert (apt_model.geom_contype[ag], apt_model.geom_conaffinity[ag]) == (2, 1)
            else:
                assert apt_model.geom_contype[ag] == train_model.geom_contype[tg]
                assert apt_model.geom_conaffinity[ag] == train_model.geom_conaffinity[tg]
    floor = apt_model.geom("floor").id
    assert (apt_model.geom_contype[floor], apt_model.geom_conaffinity[floor]) == (1, 0)
    for g in _body_geoms(apt_model, 0):  # Walls and furniture.
        if g != floor:
            assert (apt_model.geom_contype[g], apt_model.geom_conaffinity[g]) == (1, 2)


def test_observation_identical_on_both_models(train_model, apt_model):
    rng = np.random.default_rng(0)
    lagged = rng.uniform(-1, 1, train_model.nu).astype(np.float32)
    command = np.array([0.5, -0.2, 0.3], dtype=np.float32)
    datas = [mujoco.MjData(m) for m in (train_model, apt_model)]
    qpos = train_model.keyframe("home").qpos.copy()
    qpos[7:] += rng.normal(0, 0.1, train_model.nu)
    qvel = rng.normal(0, 0.5, train_model.nv)
    for m, d in zip((train_model, apt_model), datas):
        d.qpos[:], d.qvel[:] = qpos, qvel
        mujoco.mj_forward(m, d)
    np.testing.assert_array_equal(
        build_observation(train_model, datas[0], lagged, command),
        build_observation(apt_model, datas[1], lagged, command),
    )


@pytest.fixture(scope="module")
def controller(apt_model):
    return Controller(apt_model, mujoco.MjData(apt_model), Policy())


def _drive(controller, command, seconds):
    controller.reset()
    command = np.asarray(command, dtype=np.float32)
    trace = []
    for _ in range(int(seconds / model.ctrl_dt())):
        controller.apply(controller.compute_ctrl(command))
        assert np.all(np.isfinite(controller.mj_data.qpos))
        assert not controller.has_fallen(), f"fell at t={controller.mj_data.time:.2f}s"
        trace.append(controller.mj_data.qpos[:3].copy())
    return np.asarray(trace)


def _furniture_face(apt_model, name, axis, side):
    g = apt_model.geom(name)
    return g.pos[axis] + side * g.size[axis]


def test_starts_in_room_a(controller, layout):
    controller.reset()
    np.testing.assert_allclose(controller.mj_data.qpos[:2], layout["robot_start"])


def test_drives_through_doorway_and_stops_at_island(controller, apt_model):
    trace = _drive(controller, [1.0, 0.0, 0.0], seconds=10.0)
    island_front = _furniture_face(apt_model, "kitchen_island", 0, -1)
    assert trace[:, 0].max() > 2.5, "never got through the doorway"
    assert trace[:, 0].max() < island_front, "trunk passed into the island"
    assert trace[-1, 0] > 2.5, "bounced back out of Room B"


def test_backing_into_wall_is_stable(controller, apt_model):
    _drive(controller, [-0.5, 0.0, 0.0], seconds=6.0)
    wall_face = _furniture_face(apt_model, "wall_a_west", 0, +1)
    d = controller.mj_data
    bumpers = [
        g for g in range(apt_model.ngeom) if apt_model.geom_contype[g] == scene.ROBOT_CONTYPE
    ]
    assert np.all(d.geom_xpos[bumpers, 0] > wall_face), "body passed into the wall"
    assert d.qpos[2] > 0.2, "trunk dropped"


def test_camera_cycle(train_model, apt_model):
    from robotic_dog_assets.camera import camera_names

    assert camera_names(train_model) == ["tracking", "free"]
    assert camera_names(apt_model) == ["tracking", "overhead", "corner", "free"]


def _tracking_cam(apt_model, azimuth, distance=2.5, elevation=-15.0):
    from robotic_dog_assets.camera import set_camera

    cam = mujoco.MjvCamera()
    set_camera(cam, apt_model, "tracking")
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    return cam


def _camera_pos(data, cam):
    from robotic_dog_assets.camera import camera_offset

    return data.subtree_com[cam.trackbodyid] + cam.distance * camera_offset(cam)


def test_tracking_camera_stays_out_of_wall(apt_model):
    from robotic_dog_assets.camera import CameraGuard

    wall_face = _furniture_face(apt_model, "wall_a_west", 0, +1)
    data = mujoco.MjData(apt_model)
    # 0.35 m from the wall is backed right up against it (the trunk is ~0.4 m long).
    for trunk_x in [-1.0, -1.4, -1.6]:
        model.reset_to_home(apt_model, data)
        data.qpos[0] = trunk_x
        mujoco.mj_forward(apt_model, data)
        # Azimuth 0 looks along +x, so the camera sits behind the robot, at -x:
        # 2.5 m back would put it outside the apartment.
        cam = _tracking_cam(apt_model, azimuth=0.0)
        CameraGuard(apt_model, data).update(cam)
        assert cam.distance < 2.5
        assert _camera_pos(data, cam)[0] > wall_face + 0.1, trunk_x


def test_tracking_camera_eases_back_and_keeps_zoom(apt_model):
    from robotic_dog_assets.camera import CameraGuard

    data = mujoco.MjData(apt_model)
    model.reset_to_home(apt_model, data)
    data.qpos[0] = -1.6
    mujoco.mj_forward(apt_model, data)
    cam = _tracking_cam(apt_model, azimuth=0.0)
    guard = CameraGuard(apt_model, data)
    guard.update(cam)
    pulled_in = cam.distance

    cam.azimuth = 180.0  # Turn the camera to the open side of the room.
    for _ in range(200):
        guard.update(cam)
    assert cam.distance == pytest.approx(2.5, abs=0.01)
    assert guard.preferred == 2.5
    assert pulled_in < 2.5

    cam.distance = 1.2  # Operator zooms in with the mouse.
    guard.update(cam)
    assert guard.preferred == 1.2


def _bumper_floor_contacts(m, d):
    floor = m.geom("floor").id
    return [
        c for c in d.contact[: d.ncon]
        if floor in (c.geom1, c.geom2)
        and scene.ROBOT_CONTYPE in (m.geom_contype[c.geom1], m.geom_contype[c.geom2])
    ]


@pytest.mark.parametrize(
    "command, seconds",
    [([1.5, 0, 0], 1.5), ([-1.0, 0, 0], 0.8), ([0, 0.8, 0], 1.2), ([0, 0, 1.2], 3.0),
     ([1.0, 0, 1.0], 2.0)],
    ids=["fast", "backward", "strafe", "spin", "arc"],
)
def test_walking_never_touches_floor_with_body(controller, command, seconds):
    """Trunk/thigh-floor contact is only for after a fall: walking stays feet-only."""
    controller.reset()
    m, d = controller.mj_model, controller.mj_data
    for _ in range(int(seconds / model.ctrl_dt())):
        controller.apply(controller.compute_ctrl(np.asarray(command, np.float32)))
        assert not _bumper_floor_contacts(m, d)
        assert not controller.is_down()


def _knock_over(controller, x, y):
    """Robot lying on its side at (x, y), settled under gravity."""
    d = controller.mj_data
    controller.reset()
    d.qpos[:3] = [x, y, 0.3]
    d.qpos[3:7] = [np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]  # Rolled 90 degrees.
    for _ in range(100):
        controller.apply(controller.default_pose)


def test_fallen_robot_lies_on_floor(controller):
    _knock_over(controller, -1.0, 0.0)
    assert controller.is_down()
    assert controller.mj_data.qpos[2] > 0.05, "sank through the floor"


@pytest.mark.parametrize(
    "where", [(-1.0, 0.0), (3.35, 0.0), (-1.85, 0.0)], ids=["open", "by_island", "by_wall"]
)
def test_stand_up_where_it_fell(controller, where):
    _knock_over(controller, *where)
    fell_at = controller.mj_data.qpos[:2].copy()
    controller.stand_up()
    d = controller.mj_data
    assert not controller.is_down()
    assert not controller.overlaps_scenery()
    assert np.linalg.norm(d.qpos[:2] - fell_at) <= 1.0
    for _ in range(int(3.0 / model.ctrl_dt())):  # And it can walk on from there.
        controller.apply(controller.compute_ctrl(np.zeros(3, np.float32)))
        assert not controller.is_down()
