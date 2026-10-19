"""The realistic house (HOUSE_PLAN.md, Stage 1): same physics for the policy, and
the Phase 2-3 behaviour (collisions, rays, assist, camera guard, fall recovery)
works with the house's own geometry."""

import mujoco
import numpy as np
import pytest

from robotic_dog_assets import config, model, scene
from robotic_dog_assets.assist import Assist
from robotic_dog_assets.camera import CameraGuard, camera_names
from robotic_dog_assets.controller import Controller
from robotic_dog_assets.observation import build_observation
from robotic_dog_assets.policy import Policy
from robotic_dog_assets.sensors import RangeSensor


@pytest.fixture(scope="module")
def house():
    return scene.build_house()


@pytest.fixture(scope="module")
def train_model():
    return model.load_model()


@pytest.fixture(scope="module")
def rig(house):
    d = mujoco.MjData(house)
    controller = Controller(house, d, Policy())
    sensor = RangeSensor(house, d)
    return controller, sensor, Assist(sensor.angles, model.command_limits())


def _scenery(m):
    return set(np.flatnonzero(np.isin(m.geom_group, np.flatnonzero(scene.SCENERY_MASK))))


def _body_contacts(m, d):
    bumpers = set(np.flatnonzero(m.geom_contype == scene.ROBOT_CONTYPE))
    scenery = _scenery(m)
    return sum((c.geom1 in bumpers and c.geom2 in scenery)
               or (c.geom2 in bumpers and c.geom1 in scenery) for c in d.contact[: d.ncon])


# --- The policy sees exactly what it was trained on ----------------------------------


def test_only_the_robot_moves(house, train_model):
    assert (house.nq, house.nv, house.nu) == (train_model.nq, train_model.nv, train_model.nu)
    assert house.njnt == train_model.njnt


def test_same_physics_as_training(house):
    apartment = scene.build_apartment()  # Same training edits as the policy's model.
    for field in ("timestep", "impratio", "cone", "integrator", "noslip_iterations",
                  "gravity", "ccd_iterations"):
        np.testing.assert_array_equal(getattr(house.opt, field), getattr(apartment.opt, field))
    np.testing.assert_array_equal(house.actuator_gainprm, apartment.actuator_gainprm)
    np.testing.assert_array_equal(house.dof_damping, apartment.dof_damping)
    np.testing.assert_array_equal(house.geom("floor").friction, apartment.geom("floor").friction)


def test_observation_identical_to_training_model(house, train_model):
    rng = np.random.default_rng(0)
    lagged = rng.uniform(-1, 1, train_model.nu).astype(np.float32)
    command = np.array([0.5, -0.2, 0.3], dtype=np.float32)
    qpos = train_model.keyframe("home").qpos.copy()
    qpos[7:] += rng.normal(0, 0.1, train_model.nu)
    qvel = rng.normal(0, 0.5, train_model.nv)
    observations = []
    for m in (train_model, house):
        d = mujoco.MjData(m)
        d.qpos[:], d.qvel[:] = qpos, qvel
        mujoco.mj_forward(m, d)
        observations.append(build_observation(m, d, lagged, command))
    np.testing.assert_array_equal(*observations)


def test_house_geometry_collides_like_the_apartment_walls(house):
    hulls = np.flatnonzero(house.geom_group == scene.HOUSE_COLLISION_GROUP)
    assert len(hulls) > 500
    assert np.all(house.geom_contype[hulls] == scene.WALL_CONTYPE)
    assert np.all(house.geom_conaffinity[hulls] == scene.WALL_CONAFFINITY)
    # Visual meshes collide with nothing; the training floor is the only floor.
    visual = [g for g in range(house.ngeom)
              if house.geom_bodyid[g] != 0 or house.geom(g).name.startswith("house/")]
    visual = [g for g in visual if house.geom_group[g] == 0]
    assert visual and not np.any(house.geom_contype[visual] | house.geom_conaffinity[visual])
    assert house.geom("floor").rgba[3] == 0  # Invisible: the house floors show.


def test_assets_are_vendored_with_attribution():
    house_dir = config.PROJECT_ROOT / "assets" / "house"
    assert (house_dir / "ATTRIBUTION.md").read_text().count("CC BY 4.0") >= 1
    layout = scene.load_house_layout()
    assert (config.PROJECT_ROOT / "assets" / layout["scene"]).exists()


def test_one_shadow_and_an_overhead_camera(house):
    assert house.light_castshadow.sum() == 1
    assert camera_names(house) == ["tracking", "overhead", "free"]


# --- Phase 2-3 behaviour with the house's geometry -------------------------------------


def test_starts_clear_in_the_living_room(rig):
    controller = rig[0]
    controller.reset()
    np.testing.assert_allclose(controller.mj_data.qpos[:2], scene.load_house_layout()["robot_start"])
    assert not controller.overlaps_scenery()


def test_rays_see_the_house(rig):
    controller, sensor, _ = rig
    controller.reset()
    distances = sensor.read()
    assert (distances < sensor.max_range).sum() >= 5


def _nearest_wall_heading(rig):
    controller, sensor, _ = rig
    controller.reset()
    distances = sensor.read()
    return sensor.angles[np.argmin(distances)], distances.min()


def test_assist_stops_short_of_the_house(rig):
    controller, sensor, assist = rig
    angle, _ = _nearest_wall_heading(rig)
    m, d = controller.mj_model, controller.mj_data
    controller.reset()
    assist.reset()
    d.qpos[3:7] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]  # Face the nearest thing.
    mujoco.mj_forward(m, d)
    contacts = 0
    for _ in range(int(6.0 / model.ctrl_dt())):
        command = assist.adjust(np.array([1.0, 0, 0], np.float32), sensor.read())
        controller.apply(controller.compute_ctrl(command))
        assert not controller.is_down()
        contacts += _body_contacts(m, d) > 0
    assert contacts == 0
    assert sensor.distances.min() < 1.0  # It did walk up to it.


def test_walks_around_without_falling(rig):
    controller = rig[0]
    controller.reset()
    for command, seconds in [([0, 0, 1.0], 3.0), ([0.5, 0, 0], 2.0), ([0, 0.5, -0.5], 2.0)]:
        for _ in range(int(seconds / model.ctrl_dt())):
            controller.apply(controller.compute_ctrl(np.asarray(command, np.float32)))
            assert not controller.is_down()


def test_fall_and_stand_up_in_the_house(rig):
    controller = rig[0]
    d = controller.mj_data
    controller.reset()
    d.qpos[2] = 0.3
    d.qpos[3:7] = [np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]  # On its side.
    for _ in range(100):
        controller.apply(controller.default_pose)
    assert controller.is_down() and d.qpos[2] > 0.05
    controller.stand_up()
    assert not controller.is_down() and not controller.overlaps_scenery()


def test_camera_guard_pulls_in_front_of_house_walls(rig):
    controller, sensor, _ = rig
    angle, clear = _nearest_wall_heading(rig)
    m, d = controller.mj_model, controller.mj_data
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = m.body("trunk").id
    # Put the camera on the far side of the nearest wall, looking back at the robot.
    cam.azimuth = np.degrees(angle) + 180  # Azimuth looks from the camera to the robot.
    cam.elevation, cam.distance = -10.0, 2.5
    guard = CameraGuard(m, d)
    guard.update(cam)
    assert cam.distance < min(2.5, clear + 0.3)


# --- Map (Stage 2) -------------------------------------------------------------------

from robotic_dog_assets import navigation  # noqa: E402


@pytest.fixture(scope="module")
def grid(house):
    return navigation.OccupancyGrid(house)


def _room_points(grid):
    import json

    layout = json.loads((config.PROJECT_ROOT / "assets" / scene.load_house_layout()["scene"])
                        .with_suffix(".json").read_text())
    points = {}
    for room in layout["rooms"]:
        polygon = np.array([[p["x"], p["z"]] for p in room["floorPolygon"]])
        points[room["roomType"]] = grid.centre(grid.nearest_free(polygon.mean(axis=0)))
    return points


def test_map_has_walls_and_furniture_but_not_rugs(house, grid):
    d = mujoco.MjData(house)
    mujoco.mj_kinematics(house, d)
    for name in ("bed", "toilet", "counter", "table"):
        geoms = [g for g in range(house.ngeom) if name in house.geom(g).name.lower()
                 and house.geom_group[g] == scene.HOUSE_COLLISION_GROUP]
        assert geoms, name  # Each piece of that furniture is on the map:
        assert all(grid.static[grid.cell(d.geom_xpos[g][:2])] for g in geoms[:3]), name
    assert grid.static.mean() < 0.3  # Mostly floor: rugs and floors are not obstacles.


def test_every_room_reachable_from_every_other(grid):
    planner = navigation.Planner(grid)
    rooms = _room_points(grid)
    assert set(rooms) == {"Bedroom", "Bathroom", "Kitchen", "LivingRoom"}
    for goal in rooms.values():
        assert planner.set_goal(goal)
        for start in rooms.values():
            assert planner.path_from(start) is not None


def test_drives_itself_between_rooms_without_contact(rig, grid):
    controller, sensor, assist = rig
    m, d = controller.mj_model, controller.mj_data
    rooms = {k.lower(): v for k, v in _room_points(grid).items()}
    nav = navigation.Navigator(m, rooms)
    controller.reset()
    assist.reset()
    for goal in ("bathroom", "kitchen", "livingroom"):  # The longest legs.
        nav.go_to(goal, d)
        contacts = 0
        while nav.active:
            distances = sensor.read()
            auto = nav.update(d, sensor.hit_points(navigation.SENSED_RANGE))
            command = assist.adjust(auto if auto is not None else np.zeros(3), distances)
            controller.apply(controller.compute_ctrl(command))
            assert not controller.is_down()
            contacts += _body_contacts(m, d) > 0
        assert nav.status.state == "arrived", nav.status.message
        assert contacts == 0, goal


# --- Named places (Stage 3) -----------------------------------------------------------

HOUSE_LAYOUT = scene.load_house_layout()
HOUSE_PLACES = navigation.load_places(HOUSE_LAYOUT)
HOUSE_ROOMS = navigation.load_rooms(HOUSE_LAYOUT)
EXPECTED_ROOM = {
    "home": "living_room", "living_room": "living_room", "tv": "living_room",
    "dining_table": "living_room", "kitchen": "kitchen", "counter": "kitchen",
    "fridge": "kitchen", "bedroom": "bedroom", "bed": "bedroom", "desk": "bedroom",
    "dresser": "bedroom", "bathroom": "bathroom", "toilet": "bathroom", "sink": "bathroom",
}


def test_places_are_in_their_rooms():
    assert set(HOUSE_PLACES) == set(EXPECTED_ROOM)
    for name, xy in HOUSE_PLACES.items():
        assert navigation.room_at(HOUSE_ROOMS, xy) == EXPECTED_ROOM[name], name


@pytest.mark.parametrize("name", sorted(HOUSE_PLACES))
def test_places_fit_the_robot_at_any_heading(rig, name):
    controller = rig[0]
    m, d = controller.mj_model, controller.mj_data
    for yaw in np.radians(np.arange(0, 360, 30)):
        controller.reset()
        d.qpos[:2] = HOUSE_PLACES[name]
        d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(m, d)
        assert not controller.overlaps_scenery(), np.degrees(yaw)


def test_every_place_reaches_every_other(grid):
    planner = navigation.Planner(grid)
    for goal in HOUSE_PLACES.values():
        assert planner.set_goal(goal)
        for start in HOUSE_PLACES.values():
            assert planner.path_from(start) is not None


def test_where_am_i_names_the_room(house):
    nav = navigation.Navigator(house, HOUSE_PLACES, rooms=HOUSE_ROOMS)
    d = mujoco.MjData(house)
    model.reset_to_home(house, d)
    assert "in the living room" in nav.where(d)
    d.qpos[:2] = HOUSE_PLACES["toilet"]
    assert "in the bathroom" in nav.where(d) and "from toilet" in nav.where(d)


def test_go_to_the_bedroom_and_come_back_plans():
    from robotic_dog_assets.language import Action, keyword_plan

    assert keyword_plan("go to the bedroom, then come back", list(HOUSE_PLACES), "home") == [
        Action("goto", place="bedroom"), Action("goto", place="home")]


def test_drives_to_furniture_without_contact(rig):
    controller, sensor, assist = rig
    m, d = controller.mj_model, controller.mj_data
    nav = navigation.Navigator(m, HOUSE_PLACES, rooms=HOUSE_ROOMS)
    controller.reset()
    assist.reset()
    for goal in ("fridge", "bed", "toilet", "tv"):
        nav.go_to(goal, d)
        contacts = 0
        while nav.active:
            distances = sensor.read()
            auto = nav.update(d, sensor.hit_points(navigation.SENSED_RANGE))
            command = assist.adjust(auto if auto is not None else np.zeros(3), distances)
            controller.apply(controller.compute_ctrl(command))
            assert not controller.is_down()
            contacts += _body_contacts(m, d) > 0
        assert nav.status.state == "arrived", (goal, nav.status.message)
        assert contacts == 0, goal


# --- Cameras (Stage 4) -----------------------------------------------------------------


def test_room_views_are_free_camera_presets(house):
    from robotic_dog_assets.camera import apply_view, camera_offset, set_camera

    views = HOUSE_LAYOUT["cameras"]["rooms"]
    assert set(views) == {"living_room", "kitchen", "bedroom", "bathroom"}
    assert camera_names(house, views) == ["tracking", "overhead", *views, "free"]
    assert house.ncam == model.load_model().ncam + 1  # Only the overhead was added.
    for name, view in views.items():
        assert navigation.room_at(HOUSE_ROOMS, view["pos"]) == name
        cam = mujoco.MjvCamera()
        set_camera(cam, house, name, views)
        assert cam.type == mujoco.mjtCamera.mjCAMERA_FREE
        np.testing.assert_allclose(cam.lookat + cam.distance * camera_offset(cam), view["pos"],
                                   atol=1e-9)


# --- Runtime box and unknown places (Stage 5) ------------------------------------------


@pytest.mark.parametrize("goal, along", [("kitchen", 1.8), ("bedroom", 2.0)])
def test_avoids_runtime_box_on_route(rig, goal, along):
    """The box no map knows about, dropped on the planned route `along` m in."""
    controller, sensor, assist = rig
    m, d = controller.mj_model, controller.mj_data
    nav = navigation.Navigator(m, HOUSE_PLACES, rooms=HOUSE_ROOMS)
    controller.reset()
    assist.reset()
    nav.go_to(goal, d)
    path = np.asarray(nav.path)
    travelled = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    box = [np.interp(along, travelled, path[:, i]) for i in (0, 1)]
    hidden = m.geom(scene.OBSTACLE).pos.copy()
    m.geom(scene.OBSTACLE).pos[:] = [*box, scene.OBSTACLE_SIZE[2] / 2]
    mujoco.mj_kinematics(m, d)
    try:
        contacts = 0
        for _ in range(int(40 / model.ctrl_dt())):
            distances = sensor.read()
            auto = nav.update(d, sensor.hit_points(navigation.SENSED_RANGE))
            command = assist.adjust(auto if auto is not None else np.zeros(3), distances)
            controller.apply(controller.compute_ctrl(command))
            assert not controller.is_down()
            contacts += _body_contacts(m, d) > 0
            if not nav.active:
                break
        assert nav.status.state == "arrived", nav.status.message
        assert contacts == 0
    finally:
        m.geom(scene.OBSTACLE).pos[:] = hidden


def test_unknown_place_is_rejected(house):
    nav = navigation.Navigator(house, HOUSE_PLACES, rooms=HOUSE_ROOMS)
    d = mujoco.MjData(house)
    model.reset_to_home(house, d)
    for name in ("garage", "sofa"):  # sofa is an apartment place, not a house one.
        reply = nav.go_to(name, d)
        assert reply.startswith("unknown place") and "bedroom" in reply, name
        assert not nav.active


def test_go_to_the_bedroom_and_come_back_drives_both_legs(rig):
    """The Stage 5 instruction end to end (minus speech): plan, both legs, no contact."""
    from robotic_dog_assets.language import keyword_plan
    from robotic_dog_assets.tasks import TaskQueue

    controller, sensor, assist = rig
    m, d = controller.mj_model, controller.mj_data
    nav = navigation.Navigator(m, HOUSE_PLACES, rooms=HOUSE_ROOMS)
    tasks = TaskQueue(nav)
    controller.reset()
    assist.reset()
    tasks.load(keyword_plan("go to the bedroom, then come back", list(HOUSE_PLACES), "home"))
    reached, contacts = [], 0
    for _ in range(int(60 / model.ctrl_dt())):
        tasks.update(d)
        if not tasks.busy and not nav.active:
            break
        distances = sensor.read()
        auto = nav.update(d, sensor.hit_points(navigation.SENSED_RANGE))
        if nav.status.state == "arrived":  # Before the queue starts the next leg.
            reached.append(nav.status.goal)
        command = assist.adjust(auto if auto is not None else np.zeros(3), distances)
        controller.apply(controller.compute_ctrl(command))
        assert not controller.is_down()
        contacts += _body_contacts(m, d) > 0
    assert reached == ["bedroom", "home"], nav.status.message
    assert contacts == 0
    assert np.linalg.norm(d.qpos[:2] - HOUSE_PLACES["home"]) <= navigation.ARRIVE_RADIUS
