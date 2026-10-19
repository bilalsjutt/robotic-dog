"""Phase 4: map, planner, path following and the navigator (PHASES.md 4.5)."""

import io

import mujoco
import numpy as np
import pytest

from robotic_dog_assets import model, navigation, scene
from robotic_dog_assets.assist import Assist
from robotic_dog_assets.controller import Controller
from robotic_dog_assets.policy import Policy
from robotic_dog_assets.sensors import RangeSensor
from robotic_dog_assets.textinput import TextCommands, parse

PLACES = navigation.load_places()


@pytest.fixture(scope="module")
def apt_model():
    return scene.build_apartment()


@pytest.fixture(scope="module")
def planner(apt_model):
    return navigation.Planner(navigation.OccupancyGrid(apt_model))


@pytest.fixture(scope="module")
def policy():
    return Policy()


# --- Map and planner ------------------------------------------------------------


def test_map_marks_scenery_and_leaves_doorway_open(planner):
    grid = planner.grid
    assert grid.static[grid.cell([4.0, 0.0])]  # Kitchen island.
    assert grid.static[grid.cell([-2.0, 0.0])]  # West wall.
    assert grid.free[grid.cell([2.0, 0.0])]  # Doorway centre.
    assert not grid.free[grid.cell([2.0, 0.7])]  # Doorway post.


def test_runtime_box_is_not_mapped(apt_model):
    m = scene.build_apartment()
    d = mujoco.MjData(m)
    model.reset_to_home(m, d)
    scene.toggle_obstacle(m, d)
    grid = navigation.OccupancyGrid(m)
    assert grid.free[grid.cell(m.geom(scene.OBSTACLE).pos[:2])]


@pytest.mark.parametrize("name", sorted(PLACES))
def test_places_fit_the_robot_at_any_heading(apt_model, name):
    d = mujoco.MjData(apt_model)
    controller = Controller(apt_model, d)
    for yaw in np.radians(np.arange(0, 360, 30)):
        controller.reset()
        d.qpos[:2] = PLACES[name]
        d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(apt_model, d)
        assert not controller.overlaps_scenery(), np.degrees(yaw)


def test_every_place_reaches_every_other(planner):
    for goal in PLACES:
        assert planner.set_goal(PLACES[goal])
        for start in PLACES:
            assert planner.path_from(PLACES[start]) is not None, (start, goal)


def test_route_goes_through_doorway_with_clearance(planner):
    planner.set_goal(PLACES["kitchen"])
    path = planner.path_from(PLACES["home"])
    np.testing.assert_allclose(path[0], PLACES["home"])
    np.testing.assert_allclose(path[-1], PLACES["kitchen"])
    assert len(path) <= 8, "waypoints not simplified"
    # Where the route crosses x = 2 it is inside the 1.2 m doorway with margin.
    for a, b in zip(path[:-1], path[1:]):
        if (a[0] - 2.0) * (b[0] - 2.0) < 0:
            y = a[1] + (b[1] - a[1]) * (2.0 - a[0]) / (b[0] - a[0])
            assert abs(y) < 0.35
    for a, b in zip(path[:-1], path[1:]):
        assert planner._segment_clearance(a, b) >= navigation.INFLATE


def test_pursue_turns_before_walking():
    path = np.array([[0.0, 0.0], [0.0, 2.0]])  # Straight ahead along +y.
    # Facing 150 deg right of the path: turn left on the spot first.
    command, remaining = navigation.pursue(path, np.zeros(2), yaw=np.radians(-60))
    assert command[0] == 0.0 and command[2] > 0
    command, _ = navigation.pursue(path, np.zeros(2), yaw=np.pi / 2)
    assert command[0] > 0.5 and abs(command[2]) < 0.1
    assert remaining == pytest.approx(2.0)


# --- Typed commands and override ----------------------------------------------------


@pytest.mark.parametrize(
    "line, parsed",
    [("go to kitchen", ("goto", "kitchen")), ("Go to the Living Room", ("goto", "living_room")),
     ("goto sofa", ("goto", "sofa")), ("stop", ("stop", "")), ("where am I", ("where", "")),
     ("list places", ("list", "")), ("dance", ("unknown", "dance")), ("   ", None)],
)
def test_parse(line, parsed):
    assert parse(line) == parsed


def test_text_input_disabled_without_terminal():
    assert not TextCommands(io.StringIO("go to kitchen\n")).enabled


def test_overrides():
    assert not navigation.overrides(np.zeros(3), [])
    assert navigation.overrides(np.array([0.0, 0.0, 0.3]), [])
    assert navigation.overrides(np.zeros(3), ["abort"])


# --- Closed loop -----------------------------------------------------------------------


def _rig(policy, start, box=None):
    m = scene.build_apartment()  # Own copy: tests may move the box.
    d = mujoco.MjData(m)
    controller = Controller(m, d, policy)
    sensor = RangeSensor(m, d)
    assist = Assist(sensor.angles, model.command_limits())
    controller.reset()
    d.qpos[:2] = PLACES[start]
    mujoco.mj_forward(m, d)
    if box is not None:
        m.geom(scene.OBSTACLE).pos[:] = [*box, scene.OBSTACLE_SIZE[2] / 2]
        mujoco.mj_kinematics(m, d)
    return m, d, controller, sensor, assist


def _run(rig, navigator, seconds, on_tick=None):
    m, d, controller, sensor, assist = rig
    bumpers = set(np.flatnonzero(m.geom_contype == scene.ROBOT_CONTYPE))
    scenery = set(np.flatnonzero(m.geom_group == scene.SCENERY_GROUP))
    contacts = 0
    for _ in range(int(seconds / model.ctrl_dt())):
        if on_tick is not None:
            on_tick(d)
        distances = sensor.read()
        auto = navigator.update(d, sensor.hit_points(navigation.SENSED_RANGE))
        command = assist.adjust(auto if auto is not None else np.zeros(3), distances)
        controller.apply(controller.compute_ctrl(command))
        assert not controller.is_down(), f"fell at t={d.time:.2f}s"
        if any((c.geom1 in bumpers and c.geom2 in scenery)
               or (c.geom2 in bumpers and c.geom1 in scenery) for c in d.contact[: d.ncon]):
            contacts += 1
        if navigator.status.state in ("arrived", "failed"):
            break
    return contacts


@pytest.mark.parametrize(
    "start, goal",
    [("home", "kitchen"), ("kitchen", "sofa"), ("armchair", "shelf"), ("shelf", "armchair")],
)
def test_drives_to_goal(policy, start, goal):
    rig = _rig(policy, start)
    navigator = navigation.Navigator(rig[0])
    assert navigator.go_to(goal, rig[1]).startswith("going to")
    assert _run(rig, navigator, 30.0) == 0
    assert navigator.status.state == "arrived"
    assert np.linalg.norm(rig[1].qpos[:2] - PLACES[goal]) <= navigation.ARRIVE_RADIUS


def test_new_goal_mid_journey(policy):
    rig = _rig(policy, "home")
    navigator = navigation.Navigator(rig[0])
    navigator.go_to("kitchen", rig[1])

    def switch(d):
        if abs(d.time - 4.0) < 1e-3:
            navigator.go_to("sofa", d)

    _run(rig, navigator, 30.0, on_tick=switch)
    assert navigator.status.state == "arrived" and navigator.status.goal == "sofa"


def test_avoids_unmapped_box_on_route(policy):
    rig = _rig(policy, "home", box=(0.6, 0.1))
    navigator = navigation.Navigator(rig[0])
    navigator.go_to("kitchen", rig[1])
    assert _run(rig, navigator, 30.0) == 0
    assert navigator.status.state == "arrived"


def test_blocked_doorway_gives_up_cleanly(policy):
    rig = _rig(policy, "home", box=(2.0, 0.0))
    navigator = navigation.Navigator(rig[0])
    navigator.go_to("kitchen", rig[1])
    assert _run(rig, navigator, 40.0) == 0
    assert navigator.status.state == "failed"
    assert "blocked" in navigator.status.message or "stuck" in navigator.status.message
    assert not navigator.active


def test_timeout(policy):
    rig = _rig(policy, "home")
    navigator = navigation.Navigator(rig[0], timeout=2.0)
    navigator.go_to("kitchen", rig[1])
    _run(rig, navigator, 5.0)
    assert navigator.status.state == "failed" and "timed out" in navigator.status.message


def test_cancel_and_unknown_place(policy, apt_model):
    d = mujoco.MjData(apt_model)
    model.reset_to_home(apt_model, d)
    navigator = navigation.Navigator(apt_model)
    assert "unknown place" in navigator.go_to("garage", d)
    assert not navigator.active
    navigator.go_to("kitchen", d)
    assert navigator.active
    navigator.cancel("manual override")
    assert not navigator.active and navigator.update(d) is None
    assert "living room" in navigator.where(d)
