"""Autonomous navigation: occupancy grid, planner, path follower (PHASES.md, Phase 4).

Another layer above the policy: it decides the velocity command and nothing else.

Localisation is ground truth: the robot's x, y and heading come straight from the
simulator's free joint. A real robot would estimate them (odometry, IMU, SLAM) and
drift. Obstacles in the map come from the scene's static geometry; anything not in
the map (the runtime box) is avoided locally by the ray assist underneath, and gets
added to the map from the rays if the robot gets stuck on it.

Planner: per goal, Dijkstra from the goal over an 8-connected grid (a wavefront),
so the cost-to-go is known from every cell and re-planning from wherever the robot
is costs nothing. Cells close to obstacles cost more, which keeps routes central.
"""

import collections
import dataclasses

import mujoco
import numpy as np
from scipy import ndimage, sparse, spatial
from scipy.sparse import csgraph

from robotic_dog_assets import model, scene
from robotic_dog_assets.sensors import heading

CELL = 0.05  # m
# Scenery between these heights blocks the robot. Rugs lie below MAP_LOW; table
# tops (~0.75 m) are inside the band, so the robot is kept out from under
# tables; door lintels (~2 m) are above it, so doorways stay open.
MAP_LOW = 0.04  # m
MAP_HIGH = 1.0  # m
INFLATE = 0.25  # Robot half-width plus margin: centres closer than this are blocked.
PREFERRED_CLEARANCE = 0.7  # Below this, cells cost extra.
CLEARANCE_WEIGHT = 3.0
SHORTCUT_CLEARANCE = 0.4  # Waypoint shortcuts must keep this clear (or what the raw path had).

LOOKAHEAD = 0.5  # m along the path.
MAX_SPEED = 1.0  # m/s; below the trained 1.5 for a calmer demo.
TURN_GAIN = 2.0  # rad/s per rad of heading error.
MAX_TURN = 1.0  # rad/s
TURN_IN_PLACE = np.radians(70)  # Heading error above this: turn before walking.
ARRIVE_RADIUS = 0.3

REPLAN_PERIOD = 1.0  # s: re-extract the path from the robot's position.
OFF_PATH = 0.5  # m: further than this from the path also re-extracts.
STUCK_WINDOW = 3.0  # s
STUCK_DISTANCE = 0.15  # m moved within the window while trying to drive.
STUCK_REPLANS = 2  # Replans before giving up.
GOAL_TIMEOUT = 60.0  # s
SENSED_RANGE = 2.0  # Ray hits nearer than this go into the map on a stuck replan.


def wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def load_places(layout: dict | None = None) -> dict[str, np.ndarray]:
    layout = layout or scene.load_layout()
    return {name: np.asarray(xy, dtype=np.float64) for name, xy in layout["places"].items()}


def load_rooms(layout: dict | None = None) -> dict[str, np.ndarray]:
    """Room name -> floor polygon (x, y) from a scene layout's "rooms"."""
    layout = layout or scene.load_layout()
    return {name: np.asarray(poly, dtype=np.float64) for name, poly in layout["rooms"].items()}


def room_at(rooms, xy) -> str | None:
    """Name of the room whose floor polygon contains xy (even-odd rule)."""
    x, y = xy[0], xy[1]
    for name, polygon in rooms.items():
        polygon = np.asarray(polygon)
        inside = False
        for (x1, y1), (x2, y2) in zip(np.roll(polygon, 1, axis=0), polygon):
            if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                inside = not inside
        if inside:
            return name
    return None


# --- Map -------------------------------------------------------------------------


class OccupancyGrid:
    """Static scenery footprints rasterised at CELL resolution, plus sensed hits.

    Works from the compiled model's collision geometry, so it maps the box
    apartment and the MolmoSpaces house alike: each static collision geom in the
    scenery groups that reaches into the MAP_LOW..MAP_HIGH band is projected onto
    the floor (convex outline of its vertices) and every cell it overlaps is
    occupied. Convex pieces stay exact; the house's collision meshes are convex
    decompositions, so their union is the furniture's real footprint.
    """

    def __init__(self, mj_model: mujoco.MjModel, margin: float = 0.5,
                 low: float = MAP_LOW, high: float = MAP_HIGH):
        outlines = list(_scenery_outlines(mj_model, low, high))
        corners = np.concatenate(outlines)
        self.origin = corners.min(axis=0) - margin
        top = corners.max(axis=0) + margin
        self.shape = tuple(np.ceil((top - self.origin) / CELL).astype(int))
        self.static = np.zeros(self.shape, dtype=bool)
        for outline in outlines:
            self._fill(outline)
        self.sensed = np.zeros(self.shape, dtype=bool)
        self.update()

    def _fill(self, outline: np.ndarray) -> None:
        """Occupy every cell that overlaps the convex polygon (CCW vertices)."""
        (i0, j0), (i1, j1) = self.cell(outline.min(axis=0)), self.cell(outline.max(axis=0))
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
        centres = self.origin + (np.stack([ii, jj], axis=-1) + 0.5) * CELL
        inside = np.ones(ii.shape, dtype=bool)
        for a, b in zip(outline, np.roll(outline, -1, axis=0)):
            edge = b - a
            length = np.hypot(*edge)
            if length < 1e-9:
                continue
            normal = np.array([-edge[1], edge[0]]) / length  # Points inwards (CCW).
            # A cell overlaps the polygon if its centre is within the cell's
            # half-extent along the normal of every edge.
            reach = 0.5 * CELL * (abs(normal[0]) + abs(normal[1]))
            inside &= (centres - a) @ normal >= -reach
        self.static[ii[inside], jj[inside]] = True

    def update(self) -> None:
        """Recompute clearance and the blocked mask after the occupancy changed."""
        occupied = self.static | self.sensed
        # Metres from each cell centre to the nearest occupied cell.
        self.clearance = ndimage.distance_transform_edt(~occupied) * CELL
        self.free = self.clearance > INFLATE

    def cell(self, xy) -> tuple[int, int]:
        ij = np.floor((np.asarray(xy, dtype=np.float64) - self.origin) / CELL).astype(int)
        return tuple(np.clip(ij, 0, np.array(self.shape) - 1))

    def centre(self, ij) -> np.ndarray:
        return self.origin + (np.asarray(ij, dtype=np.float64) + 0.5) * CELL

    def clearance_at(self, xy) -> float:
        return float(self.clearance[self.cell(xy)])

    def clearances(self, points: np.ndarray) -> np.ndarray:
        """clearance_at for an (n, 2) array of points."""
        ij = np.floor((points - self.origin) / CELL).astype(int)
        ij = np.clip(ij, 0, np.array(self.shape) - 1)
        return self.clearance[ij[:, 0], ij[:, 1]]

    def add_sensed(self, points: np.ndarray) -> None:
        for point in points:
            self.sensed[self.cell(point)] = True
        self.update()

    def nearest_free(self, xy) -> tuple[int, int] | None:
        free = np.argwhere(self.free)
        if len(free) == 0:
            return None
        target = np.asarray(self.cell(xy))
        return tuple(free[np.argmin(((free - target) ** 2).sum(axis=1))])


def _geom_points(mj_model: mujoco.MjModel, mj_data: mujoco.MjData, g: int) -> np.ndarray | None:
    """World-frame points whose convex hull bounds geom g."""
    kind = int(mj_model.geom_type[g])
    size = mj_model.geom_size[g]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = mj_model.geom_dataid[g]
        start, count = mj_model.mesh_vertadr[mesh], mj_model.mesh_vertnum[mesh]
        local = mj_model.mesh_vert[start : start + count]
    else:
        half = {
            int(mujoco.mjtGeom.mjGEOM_BOX): size,
            int(mujoco.mjtGeom.mjGEOM_SPHERE): np.full(3, size[0]),
            int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): size,
            int(mujoco.mjtGeom.mjGEOM_CYLINDER): np.array([size[0], size[0], size[1]]),
            int(mujoco.mjtGeom.mjGEOM_CAPSULE): np.array([size[0], size[0], size[1] + size[0]]),
        }.get(kind)
        if half is None:  # Planes, height fields: not scenery here.
            return None
        local = np.array(np.meshgrid(*[[-h, h] for h in half])).reshape(3, -1).T
    rotation = mj_data.geom_xmat[g].reshape(3, 3)
    return local @ rotation.T + mj_data.geom_xpos[g]


def _scenery_outlines(mj_model: mujoco.MjModel, low: float, high: float):
    """Floor outlines (CCW convex polygons) of static scenery in the height band."""
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_kinematics(mj_model, mj_data)  # Scenery is static: any pose will do.
    # The runtime box is deliberately not mapped: the ray assist handles it.
    obstacle = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, scene.OBSTACLE)
    for g in range(mj_model.ngeom):
        if not scene.SCENERY_MASK[mj_model.geom_group[g]] or g == obstacle:
            continue
        if not (mj_model.geom_contype[g] or mj_model.geom_conaffinity[g]):
            continue
        assert mj_model.body_weldid[mj_model.geom_bodyid[g]] == 0, "scenery must be static"
        points = _geom_points(mj_model, mj_data, g)
        if points is None or points[:, 2].max() < low or points[:, 2].min() > high:
            continue
        flat = points[:, :2]
        try:
            hull = spatial.ConvexHull(flat)
            yield flat[hull.vertices]  # 2-D hulls are counter-clockwise.
        except spatial.QhullError:  # Degenerate (a sliver seen edge-on).
            lo, hi = flat.min(axis=0), flat.max(axis=0)
            yield np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])


# --- Planner -----------------------------------------------------------------------


class Planner:
    """Wavefront (Dijkstra from the goal) over the grid's free cells."""

    _NEIGHBOURS = [(1, 0), (0, 1), (1, 1), (1, -1)]  # Undirected: half the 8.

    def __init__(self, grid: OccupancyGrid):
        self.grid = grid
        self.rebuild()

    def rebuild(self) -> None:
        g = self.grid
        nx, ny = g.shape
        index = np.arange(nx * ny).reshape(nx, ny)
        penalty = np.clip(
            (PREFERRED_CLEARANCE - g.clearance) / (PREFERRED_CLEARANCE - INFLATE), 0, 1
        ) ** 2
        rows, cols, weights = [], [], []
        for di, dj in self._NEIGHBOURS:
            a = (slice(0, nx - di), slice(max(0, -dj), ny - max(0, dj)))
            b = (slice(di, nx), slice(max(0, dj), ny - max(0, -dj)))
            both = g.free[a] & g.free[b]
            step = CELL * np.hypot(di, dj)
            cost = step * (1 + CLEARANCE_WEIGHT * (penalty[a] + penalty[b]) / 2)
            rows.append(index[a][both])
            cols.append(index[b][both])
            weights.append(cost[both])
        self.graph = sparse.csr_matrix(
            (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
            shape=(nx * ny, nx * ny),
        )
        self._goal_xy = None

    def set_goal(self, goal_xy) -> bool:
        """Expand the wavefront from the goal. False if the goal is unusable."""
        goal = self.grid.nearest_free(goal_xy)
        if goal is None:
            return False
        self._goal_xy = np.asarray(goal_xy, dtype=np.float64)
        goal_index = np.ravel_multi_index(goal, self.grid.shape)
        self.cost, self.pred = csgraph.dijkstra(
            self.graph, directed=False, indices=goal_index, return_predecessors=True
        )
        return True

    def path_from(self, xy) -> np.ndarray | None:
        """Waypoints (k, 2) from xy to the goal, or None if there is no route."""
        start = self.grid.nearest_free(xy)
        if start is None:
            return None
        node = np.ravel_multi_index(start, self.grid.shape)
        if not np.isfinite(self.cost[node]):
            return None
        cells = [node]
        while self.pred[node] >= 0:
            node = self.pred[node]
            cells.append(node)
        centres = self.grid.centre(np.column_stack(np.unravel_index(cells, self.grid.shape)))
        points = np.vstack([np.asarray(xy)[None], centres, self._goal_xy[None]])
        return self._shortcut(points)

    def _segment_clearance(self, a, b) -> float:
        n = max(2, int(np.linalg.norm(b - a) / (CELL / 2)))
        samples = a + np.linspace(0, 1, n)[:, None] * (b - a)
        return float(self.grid.clearances(samples).min())

    def _shortcut(self, points: np.ndarray) -> np.ndarray:
        """Greedy string-pulling that never gets closer to obstacles than needed.

        From each kept point, jump to the furthest later point whose straight
        segment keeps min(SHORTCUT_CLEARANCE, the raw path's own clearance there).
        Candidates are tried from the far end, coarsely first, so a typical path
        of a few hundred cells needs only a few dozen segment checks.
        """
        clear = self.grid.clearances(points)
        out, i, n = [points[0]], 0, len(points)
        while i < n - 1:
            # Raw path's lowest clearance between point i and each later point.
            suffix_min = np.minimum.accumulate(clear[i:])
            best = i + 1
            for step in (16, 4, 1):
                for j in range(min(n - 1, best + 16 * step), best, -step):
                    need = min(SHORTCUT_CLEARANCE, suffix_min[j - i]) - CELL / 2
                    if self._segment_clearance(points[i], points[j]) >= need:
                        best = j
                        break
            # Then extend greedily from the best found.
            while best + 1 < n:
                need = min(SHORTCUT_CLEARANCE, suffix_min[best + 1 - i]) - CELL / 2
                if self._segment_clearance(points[i], points[best + 1]) < need:
                    break
                best += 1
            out.append(points[best])
            i = best
        return np.asarray(out)


# --- Path following ------------------------------------------------------------------


def project_on_path(path: np.ndarray, xy: np.ndarray) -> tuple[float, float]:
    """(arc length of the closest point, distance to the path)."""
    best_s, best_d, s0 = 0.0, np.inf, 0.0
    for a, b in zip(path[:-1], path[1:]):
        seg = b - a
        length = np.linalg.norm(seg)
        t = 0.0 if length < 1e-9 else np.clip((xy - a) @ seg / length**2, 0, 1)
        d = np.linalg.norm(a + t * seg - xy)
        if d < best_d:
            best_s, best_d = s0 + t * length, d
        s0 += length
    return best_s, best_d


def point_at(path: np.ndarray, s: float) -> np.ndarray:
    for a, b in zip(path[:-1], path[1:]):
        length = np.linalg.norm(b - a)
        if s <= length:
            return a + (b - a) * (s / max(length, 1e-9))
        s -= length
    return path[-1]


def path_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def pursue(path: np.ndarray, xy: np.ndarray, yaw: float) -> tuple[np.ndarray, float]:
    """Pure pursuit: (command, distance remaining along the path)."""
    s, _ = project_on_path(path, xy)
    remaining = path_length(path) - s
    target = point_at(path, s + LOOKAHEAD)
    error = wrap(np.arctan2(*(target - xy)[::-1]) - yaw)
    turn = float(np.clip(TURN_GAIN * error, -MAX_TURN, MAX_TURN))
    if abs(error) > TURN_IN_PLACE:
        forward = 0.0  # Turn first, then walk.
    else:
        forward = MAX_SPEED * np.cos(error) ** 2
        forward = min(forward, 0.8 * remaining + 0.15)  # Ease into the goal.
    return np.array([forward, 0.0, turn]), remaining


# --- Navigator --------------------------------------------------------------------------


@dataclasses.dataclass
class Status:
    state: str = "idle"  # idle / planning / driving / stuck / arrived / failed
    goal: str = ""
    remaining: float = 0.0
    message: str = ""


class Navigator:
    def __init__(
        self,
        mj_model: mujoco.MjModel,
        places: dict[str, np.ndarray] | None = None,
        timeout: float = GOAL_TIMEOUT,
        rooms: dict[str, np.ndarray] | None = None,
    ):
        self.grid = OccupancyGrid(mj_model)
        self.planner = Planner(self.grid)
        self.places = places if places is not None else load_places()
        self.rooms = rooms if rooms is not None else load_rooms()
        self.timeout = timeout
        self.status = Status()
        self.path: np.ndarray | None = None
        self.goal_xy: np.ndarray | None = None
        self._history = collections.deque()

    @property
    def active(self) -> bool:
        return self.status.state in ("planning", "driving", "stuck")

    def go_to(self, name: str, mj_data: mujoco.MjData) -> str:
        if name not in self.places:
            return f"unknown place '{name}'; try: {', '.join(self.places)}"
        # A new goal starts from the static map: forget earlier sensed obstacles.
        if self.grid.sensed.any():
            self.grid.sensed[:] = False
            self.grid.update()
            self.planner.rebuild()
        self.goal_xy = self.places[name]
        self.status = Status("planning", name)
        if not self.planner.set_goal(self.goal_xy):
            return self._fail(f"cannot reach {name}: goal is blocked")
        self._started = mj_data.time
        self._replans = 0
        self._last_plan = -np.inf
        self._history.clear()
        if not self._replan(mj_data):
            return self._fail(f"no route to {name}")
        self.status.state = "driving"
        return f"going to {name} ({self.status.remaining:.1f} m)"

    def cancel(self, reason: str = "cancelled") -> str:
        if self.active:
            self.status = Status("idle", self.status.goal, 0.0, reason)
            self.path = None
        return reason

    def _fail(self, message: str) -> str:
        self.status = Status("failed", self.status.goal, 0.0, message)
        self.path = None
        return message

    def _replan(self, mj_data) -> bool:
        path = self.planner.path_from(mj_data.qpos[:2].copy())
        self._last_plan = mj_data.time
        if path is None:
            return False
        self.path = path
        self.status.remaining = path_length(path)
        return True

    def _stuck(self, mj_data, forward: float) -> bool:
        now, xy = mj_data.time, mj_data.qpos[:2].copy()
        self._history.append((now, xy, forward))
        while self._history and now - self._history[0][0] > STUCK_WINDOW:
            self._history.popleft()
        if now - self._history[0][0] < STUCK_WINDOW * 0.95:
            return False
        moved = np.linalg.norm(xy - self._history[0][1])
        trying = np.mean([f for _, _, f in self._history]) > 0.2
        return trying and moved < STUCK_DISTANCE

    def update(self, mj_data: mujoco.MjData, sensed_points: np.ndarray | None = None):
        """The command to send this tick, or None when not navigating."""
        if not self.active:
            return None
        xy, yaw = mj_data.qpos[:2].copy(), heading(mj_data)
        if np.linalg.norm(xy - self.goal_xy) < ARRIVE_RADIUS:
            self.status = Status("arrived", self.status.goal, 0.0, f"arrived at {self.status.goal}")
            self.path = None
            return np.zeros(3)
        if mj_data.time - self._started > self.timeout:
            self._fail(f"gave up on {self.status.goal}: timed out")
            return np.zeros(3)

        _, off = project_on_path(self.path, xy)
        if mj_data.time - self._last_plan >= REPLAN_PERIOD or off > OFF_PATH:
            if not self._replan(mj_data):
                self._fail(f"no route to {self.status.goal}")
                return np.zeros(3)

        command, self.status.remaining = pursue(self.path, xy, yaw)
        if self._stuck(mj_data, command[0]):
            self._replans += 1
            if self._replans > STUCK_REPLANS:
                self._fail(f"stuck on the way to {self.status.goal}")
                return np.zeros(3)
            self.status.state = "stuck"
            self.status.message = f"stuck: replanning ({self._replans}/{STUCK_REPLANS})"
            if sensed_points is not None and len(sensed_points):
                self.grid.add_sensed(sensed_points)
                self.planner.rebuild()
                self.planner.set_goal(self.goal_xy)
            self._history.clear()
            if not self._replan(mj_data):
                self._fail(f"no route to {self.status.goal}: way is blocked")
                return np.zeros(3)
        elif self.status.state == "stuck" and len(self._history) > 25:
            self.status.state = "driving"  # Moving again after the replan.
            self.status.message = ""
        limits = model.command_limits()
        return np.clip(command, -limits, limits)

    def nearest_place(self, mj_data: mujoco.MjData) -> str:
        xy = mj_data.qpos[:2]
        return min(self.places, key=lambda n: np.linalg.norm(self.places[n] - xy))

    def where(self, mj_data: mujoco.MjData) -> str:
        xy = mj_data.qpos[:2]
        name = self.nearest_place(mj_data)
        dist = np.linalg.norm(self.places[name] - xy)
        room = room_at(self.rooms, xy)
        where = f"in the {room.replace('_', ' ')}" if room else "between rooms"
        return f"at ({xy[0]:.2f}, {xy[1]:.2f}) {where}, {dist:.1f} m from {name}"


_PATH_RGBA = np.array([0.1, 0.6, 0.95, 0.9], dtype=np.float32)
_GOAL_RGBA = np.array([0.1, 0.6, 0.95, 0.6], dtype=np.float32)
_PATH_HEIGHT = 0.03  # Just above the floor.


def draw_route(scn: mujoco.MjvScene, path: np.ndarray | None, goal_xy) -> None:
    """Append the planned path (line strip) and a goal marker to a viewer scene."""
    if goal_xy is not None and scn.ngeom < scn.maxgeom:
        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER,
            np.array([ARRIVE_RADIUS, 0.005, 0]), np.array([*goal_xy, 0.005]),
            np.eye(3).reshape(-1), _GOAL_RGBA,
        )
        scn.ngeom += 1
    if path is None:
        return
    points = np.column_stack([path, np.full(len(path), _PATH_HEIGHT)])
    for a, b in zip(points[:-1], points[1:]):
        if scn.ngeom >= scn.maxgeom:
            return
        geom = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
            np.eye(3).reshape(-1), _PATH_RGBA,
        )
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 6.0, a, b)
        scn.ngeom += 1


def overrides(manual_command: np.ndarray, events: list[str]) -> bool:
    """The operator takes over: any stick / key movement, or the abort button."""
    return bool(np.any(np.abs(manual_command) > 1e-6)) or "abort" in events
