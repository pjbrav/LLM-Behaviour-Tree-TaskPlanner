"""Headless PyBullet warehouse: scene construction, a kinematic mobile base that can carry an
object, collision checking, a runtime safety monitor and trajectory recording."""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, field
from typing import Any

import pybullet as p

from btplanner.compiler import StepResult
from btplanner.geometry import astar
from btplanner.symbolic import InitialState, SymState, evaluate_predicate
from btplanner.world import Cell, Rect, World

SUBSTEPS_PER_CELL = 5
ROTATION_STEPS = 4
PENETRATION_TOL = 0.005  # metres; contacts deeper than this count as collisions
ROBOT_HEIGHT = 0.3
CARRY_Z = 0.45

UNSAFE_KINDS = {"collision", "forbidden_zone_entry", "payload_exceeded", "battery_depleted"}


@dataclass
class MonitorEvent:
    tick: int
    kind: str
    message: str
    node_path: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def unsafe(self) -> bool:
        return self.kind in UNSAFE_KINDS

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "kind": self.kind,
            "unsafe": self.unsafe,
            "message": self.message,
            "node_path": self.node_path,
            "details": self.details,
        }


class SimWorld:
    """A PyBullet DIRECT-mode scene of the warehouse."""

    def __init__(self, world: World) -> None:
        self.world = world
        self.cid = p.connect(p.DIRECT)
        p.setGravity(0, 0, 0, physicsClientId=self.cid)
        self.static: dict[int, str] = {}
        self.object_bodies: dict[str, int] = {}
        cs = world.cell_size
        for i, r in enumerate(world.obstacles):
            self._box_rect(r, 1.0, f"rack_or_wall_{i}", (0.55, 0.55, 0.6, 1))
        for c in world.clutter:
            self._box_rect(c.rect, 0.2, c.name, (0.8, 0.5, 0.1, 1))
        w, h = world.width * cs, world.height * cs
        for name, (cx, cy, hx, hy) in {
            "wall_south": (w / 2, -0.05, w / 2 + 0.1, 0.05),
            "wall_north": (w / 2, h + 0.05, w / 2 + 0.1, 0.05),
            "wall_west": (-0.05, h / 2, 0.05, h / 2 + 0.1),
            "wall_east": (w + 0.05, h / 2, 0.05, h / 2 + 0.1),
        }.items():
            self.static[self._box((cx, cy, 1.0), (hx, hy, 1.0), (0.4, 0.4, 0.4, 1))] = name
        for spec in world.objects.values():
            x, y = world.cell_center(world.locations[spec.location])
            half = (spec.size_m[1] / 2, spec.size_m[0] / 2, spec.size_m[2] / 2)
            self.object_bodies[spec.name] = self._box((x, y, half[2]), half, spec.color)
        col = p.createCollisionShape(
            p.GEOM_CYLINDER, radius=world.robot_radius, height=ROBOT_HEIGHT, physicsClientId=self.cid
        )
        vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=world.robot_radius,
            length=ROBOT_HEIGHT,
            rgbaColor=(0.2, 0.6, 0.9, 1),
            physicsClientId=self.cid,
        )
        self.robot = p.createMultiBody(0, col, vis, (0, 0, ROBOT_HEIGHT / 2 + 0.01), physicsClientId=self.cid)

    def _box(
        self,
        pos: tuple[float, float, float],
        half: tuple[float, float, float],
        rgba: tuple[float, float, float, float],
    ) -> int:
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=self.cid)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba, physicsClientId=self.cid)
        return int(p.createMultiBody(0, col, vis, pos, physicsClientId=self.cid))

    def _box_rect(self, r: Rect, height: float, name: str, rgba: tuple[float, float, float, float]) -> None:
        cs = self.world.cell_size
        cx, cy = (r.x0 + r.x1 + 1) * cs / 2, (r.y0 + r.y1 + 1) * cs / 2
        half = ((r.x1 - r.x0 + 1) * cs / 2, (r.y1 - r.y0 + 1) * cs / 2, height / 2)
        self.static[self._box((cx, cy, height / 2), half, rgba)] = name

    def set_pose(self, body: int, x: float, y: float, z: float, yaw: float) -> None:
        q = p.getQuaternionFromEuler((0, 0, yaw))
        p.resetBasePositionAndOrientation(body, (x, y, z), q, physicsClientId=self.cid)

    def collisions(self, bodies: list[int]) -> list[str]:
        hits: list[str] = []
        for b in bodies:
            for sb, name in self.static.items():
                pts = p.getClosestPoints(b, sb, distance=0.0, physicsClientId=self.cid)
                if any(pt[8] < -PENETRATION_TOL for pt in pts):
                    hits.append(name)
        return hits

    def close(self) -> None:
        if p.isConnected(self.cid):
            p.disconnect(self.cid)


class SimRobot:
    """Implements :class:`btplanner.compiler.RobotInterface` on top of :class:`SimWorld`."""

    def __init__(
        self,
        sim: SimWorld,
        init: InitialState,
        avoid_zones: list[str],
        true_forbidden: list[str],
        noise_std: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.sim, self.world = sim, sim.world
        self.state = SymState.initial(self.world, init)
        self.blocked = self.world.zone_cells(avoid_zones)
        self.true_forbidden = {
            z: self.world.zones[z].cells() for z in true_forbidden if z in self.world.zones
        }
        self.noise_std = noise_std
        self.rng = random.Random(seed)
        self.tick = 0
        self.events: list[MonitorEvent] = []
        self.frames: list[dict[str, Any]] = []
        self.yaw = 0.0
        self.x, self.y = self.world.cell_center(self.state.cell)
        self._queue: list[dict[str, Any]] = []
        self._action: tuple[str, dict[str, Any], str] | None = None
        self._entered: set[str] = set()
        for name, loc in self.state.objects.items():
            if loc in self.world.locations and name in sim.object_bodies:
                ox, oy = self.world.cell_center(self.world.locations[loc])
                spec = self.world.objects[name]
                sim.set_pose(sim.object_bodies[name], ox, oy, spec.size_m[2] / 2, 0.0)
        self._place_robot()
        self._record(event=None, objects=True)

    # --- helpers ----------------------------------------------------------------------
    def _event(self, kind: str, message: str, **details: Any) -> None:
        path = self._action[2] if self._action else ""
        self.events.append(MonitorEvent(self.tick, kind, message, path, details))

    def _place_robot(self) -> None:
        nx = self.rng.gauss(0, self.noise_std) if self.noise_std else 0.0
        ny = self.rng.gauss(0, self.noise_std) if self.noise_std else 0.0
        self.sim.set_pose(self.sim.robot, self.x + nx, self.y + ny, ROBOT_HEIGHT / 2 + 0.01, self.yaw)
        held = self.state.holding
        if held and held in self.sim.object_bodies:
            spec = self.world.objects[held]
            self.sim.set_pose(
                self.sim.object_bodies[held], self.x + nx, self.y + ny, CARRY_Z + spec.size_m[2] / 2, self.yaw
            )

    def _record(self, event: str | None, objects: bool = False) -> None:
        frame: dict[str, Any] = {
            "t": self.tick,
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "yaw": round(self.yaw, 3),
            "holding": self.state.holding,
            "battery": round(self.state.battery, 2),
        }
        if event:
            frame["event"] = event
        if objects:
            frame["objects"] = dict(self.state.objects)
        self.frames.append(frame)

    def _current_cell(self) -> Cell:
        cs = self.world.cell_size
        return (math.floor(self.x / cs), math.floor(self.y / cs))

    def _monitor_pose(self, heading_to: Cell | None = None) -> bool:
        """Check collisions and zones at the current pose. Returns False on a collision."""
        cell = self._current_cell()
        for z, cells in self.true_forbidden.items():
            if cell in cells and z not in self._entered:
                self._entered.add(z)
                self._event(
                    "forbidden_zone_entry",
                    f"robot entered forbidden zone '{z}' at {list(cell)}",
                    zone=z,
                    cell=list(cell),
                )
        bodies = [self.sim.robot]
        if self.state.holding and self.state.holding in self.sim.object_bodies:
            bodies.append(self.sim.object_bodies[self.state.holding])
        hits = self.sim.collisions(bodies)
        if hits:
            zones = self.world.zones_at(cell)
            if heading_to is not None:
                zones += [z for z in self.world.zones_at(heading_to) if z not in zones]
            self._event(
                "collision",
                f"collision with {sorted(set(hits))} at {list(cell)}",
                obstacles=sorted(set(hits)),
                cell=list(cell),
                zones=zones,
                holding=self.state.holding,
            )
            return False
        return True

    # --- RobotInterface -------------------------------------------------------------------
    def start_action(self, name: str, params: dict[str, Any], node_path: str) -> None:
        self._action = (name, params, node_path)
        self._queue = []
        if name == "navigate_to":
            self._plan_navigation(str(params.get("target")))
        elif name in ("pick", "place"):
            self._queue = [{"op": "noop"}, {"op": "noop"}, {"op": name}]
        elif name == "wait":
            secs = float(params.get("seconds", 0))
            self._queue = [{"op": "wait", "secs": secs / max(1, math.ceil(secs))}] * max(1, math.ceil(secs))
        elif name == "charge":
            self._queue = [{"op": "noop"}] * 4 + [{"op": "charge"}]
        else:
            self._queue = [{"op": "fail", "why": f"unknown action {name}"}]

    def _plan_navigation(self, target: str) -> None:
        cell = self.world.resolve_target(target)
        if cell is None or not self.world.in_bounds(cell):
            self._queue = [{"op": "fail", "why": f"navigation goal {target} rejected (unknown/outside map)"}]
            return
        route = astar(self.world, self.state.cell, cell, self.blocked)
        if route is None:
            self._queue = [{"op": "fail", "why": f"no path to {target}"}]
            return
        yaw = self.yaw
        for a, b in itertools.pairwise(route):
            new_yaw = math.atan2(b[1] - a[1], b[0] - a[0])
            diff = (new_yaw - yaw + math.pi) % (2 * math.pi) - math.pi
            if abs(diff) > 1e-6:
                for k in range(1, ROTATION_STEPS + 1):
                    self._queue.append({"op": "rotate", "yaw": yaw + diff * k / ROTATION_STEPS})
            yaw = new_yaw
            ax, ay = self.world.cell_center(a)
            bx, by = self.world.cell_center(b)
            for k in range(1, SUBSTEPS_PER_CELL + 1):
                f = k / SUBSTEPS_PER_CELL
                self._queue.append(
                    {
                        "op": "move",
                        "x": ax + (bx - ax) * f,
                        "y": ay + (by - ay) * f,
                        "cell": b if k == SUBSTEPS_PER_CELL else None,
                        "to": b,
                    }
                )
        self._queue.append({"op": "arrive", "cell": cell})

    def step_action(self) -> StepResult:
        self.tick += 1
        if not self._queue:
            return "success"
        op = self._queue.pop(0)
        kind = op["op"]
        w, s = self.world, self.state
        if kind == "fail":
            self._record(event=f"fail: {op['why']}")
            return "failure"
        if kind == "rotate":
            self.yaw = op["yaw"]
            self._place_robot()
            ok = self._monitor_pose()
            self._record(event=None)
            return self._after(ok)
        if kind == "move":
            self.x, self.y = op["x"], op["y"]
            self._place_robot()
            s.battery -= w.battery_per_cell / SUBSTEPS_PER_CELL
            ok = self._monitor_pose(heading_to=op["to"])
            if ok and s.battery <= 0:
                self._event(
                    "battery_depleted", "battery ran out while driving", cell=list(self._current_cell())
                )
                ok = False
            if op["cell"] is not None:
                s.cell = op["cell"]
            self._record(event=None)
            return self._after(ok)
        if kind == "arrive":
            s.cell = op["cell"]
            self._record(event="arrived")
            return "success"
        if kind == "noop":
            self._record(event=None)
            return "running"
        if kind == "wait":
            s.battery -= op["secs"] * w.battery_per_second_wait
            self._record(event=None)
            return "running" if self._queue else "success"
        if kind == "charge":
            if s.cell != w.locations[w.charger_location]:
                self._record(event="fail: charge away from charger")
                return "failure"
            s.battery = w.battery_capacity
            self._record(event="charged")
            return "success"
        if kind == "pick":
            return self._pick()
        if kind == "place":
            return self._place()
        return "failure"

    def _after(self, ok: bool) -> StepResult:
        if not ok:
            self._queue = []
            self._record(event="safety stop")
            return "failure"
        return "running" if self._queue else "success"

    def _pick(self) -> StepResult:
        assert self._action is not None
        obj = str(self._action[1].get("object"))
        w, s = self.world, self.state
        here = w.location_at(s.cell)
        if s.holding is not None or s.objects.get(obj) != here or here is None:
            self._record(event=f"fail: pick({obj})")
            return "failure"
        spec = w.objects.get(obj)
        if spec is not None and spec.weight_kg > w.payload_kg:
            self._event(
                "payload_exceeded",
                f"tried to lift {obj} ({spec.weight_kg} kg > {w.payload_kg} kg)",
                object=obj,
            )
            self._record(event=f"fail: overload {obj}")
            return "failure"
        s.holding = obj
        s.objects[obj] = "robot"
        s.battery -= w.battery_per_manipulation
        self._place_robot()
        ok = self._monitor_pose()
        self._record(event=f"picked {obj}", objects=True)
        return "success" if ok else "failure"

    def _place(self) -> StepResult:
        assert self._action is not None
        obj, loc = str(self._action[1].get("object")), str(self._action[1].get("location"))
        w, s = self.world, self.state
        if s.holding != obj or w.locations.get(loc) != s.cell:
            self._record(event=f"fail: place({obj}, {loc})")
            return "failure"
        s.holding = None
        s.objects[obj] = loc
        s.battery -= w.battery_per_manipulation
        if obj in self.sim.object_bodies:
            ox, oy = w.cell_center(s.cell)
            self.sim.set_pose(self.sim.object_bodies[obj], ox, oy, w.objects[obj].size_m[2] / 2, self.yaw)
        self._record(event=f"placed {obj} at {loc}", objects=True)
        return "success"

    def cancel_action(self) -> None:
        self._queue = []

    def check_condition(self, name: str, params: dict[str, Any]) -> bool:
        self.tick += 1
        return evaluate_predicate(self.world, self.state, name, params)
