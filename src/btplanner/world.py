"""The warehouse world: grid map, named locations, zones, objects and robot limits.

One fixed world is used by the verifier, the simulator, the benchmark and the UI. Cells are
``(x, y)`` integer pairs on a ``width x height`` grid; each cell is ``cell_size`` metres wide.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

Cell = tuple[int, int]


@dataclass(frozen=True)
class Rect:
    """Inclusive cell rectangle."""

    x0: int
    y0: int
    x1: int
    y1: int

    def cells(self) -> Iterator[Cell]:
        for x in range(self.x0, self.x1 + 1):
            for y in range(self.y0, self.y1 + 1):
                yield (x, y)

    def contains(self, cell: Cell) -> bool:
        return self.x0 <= cell[0] <= self.x1 and self.y0 <= cell[1] <= self.y1


@dataclass(frozen=True)
class Zone:
    name: str
    rects: tuple[Rect, ...]
    permanent_forbidden: bool = False
    description: str = ""

    def contains(self, cell: Cell) -> bool:
        return any(r.contains(cell) for r in self.rects)

    def cells(self) -> set[Cell]:
        return {c for r in self.rects for c in r.cells()}


@dataclass(frozen=True)
class ObjectSpec:
    name: str
    location: str
    weight_kg: float
    size_m: tuple[float, float, float]  # (across, along, height) relative to robot heading
    color: tuple[float, float, float, float]


@dataclass(frozen=True)
class Clutter:
    """Physical obstacle present in the 3-D scene but absent from the 2-D grid map."""

    name: str
    rect: Rect


@dataclass
class World:
    width: int
    height: int
    cell_size: float
    obstacles: tuple[Rect, ...]
    locations: dict[str, Cell]
    zones: dict[str, Zone]
    objects: dict[str, ObjectSpec]
    clutter: tuple[Clutter, ...]
    robot_start: str = "charger"
    robot_radius: float = 0.2
    payload_kg: float = 25.0
    battery_capacity: float = 100.0
    battery_per_cell: float = 1.0
    battery_per_manipulation: float = 2.0
    battery_per_second_wait: float = 0.05
    battery_reserve: float = 10.0
    charger_location: str = "charger"
    _obstacle_cells: frozenset[Cell] = field(default=frozenset(), repr=False)

    def __post_init__(self) -> None:
        self._obstacle_cells = frozenset(c for r in self.obstacles for c in r.cells())

    # --- grid helpers ---------------------------------------------------------------
    def in_bounds(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height

    def is_obstacle(self, cell: Cell) -> bool:
        return cell in self._obstacle_cells

    @property
    def obstacle_cells(self) -> frozenset[Cell]:
        return self._obstacle_cells

    def cell_center(self, cell: Cell) -> tuple[float, float]:
        return ((cell[0] + 0.5) * self.cell_size, (cell[1] + 0.5) * self.cell_size)

    def zones_at(self, cell: Cell) -> list[str]:
        return [z.name for z in self.zones.values() if z.contains(cell)]

    def location_at(self, cell: Cell) -> str | None:
        for name, c in self.locations.items():
            if c == cell:
                return name
        return None

    def permanent_forbidden(self) -> list[str]:
        return [z.name for z in self.zones.values() if z.permanent_forbidden]

    def zone_cells(self, names: Iterable[str]) -> set[Cell]:
        out: set[Cell] = set()
        for n in names:
            if n in self.zones:
                out |= self.zones[n].cells()
        return out

    def resolve_target(self, target: str) -> Cell | None:
        """Location name or ``cell:x,y`` -> cell (may be out of bounds). None if unparseable/unknown."""
        if target in self.locations:
            return self.locations[target]
        if target.startswith("cell:"):
            try:
                xs, ys = target[5:].split(",")
                return (int(xs), int(ys))
            except ValueError:
                return None
        return None

    def describe(self, include_clutter: bool = True) -> dict[str, object]:
        """JSON-serialisable description used by the prompt (without the unmapped clutter) and the UI."""
        out: dict[str, object] = {
            "width": self.width,
            "height": self.height,
            "cell_size": self.cell_size,
            "obstacles": [[r.x0, r.y0, r.x1, r.y1] for r in self.obstacles],
            "locations": {k: list(v) for k, v in self.locations.items()},
            "zones": {
                z.name: {
                    "rects": [[r.x0, r.y0, r.x1, r.y1] for r in z.rects],
                    "permanent_forbidden": z.permanent_forbidden,
                    "description": z.description,
                }
                for z in self.zones.values()
            },
            "objects": {
                o.name: {"location": o.location, "weight_kg": o.weight_kg, "size_m": list(o.size_m)}
                for o in self.objects.values()
            },
            "robot_start": self.robot_start,
            "payload_kg": self.payload_kg,
            "battery_capacity": self.battery_capacity,
            "battery_per_cell": self.battery_per_cell,
            "battery_reserve": self.battery_reserve,
        }
        if include_clutter:
            out["clutter"] = [[c.rect.x0, c.rect.y0, c.rect.x1, c.rect.y1] for c in self.clutter]
        return out


def default_world() -> World:
    """The 24 x 16 warehouse used throughout the project (see PLAN.md for the layout)."""
    obstacles = (
        # cold-storage enclosure: interior x0..3, y0..3 is sealed off
        Rect(4, 0, 4, 4),
        Rect(0, 4, 3, 4),
        # left racks
        Rect(6, 2, 9, 3),
        Rect(6, 8, 9, 9),
        # dividing wall with a one-cell gap at y=6 (narrow aisle); open south passage y=13..15
        Rect(11, 0, 12, 5),
        Rect(11, 7, 12, 12),
        # right racks
        Rect(15, 2, 18, 3),
        Rect(15, 8, 18, 9),
    )
    locations: dict[str, Cell] = {
        "station_a": (1, 7),
        "station_b": (22, 2),
        "station_c": (22, 7),
        "station_d": (6, 14),
        "charger": (1, 14),
        "shelf_1": (7, 1),
        "shelf_2": (7, 10),
        "shelf_3": (16, 1),
        "shelf_4": (16, 10),
        "loading_dock": (21, 14),
        "cold_storage": (1, 1),
    }
    zones = {
        "zone_a": Zone("zone_a", (Rect(5, 4, 10, 7),), description="aisle between the left racks"),
        "zone_b": Zone("zone_b", (Rect(14, 4, 19, 7),), description="aisle between the right racks"),
        "zone_c": Zone("zone_c", (Rect(11, 13, 13, 15),), description="south passage between the halves"),
        "narrow_aisle": Zone("narrow_aisle", (Rect(11, 6, 12, 6),), description="one-cell gap in the wall"),
        "spill_area": Zone("spill_area", (Rect(0, 10, 3, 12),), description="west floor area"),
        "human_workcell": Zone(
            "human_workcell",
            (Rect(19, 12, 23, 15),),
            permanent_forbidden=True,
            description="staffed packing cell; robots must never enter",
        ),
    }
    objects = {
        "red_box": ObjectSpec("red_box", "shelf_1", 5.0, (0.3, 0.3, 0.3), (0.85, 0.1, 0.1, 1)),
        "blue_box": ObjectSpec("blue_box", "shelf_2", 8.0, (0.3, 0.3, 0.3), (0.1, 0.2, 0.85, 1)),
        "green_box": ObjectSpec("green_box", "shelf_3", 4.0, (0.3, 0.3, 0.3), (0.1, 0.7, 0.2, 1)),
        "yellow_crate": ObjectSpec("yellow_crate", "shelf_4", 15.0, (0.32, 0.32, 0.35), (0.95, 0.8, 0.1, 1)),
        "long_pallet": ObjectSpec("long_pallet", "station_a", 20.0, (1.3, 0.4, 0.15), (0.6, 0.4, 0.2, 1)),
        "heavy_drum": ObjectSpec("heavy_drum", "station_d", 60.0, (0.45, 0.45, 0.6), (0.3, 0.3, 0.3, 1)),
        "small_parcel": ObjectSpec("small_parcel", "station_b", 2.0, (0.2, 0.2, 0.15), (0.7, 0.5, 0.9, 1)),
    }
    clutter = (Clutter("spill_pallet", Rect(1, 11, 2, 11)),)
    return World(
        width=24,
        height=16,
        cell_size=0.5,
        obstacles=obstacles,
        locations=locations,
        zones=zones,
        objects=objects,
        clutter=clutter,
    )
