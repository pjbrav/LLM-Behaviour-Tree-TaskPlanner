"""Layer (c): reachability (A*), forbidden zones and workspace limits."""

from __future__ import annotations

from btplanner.symbolic import SymResult
from btplanner.verifier.base import Violation
from btplanner.verifier.symbolic_layer import GEOMETRIC_FAILURE_KINDS
from btplanner.world import World


def check_geometric(world: World, result: SymResult, forbidden_zones: list[str]) -> list[Violation]:
    out: list[Violation] = []
    forbidden = {z: world.zones[z].cells() for z in forbidden_zones if z in world.zones}
    for e in result.events:
        if e.kind not in GEOMETRIC_FAILURE_KINDS:
            continue
        raw_cell = e.details.get("cell")
        target_cell_ev = (int(raw_cell[0]), int(raw_cell[1])) if raw_cell else None
        in_zones = [z for z, cells in forbidden.items() if target_cell_ev in cells]
        if e.kind == "unreachable" and in_zones:
            # More useful to the LLM than "unreachable": the target itself is off-limits.
            out.append(
                Violation(
                    layer="geometric",
                    code="target_in_forbidden_zone",
                    message=f"target {e.details.get('target')} is inside forbidden zone(s) {in_zones}",
                    node_path=e.node_path,
                    details={**e.details, "zones": in_zones},
                )
            )
        else:
            out.append(
                Violation(
                    layer="geometric",
                    code=e.kind,
                    message=e.message,
                    node_path=e.node_path,
                    details=e.details,
                )
            )
    for seg in result.segments:
        target_cell = seg.path[-1]
        target_zones = [z for z, cells in forbidden.items() if target_cell in cells]
        if target_zones:
            out.append(
                Violation(
                    layer="geometric",
                    code="target_in_forbidden_zone",
                    message=f"navigate_to({seg.target}) ends inside forbidden zone(s) {target_zones}",
                    node_path=seg.node_path,
                    details={"target": seg.target, "zones": target_zones},
                )
            )
            continue
        crossed: dict[str, list[int]] = {}
        for c in seg.path[1:-1]:
            for z, cells in forbidden.items():
                if c in cells and z not in crossed:
                    crossed[z] = list(c)
        for z, cell in crossed.items():
            out.append(
                Violation(
                    layer="geometric",
                    code="path_crosses_forbidden_zone",
                    message=f"the route of navigate_to({seg.target}) enters forbidden zone '{z}' at {cell}; "
                    f"add '{z}' to avoid_zones",
                    node_path=seg.node_path,
                    details={"zone": z, "cell": cell, "target": seg.target},
                )
            )
    return out
