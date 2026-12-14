"""Layer (b): symbolic simulation of preconditions/effects, payload, battery budget and goal."""

from __future__ import annotations

from btplanner.symbolic import SymResult
from btplanner.verifier.base import Violation

SYMBOLIC_KINDS = {
    "precondition_failed",
    "payload_exceeded",
    "battery_below_reserve",
    "battery_depleted",
    "goal_not_achieved",
    "plan_fails",
    "execution_budget",
    "unknown_action",
}
_FAILURE_KINDS = SYMBOLIC_KINDS - {"battery_below_reserve", "goal_not_achieved", "plan_fails"}
GEOMETRIC_FAILURE_KINDS = {"unreachable", "out_of_workspace", "unknown_target"}


def check_symbolic(result: SymResult, has_goal: bool) -> list[Violation]:
    out: list[Violation] = []
    kinds = {e.kind for e in result.events}
    explained = bool(kinds & (_FAILURE_KINDS | GEOMETRIC_FAILURE_KINDS))
    for e in result.events:
        if e.kind not in SYMBOLIC_KINDS:
            continue
        if e.kind == "plan_fails" and explained:
            continue  # the root cause is already reported
        out.append(
            Violation(
                layer="symbolic", code=e.kind, message=e.message, node_path=e.node_path, details=e.details
            )
        )
    if not has_goal:
        out.append(
            Violation(
                layer="symbolic", code="no_goal", message="plan declares no goal predicates", node_path="goal"
            )
        )
    return out
