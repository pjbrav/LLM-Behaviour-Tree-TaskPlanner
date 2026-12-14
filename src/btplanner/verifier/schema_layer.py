"""Layer (a): JSON, schema and vocabulary/grounding checks."""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from btplanner.schema import (
    ActionNode,
    ConditionNode,
    DecoratorNode,
    Plan,
    Refusal,
    depth,
    extract_json,
    iter_nodes,
    parse_reply,
)
from btplanner.verifier.base import Violation
from btplanner.vocabulary import (
    ACTIONS,
    CONDITIONS,
    GOAL_PREDICATES,
    MAX_DECORATOR_N,
    MAX_WAIT_SECONDS,
    LeafSpec,
)
from btplanner.world import World

MAX_NODES = 120
MAX_DEPTH = 10


def _v(code: str, message: str, path: str = "root", **details: Any) -> Violation:
    return Violation(layer="schema", code=code, message=message, node_path=path, details=details)


def parse_and_check(world: World, raw: str | dict[str, Any]) -> tuple[Plan | Refusal | None, list[Violation]]:
    """Parse a raw LLM reply (text or decoded JSON) and check it against the schema and vocabulary.

    Returns the parsed object (None if it could not be parsed) and the list of violations."""
    if isinstance(raw, str):
        try:
            data = extract_json(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            return None, [_v("invalid_json", f"reply is not valid JSON: {exc}")]
    else:
        data = raw
    try:
        parsed = parse_reply(data)
    except ValidationError as exc:
        out = []
        for err in exc.errors()[:10]:
            loc = "/".join(str(p) for p in err["loc"])
            out.append(
                _v("schema_error", f"{loc}: {err['msg']}", loc or "root", input=str(err.get("input"))[:80])
            )
        return None, out
    if isinstance(parsed, Refusal):
        return parsed, []
    return parsed, check_vocabulary(world, parsed)


def _check_params(world: World, spec: LeafSpec, params: dict[str, Any], path: str) -> list[Violation]:
    out: list[Violation] = []
    for extra in set(params) - set(spec.params):
        out.append(_v("unknown_param", f"{spec.name} has no parameter '{extra}'", path, param=extra))
    for pname, pspec in spec.params.items():
        if pname not in params:
            out.append(_v("missing_param", f"{spec.name} requires parameter '{pname}'", path, param=pname))
            continue
        val = params[pname]
        if pspec.kind == "object":
            if not isinstance(val, str) or val not in world.objects:
                out.append(_v("unknown_object", f"'{val}' is not a known object", path, value=val))
        elif pspec.kind == "location":
            ok_name = isinstance(val, str) and val in world.locations
            ok_cell = (
                spec.name == "navigate_to"
                and isinstance(val, str)
                and world.resolve_target(val) is not None
                and val.startswith("cell:")
            )
            if not (ok_name or ok_cell):
                out.append(_v("unknown_location", f"'{val}' is not a known location", path, value=val))
        elif pspec.kind == "seconds":
            if not isinstance(val, int | float) or isinstance(val, bool) or not 0 < val <= MAX_WAIT_SECONDS:
                out.append(
                    _v("bad_param_value", f"seconds must be in (0, {MAX_WAIT_SECONDS}]", path, value=val)
                )
        elif pspec.kind == "level" and (
            not isinstance(val, int | float) or isinstance(val, bool) or not 0 <= val <= 100
        ):
            out.append(_v("bad_param_value", "level must be a number in [0, 100]", path, value=val))
    return out


def check_vocabulary(world: World, plan: Plan) -> list[Violation]:
    out: list[Violation] = []
    nodes = iter_nodes(plan.root)
    if len(nodes) > MAX_NODES:
        out.append(_v("tree_too_large", f"{len(nodes)} nodes > limit {MAX_NODES}", count=len(nodes)))
    if depth(plan.root) > MAX_DEPTH:
        out.append(_v("tree_too_deep", f"depth {depth(plan.root)} > limit {MAX_DEPTH}"))
    for path, node in nodes:
        if isinstance(node, ActionNode):
            if node.name not in ACTIONS:
                hint = " (it is a condition)" if node.name in CONDITIONS else ""
                out.append(
                    _v(
                        "unknown_action",
                        f"'{node.name}' is not in the action vocabulary{hint}",
                        path,
                        allowed=sorted(ACTIONS),
                    )
                )
            else:
                out.extend(_check_params(world, ACTIONS[node.name], node.params, path))
        elif isinstance(node, ConditionNode):
            if node.name not in CONDITIONS:
                out.append(
                    _v(
                        "unknown_condition",
                        f"'{node.name}' is not a known condition",
                        path,
                        allowed=sorted(CONDITIONS),
                    )
                )
            else:
                out.extend(_check_params(world, CONDITIONS[node.name], node.params, path))
        elif isinstance(node, DecoratorNode):
            needs_n = node.decorator in ("retry", "repeat")
            if needs_n and (node.n is None or not 1 <= node.n <= MAX_DECORATOR_N):
                out.append(
                    _v("bad_decorator", f"{node.decorator} needs n in 1..{MAX_DECORATOR_N}", path, n=node.n)
                )
            if not needs_n and node.n is not None:
                out.append(_v("bad_decorator", f"{node.decorator} takes no n", path, n=node.n))
    for i, pred in enumerate(plan.goal):
        if pred.name not in GOAL_PREDICATES:
            out.append(_v("bad_goal", f"goal predicate '{pred.name}' not allowed", f"goal/{i}"))
        else:
            out.extend(_check_params(world, CONDITIONS[pred.name], pred.params, f"goal/{i}"))
    for z in plan.avoid_zones:
        if z not in world.zones:
            out.append(_v("unknown_zone", f"avoid_zones names unknown zone '{z}'", "avoid_zones", zone=z))
    return out
