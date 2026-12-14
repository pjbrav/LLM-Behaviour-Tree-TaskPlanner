from __future__ import annotations

from typing import Any


def act(name: str, **params: Any) -> dict[str, Any]:
    return {"type": "action", "name": name, "params": params}


def cond(name: str, **params: Any) -> dict[str, Any]:
    return {"type": "condition", "name": name, "params": params}


def seq(*children: dict[str, Any]) -> dict[str, Any]:
    return {"type": "sequence", "children": list(children)}


def sel(*children: dict[str, Any]) -> dict[str, Any]:
    return {"type": "selector", "children": list(children)}


def deco(kind: str, child: dict[str, Any], n: int | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"type": "decorator", "decorator": kind, "child": child}
    if n is not None:
        d["n"] = n
    return d


def plan(
    root: dict[str, Any], goal: list[dict[str, Any]] | None = None, avoid: list[str] | None = None
) -> dict[str, Any]:
    return {
        "goal": goal or [],
        "avoid_zones": avoid if avoid is not None else ["human_workcell"],
        "root": root,
    }


def obj_at(obj: str, loc: str) -> dict[str, Any]:
    return {"name": "object_at", "params": {"object": obj, "location": loc}}


def robot_at(loc: str) -> dict[str, Any]:
    return {"name": "robot_at", "params": {"location": loc}}


def deliver(obj: str, src: str, dest: str) -> list[dict[str, Any]]:
    return [
        act("navigate_to", target=src),
        act("pick", object=obj),
        act("navigate_to", target=dest),
        act("place", object=obj, location=dest),
    ]


def delivery_plan(obj: str, src: str, dest: str, avoid: list[str] | None = None) -> dict[str, Any]:
    return plan(seq(*deliver(obj, src, dest)), [obj_at(obj, dest)], avoid)
