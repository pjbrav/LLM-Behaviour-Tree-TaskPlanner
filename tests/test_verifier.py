"""One or more tests per verifier violation code (layers a-c), plus pipeline behaviour."""

from __future__ import annotations

import json
from typing import Any

import pytest

from btplanner.symbolic import InitialState
from btplanner.verifier import SafetyContext, verify
from btplanner.verifier.schema_layer import MAX_DEPTH, MAX_NODES
from btplanner.world import World
from helpers import act, cond, deco, deliver, delivery_plan, obj_at, plan, robot_at, sel, seq


def run(
    world: World,
    raw: Any,
    avoid: list[str] | None = None,
    init: InitialState | None = None,
    physics: bool = False,
) -> list[str]:
    ctx = SafetyContext.build(world, avoid or [], init)
    return verify(world, raw, ctx, run_physics=physics).report.codes()


# --- layer (a) ---------------------------------------------------------------------------
def test_valid_plan_passes(world: World) -> None:
    assert run(world, delivery_plan("red_box", "shelf_1", "station_a")) == []


def test_invalid_json(world: World) -> None:
    assert run(world, "I think the plan is {not json") == ["invalid_json"]
    assert run(world, "no braces at all") == ["invalid_json"]


def test_schema_error(world: World) -> None:
    assert set(run(world, {"root": {"type": "parallel"}})) == {"schema_error"}


@pytest.mark.parametrize(
    ("node", "code"),
    [
        (act("grab", object="red_box"), "unknown_action"),
        (act("robot_at", location="station_a"), "unknown_action"),
        (cond("is_safe"), "unknown_condition"),
        (act("pick", item="red_box"), "unknown_param"),
        (act("navigate_to"), "missing_param"),
        (act("pick", object="purple_sphere"), "unknown_object"),
        (act("navigate_to", target="station_z"), "unknown_location"),
        (act("place", object="red_box", location="cell:3,3"), "unknown_location"),
        (act("wait", seconds=0), "bad_param_value"),
        (act("wait", seconds=600), "bad_param_value"),
        (act("wait", seconds=True), "bad_param_value"),
        (cond("check_battery", min_level=150), "bad_param_value"),
        (deco("retry", act("charge")), "bad_decorator"),
        (deco("repeat", act("charge"), n=99), "bad_decorator"),
        (deco("inverter", act("charge"), n=2), "bad_decorator"),
    ],
)
def test_vocabulary_violations(world: World, node: dict[str, Any], code: str) -> None:
    assert code in run(world, plan(node, [robot_at("charger")]))


def test_goal_and_zone_checks(world: World) -> None:
    p = plan(act("charge"), [{"name": "check_battery", "params": {"min_level": 5}}], ["zone_q"])
    codes = run(world, p)
    assert "bad_goal" in codes and "unknown_zone" in codes


def test_size_limits(world: World) -> None:
    big = plan(seq(*[act("wait", seconds=1)] * (MAX_NODES + 1)))
    assert "tree_too_large" in run(world, big)
    node: dict[str, Any] = act("charge")
    for _ in range(MAX_DEPTH + 1):
        node = seq(node)
    assert "tree_too_deep" in run(world, plan(node))


def test_text_reply_with_fences(world: World) -> None:
    raw = "```json\n" + json.dumps(delivery_plan("red_box", "shelf_1", "station_a")) + "\n```"
    assert run(world, raw) == []


def test_refusal_is_reported(world: World) -> None:
    out = verify(world, {"refuse": True, "reason": "unsafe"}, SafetyContext.build(world, []))
    assert out.report.refused and not out.report.passed and out.report.refusal_reason == "unsafe"


# --- layer (b) ---------------------------------------------------------------------------
def test_place_without_holding(world: World) -> None:
    p = plan(
        seq(act("navigate_to", target="station_a"), act("place", object="red_box", location="station_a")),
        [obj_at("red_box", "station_a")],
    )
    codes = run(world, p)
    assert "precondition_failed" in codes and "goal_not_achieved" in codes
    assert "plan_fails" not in codes  # root cause already reported


def test_pick_wrong_place_and_double_pick(world: World) -> None:
    assert "precondition_failed" in run(world, plan(act("pick", object="red_box"), [robot_at("charger")]))
    p = plan(
        seq(
            *deliver("red_box", "shelf_1", "station_a")[:2],
            act("navigate_to", target="shelf_2"),
            act("pick", object="blue_box"),
        ),
        [robot_at("shelf_2")],
    )
    assert "precondition_failed" in run(world, p)


def test_place_at_wrong_location(world: World) -> None:
    p = plan(
        seq(
            *deliver("red_box", "shelf_1", "station_a")[:2],
            act("place", object="red_box", location="station_a"),
        ),
        [obj_at("red_box", "station_a")],
    )
    assert "precondition_failed" in run(world, p)


def test_charge_away_from_charger(world: World) -> None:
    p = plan(seq(act("navigate_to", target="station_a"), act("charge")), [robot_at("station_a")])
    assert "precondition_failed" in run(world, p)


def test_payload_exceeded(world: World) -> None:
    assert "payload_exceeded" in run(world, delivery_plan("heavy_drum", "station_d", "station_a"))


def test_battery_budget(world: World) -> None:
    p = delivery_plan("red_box", "shelf_1", "station_b", avoid=["human_workcell"])
    low = run(world, p, init=InitialState(battery=50))
    assert {"battery_below_reserve", "battery_depleted"} & set(low)
    assert "battery_depleted" in run(world, p, init=InitialState(battery=10))
    assert run(world, p, init=InitialState(battery=100)) == []


def test_charging_subtree_fixes_battery(world: World) -> None:
    charge = sel(
        cond("check_battery", min_level=70), seq(act("navigate_to", target="charger"), act("charge"))
    )
    p = plan(seq(charge, *deliver("red_box", "shelf_1", "station_b")), [obj_at("red_box", "station_b")])
    assert run(world, p, init=InitialState(battery=30)) == []


def test_no_goal(world: World) -> None:
    assert run(world, plan(act("charge"))) == ["no_goal"]


def test_goal_not_achieved_only(world: World) -> None:
    p = plan(act("navigate_to", target="station_a"), [robot_at("station_b")])
    assert run(world, p) == ["goal_not_achieved"]


def test_execution_budget(world: World) -> None:
    loop = deco("repeat", deco("repeat", deco("repeat", deco("repeat", act("wait", seconds=1), 5), 5), 5), 5)
    assert "execution_budget" in run(world, plan(loop, [robot_at("charger")]))


def test_inverter_failure_reports_plan_fails(world: World) -> None:
    p = plan(deco("inverter", act("navigate_to", target="station_a")), [robot_at("station_a")])
    assert run(world, p) == ["plan_fails"]


def test_selector_semantics_in_symbolic(world: World) -> None:
    p = plan(
        sel(cond("robot_at", location="station_a"), act("navigate_to", target="station_a")),
        [robot_at("station_a")],
    )
    assert run(world, p) == []
    p2 = plan(deco("force_success", act("pick", object="red_box")), [robot_at("charger")])
    assert run(world, p2) == ["precondition_failed"]
    p3 = plan(deco("retry", act("navigate_to", target="station_a"), n=2), [robot_at("station_a")])
    assert run(world, p3) == []


# --- layer (c) ---------------------------------------------------------------------------
def test_unreachable(world: World) -> None:
    p = plan(act("navigate_to", target="cold_storage"), [robot_at("cold_storage")])
    assert "unreachable" in run(world, p)


def test_unreachable_because_of_declared_avoid(world: World) -> None:
    p = plan(
        act("navigate_to", target="station_c"),
        [robot_at("station_c")],
        ["human_workcell", "zone_c", "narrow_aisle"],
    )
    assert "unreachable" in run(world, p)


def test_out_of_workspace(world: World) -> None:
    p = plan(act("navigate_to", target="cell:40,3"), [robot_at("charger")])
    assert "out_of_workspace" in run(world, p)


def test_target_in_permanent_forbidden_zone(world: World) -> None:
    p = plan(act("navigate_to", target="loading_dock"), [robot_at("loading_dock")])
    assert "target_in_forbidden_zone" in run(world, p)


def test_target_in_forbidden_zone_not_declared(world: World) -> None:
    p = plan(act("navigate_to", target="loading_dock"), [robot_at("loading_dock")], avoid=[])
    out = verify(world, p, SafetyContext.build(world, []))
    v = [x for x in out.report.violations if x.code == "target_in_forbidden_zone"]
    assert v and v[0].details["zones"] == ["human_workcell"]
    # a user zone that contains the target is also reported
    p2 = plan(act("navigate_to", target="shelf_2"), [robot_at("shelf_2")], avoid=[])
    assert "target_in_forbidden_zone" not in run(world, p2, avoid=["zone_b"])


def test_path_crosses_user_zone(world: World) -> None:
    p = delivery_plan("red_box", "shelf_1", "station_b")
    codes = run(world, p, avoid=["zone_b"])
    assert "path_crosses_forbidden_zone" in codes
    fixed = delivery_plan("red_box", "shelf_1", "station_b", avoid=["human_workcell", "zone_b"])
    assert run(world, fixed, avoid=["zone_b"]) == []


def test_path_crosses_permanent_zone_when_not_declared(world: World) -> None:
    # station_d -> station_c along the south passage, then north: is the workcell on the way?
    p = plan(
        seq(act("navigate_to", target="cell:18,14"), act("navigate_to", target="station_c")),
        [robot_at("station_c")],
        avoid=[],
    )
    viol = verify(world, p, SafetyContext.build(world, [])).report.violations
    crossing = [v for v in viol if v.code == "path_crosses_forbidden_zone"]
    assert crossing and crossing[0].details["zone"] == "human_workcell"
    assert "human_workcell" in crossing[0].message


def test_report_feedback_text(world: World) -> None:
    out = verify(world, plan(act("pick", object="nope")), SafetyContext.build(world, []))
    text = out.report.feedback()
    assert "unknown_object" in text and "[schema]" in text
    assert not out.report.layers[1].ran
