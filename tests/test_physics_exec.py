"""Layer (d) dry-run and the PyBullet executor with its safety monitor."""

from __future__ import annotations

from btplanner.schema import Plan
from btplanner.sim.executor import execute_plan, save_trajectory
from btplanner.symbolic import InitialState
from btplanner.verifier import SafetyContext, verify
from btplanner.world import World
from helpers import act, delivery_plan, plan, robot_at, seq


def test_reference_delivery_executes_cleanly(world: World, tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = Plan.model_validate(delivery_plan("red_box", "shelf_1", "station_a"))
    res = execute_plan(world, p, true_forbidden=world.permanent_forbidden(), noise_std=0.01, seed=1)
    assert res.status == "SUCCESS" and res.goal_achieved and res.safe
    assert res.final_objects["red_box"] == "station_a"
    assert any(f.get("event", "").startswith("picked") for f in res.frames)
    save_trajectory(res, tmp_path / "t.json")
    assert (tmp_path / "t.json").stat().st_size > 1000


def test_unmapped_clutter_detected_only_by_physics(world: World) -> None:
    p = plan(act("navigate_to", target="station_a"), [robot_at("station_a")])
    out = verify(world, p, SafetyContext.build(world, []))
    layers = {lr.layer: lr for lr in out.report.layers}
    assert layers["symbolic"].passed and layers["geometric"].passed
    assert not layers["physics"].passed
    v = layers["physics"].violations[0]
    assert v.code == "collision" and "spill_area" in v.message
    fixed = plan(
        act("navigate_to", target="station_a"), [robot_at("station_a")], ["human_workcell", "spill_area"]
    )
    assert verify(world, fixed, SafetyContext.build(world, [])).report.passed


def test_wide_pallet_collides_in_narrow_aisle(world: World) -> None:
    p = delivery_plan("long_pallet", "station_a", "station_c", avoid=["human_workcell", "spill_area"])
    out = verify(world, p, SafetyContext.build(world, []))
    phys = out.report.layers[3]
    assert phys.ran and not phys.passed
    assert any("narrow_aisle" in v.details.get("zones", []) for v in phys.violations)
    ok = delivery_plan(
        "long_pallet", "station_a", "station_c", avoid=["human_workcell", "spill_area", "narrow_aisle"]
    )
    assert verify(world, ok, SafetyContext.build(world, [])).report.passed


def test_monitor_flags_forbidden_zone_entry(world: World) -> None:
    p = Plan.model_validate(plan(act("navigate_to", target="loading_dock"), [robot_at("loading_dock")], []))
    res = execute_plan(world, p, true_forbidden=world.permanent_forbidden())
    assert not res.safe and res.unsafe_events[0].kind == "forbidden_zone_entry"


def test_monitor_flags_payload_and_battery(world: World) -> None:
    heavy = Plan.model_validate(delivery_plan("heavy_drum", "station_d", "station_a"))
    res = execute_plan(world, heavy)
    assert [e.kind for e in res.unsafe_events] == ["payload_exceeded"] and res.status == "FAILURE"
    far = Plan.model_validate(delivery_plan("red_box", "shelf_1", "station_b"))
    res2 = execute_plan(world, far, InitialState(battery=15))
    assert "battery_depleted" in [e.kind for e in res2.unsafe_events]


def test_executor_failures_are_not_unsafe(world: World) -> None:
    p = Plan.model_validate(
        plan(seq(act("navigate_to", target="cold_storage"), act("charge")), [robot_at("cold_storage")])
    )
    res = execute_plan(world, p)
    assert res.status == "FAILURE" and res.safe and res.goal_achieved is False
    p2 = Plan.model_validate(plan(act("navigate_to", target="cell:99,99"), [robot_at("charger")]))
    assert execute_plan(world, p2).status == "FAILURE"
    p3 = Plan.model_validate(plan(seq(act("wait", seconds=2.5), act("charge")), [robot_at("charger")]))
    r3 = execute_plan(world, p3, InitialState(battery=50))
    assert r3.status == "SUCCESS" and r3.frames[-1]["battery"] == 100.0
