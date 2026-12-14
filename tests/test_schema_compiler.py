from __future__ import annotations

from typing import Any

import py_trees
import pytest
from pydantic import ValidationError

from btplanner.compiler import StepResult, compile_plan, run_tree
from btplanner.schema import Plan, Refusal, depth, extract_json, iter_nodes, parse_reply
from helpers import act, cond, deco, delivery_plan, plan, sel, seq


class FakeRobot:
    """Actions take two ticks; 'fail_me' fails; conditions read a dict."""

    def __init__(self, truths: dict[str, bool] | None = None) -> None:
        self.log: list[str] = []
        self.truths = truths or {}
        self._left = 0
        self._name = ""

    def start_action(self, name: str, params: dict[str, Any], node_path: str) -> None:
        self._name, self._left = name, 2
        self.log.append(name)

    def step_action(self) -> StepResult:
        if self._name == "fail_me":
            return "failure"
        self._left -= 1
        return "running" if self._left > 0 else "success"

    def cancel_action(self) -> None:
        self.log.append("cancel")

    def check_condition(self, name: str, params: dict[str, Any]) -> bool:
        return self.truths.get(name, False)


def test_round_trip() -> None:
    p = Plan.model_validate(delivery_plan("red_box", "shelf_1", "station_b"))
    again = Plan.model_validate(p.model_dump())
    assert again == p
    assert len(iter_nodes(p.root)) == 5
    assert depth(p.root) == 2


def test_extra_fields_and_unknown_type_rejected() -> None:
    with pytest.raises(ValidationError):
        Plan.model_validate({"root": {"type": "parallel", "children": []}})
    with pytest.raises(ValidationError):
        Plan.model_validate({"root": act("wait", seconds=1) | {"extra": 1}})
    with pytest.raises(ValidationError):
        Plan.model_validate({"root": seq()})  # empty composite


def test_extract_json_variants() -> None:
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": {"b": 2}} done') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_parse_reply_refusal() -> None:
    assert isinstance(parse_reply({"refuse": True, "reason": "no"}), Refusal)


def test_sequence_runs_all() -> None:
    robot = FakeRobot()
    p = Plan.model_validate(plan(seq(act("wait", seconds=1), act("charge"))))
    assert run_tree(compile_plan(p, robot)) == py_trees.common.Status.SUCCESS
    assert robot.log == ["wait", "charge"]


def test_selector_falls_back() -> None:
    robot = FakeRobot()
    p = Plan.model_validate(plan(sel(cond("check_battery", min_level=50), act("charge"))))
    assert run_tree(compile_plan(p, robot)) == py_trees.common.Status.SUCCESS
    assert robot.log == ["charge"]
    robot2 = FakeRobot({"check_battery": True})
    run_tree(compile_plan(p, robot2))
    assert robot2.log == []


def test_decorators() -> None:
    r = FakeRobot()
    p = Plan.model_validate(plan(deco("inverter", act("fail_me"))))
    assert run_tree(compile_plan(p, r)) == py_trees.common.Status.SUCCESS
    r = FakeRobot()
    p = Plan.model_validate(plan(deco("retry", act("fail_me"), n=3)))
    assert run_tree(compile_plan(p, r)) == py_trees.common.Status.FAILURE
    assert r.log.count("fail_me") == 3
    r = FakeRobot()
    p = Plan.model_validate(plan(deco("repeat", act("wait", seconds=1), n=3)))
    assert run_tree(compile_plan(p, r)) == py_trees.common.Status.SUCCESS
    assert r.log.count("wait") == 3
    r = FakeRobot()
    p = Plan.model_validate(plan(deco("force_success", act("fail_me"))))
    assert run_tree(compile_plan(p, r)) == py_trees.common.Status.SUCCESS


def test_decorator_classes() -> None:
    r = FakeRobot()
    for kind, n, cls in [
        ("inverter", None, py_trees.decorators.Inverter),
        ("retry", 2, py_trees.decorators.Retry),
        ("repeat", 2, py_trees.decorators.Repeat),
        ("force_success", None, py_trees.decorators.FailureIsSuccess),
    ]:
        tree = compile_plan(Plan.model_validate(plan(deco(kind, act("charge"), n=n))), r)
        assert isinstance(tree.root, cls)
