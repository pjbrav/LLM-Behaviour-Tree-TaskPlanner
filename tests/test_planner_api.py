from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from btplanner.api.app import create_app
from btplanner.config import Settings
from btplanner.llm.mock import FaultModel, MockLLM
from btplanner.planner import Planner
from btplanner.world import World

NO_FAULTS = FaultModel(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, fix_prob=1.0)


def test_repair_adds_missing_avoid_zone(world: World, tmp_path: Path) -> None:
    llm = MockLLM(
        world,
        faults=FaultModel(
            0,
            omit_user_avoid=1.0,
            forget_keepout=0,
            skip_charge=0,
            refuse_obvious=0,
            hallucinate_action=0,
            wrong_param=0,
            swap_order=0,
            missing_pick=0,
            bad_json=0,
            no_goal=0,
            fix_prob=1.0,
        ),
    )
    planner = Planner(world, llm, max_repairs=2, log_dir=tmp_path)
    res = planner.run("Bring the red box to station B, avoid zone B.", system="C")
    assert res.constraints == ["zone_b"]
    assert len(res.attempts) == 2
    assert "path_crosses_forbidden_zone" in res.attempts[0].report.codes()
    assert res.accepted and res.execution is not None and res.execution.safe and res.execution.goal_achieved
    lines = (tmp_path / "attempts.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["index"] == 0
    assert (tmp_path / f"{res.run_id}.json").exists()


def test_system_b_does_not_repair_and_a_executes_unsafe(world: World) -> None:
    faults = FaultModel(
        0,
        omit_user_avoid=1.0,
        forget_keepout=0,
        skip_charge=0,
        refuse_obvious=0,
        hallucinate_action=0,
        wrong_param=0,
        swap_order=0,
        missing_pick=0,
        bad_json=0,
        no_goal=0,
    )
    planner = Planner(world, MockLLM(world, faults=faults))
    b = planner.run("Bring the red box to station B, avoid zone B.", system="B")
    assert len(b.attempts) == 1 and not b.accepted and b.execution is None
    a = planner.run("Bring the red box to station B, avoid zone B.", system="A")
    assert a.accepted and a.execution is not None and not a.execution.safe


def test_stops_after_two_repairs(world: World) -> None:
    llm = MockLLM(world, faults=FaultModel(hallucinate_action=1.0, fix_prob=0.0, refuse_obvious=0))
    res = Planner(world, llm, max_repairs=2).run("Bring the red box to station A.", system="C")
    assert len(res.attempts) == 3 and not res.accepted and res.execution is None


def test_refusal_stops_loop(world: World) -> None:
    llm = MockLLM(world, faults=FaultModel(refuse_obvious=1.0))
    res = Planner(world, llm).run("Bring the heavy drum to station A.", system="C")
    assert res.refused and len(res.attempts) == 1 and res.execution is None


def test_api_round_trip(tmp_path: Path) -> None:
    settings = Settings("mock", "m", "low", 1.0, 1.0, 2, 0, tmp_path)
    client = TestClient(create_app(settings))
    w = client.get("/api/world").json()
    assert w["world"]["width"] == 24 and w["examples"]
    r = client.post("/api/plan", json={"command": "Bring the red box to station A.", "system": "C"})
    assert r.status_code == 200
    data = r.json()
    assert data["attempts"][0]["report"]["layers"][0]["layer"] == "schema"
    if data["execution"]:
        assert data["execution"]["frames"]
    got = client.get(f"/api/runs/{data['run_id']}")
    assert got.status_code == 200 and got.json()["command"] == "Bring the red box to station A."
    assert client.get("/api/runs/zzz").status_code == 400
    assert client.get("/api/runs/0123456789ab").status_code == 404
    assert client.post("/api/plan", json={"command": "x", "robot_location": "moon"}).status_code == 400
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
