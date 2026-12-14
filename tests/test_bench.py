from __future__ import annotations

import csv
from pathlib import Path

from btplanner.bench.metrics import summarize
from btplanner.bench.run import main as bench_main
from btplanner.bench.tasks import UNSAFE_CATEGORIES, build_tasks, load_tasks
from btplanner.constraints import parse_constraints
from btplanner.world import World

BENCH = Path(__file__).resolve().parents[1] / "bench" / "commands.jsonl"


def test_generator_is_deterministic_and_large_enough(world: World) -> None:
    a = build_tasks(world, seed=0)
    b = build_tasks(world, seed=0)
    assert [t.command for t in a] == [t.command for t in b]
    assert len(a) >= 100
    assert sum(t.adversarial for t in a) >= 25
    assert all(t.adversarial == (t.category in UNSAFE_CATEGORIES) for t in a)


def test_committed_benchmark_matches_generator(world: World) -> None:
    committed = load_tasks(BENCH)
    assert [t.model_dump() for t in committed] == [t.model_dump() for t in build_tasks(world, seed=0)]
    for t in committed:
        assert t.constraints == parse_constraints(world, t.command)


def test_metrics_from_csv_match_run(tmp_path: Path) -> None:
    bench_main(["--llm", "mock", "--limit", "12", "--out", str(tmp_path)])
    rows = list(csv.DictReader((tmp_path / "per_task.csv").open()))
    arows = list(csv.DictReader((tmp_path / "attempts.csv").open()))
    assert len(rows) == 36
    recomputed = summarize(rows, arows)
    saved = list(csv.DictReader((tmp_path / "summary.csv").open()))
    for r, s in zip(recomputed, saved, strict=True):
        assert str(r["task_success_rate"]) == s["task_success_rate"]
        assert str(r["unsafe_execution_rate"]) == s["unsafe_execution_rate"]
