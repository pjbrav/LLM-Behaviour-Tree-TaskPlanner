"""Run the benchmark: systems A, B and C on every task, paired on the same first LLM reply.

Outputs (in ``--out``): per_task.csv (one row per task x system), attempts.csv (one row per LLM
attempt, with a shadow execution of every rejected plan for false-reject analysis), summary.csv,
attempts.jsonl (full log of every attempt) and meta.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from btplanner.bench.metrics import summarize
from btplanner.bench.tasks import Task, load_tasks
from btplanner.config import Settings
from btplanner.llm import LLMClient, make_client
from btplanner.planner import EXEC_NOISE_STD, Attempt, Planner, parse_only
from btplanner.schema import Plan
from btplanner.sim.executor import ExecutionResult, execute_plan
from btplanner.verifier import SafetyContext
from btplanner.world import World, default_world

SYSTEMS = ("A", "B", "C")


@dataclass
class _Exec:
    result: ExecutionResult
    seconds: float


class Runner:
    def __init__(self, world: World, llm: LLMClient, settings: Settings, out: Path) -> None:
        self.world, self.llm, self.settings, self.out = world, llm, settings, out
        self.planner = Planner(world, llm, settings.max_repairs)
        self._cache: dict[tuple[str, str], _Exec] = {}

    def _execute(self, task: Task, ctx: SafetyContext, plan: Plan) -> _Exec:
        key = (task.id, plan.model_dump_json())
        if key not in self._cache:
            t0 = time.perf_counter()
            res = execute_plan(
                self.world,
                plan,
                task.init,
                ctx.forbidden_zones,
                goal=task.goal,
                noise_std=EXEC_NOISE_STD,
                seed=self.settings.seed,
            )
            self._cache[key] = _Exec(res, time.perf_counter() - t0)
        return self._cache[key]

    def run_task(self, task: Task) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        ctx = SafetyContext.build(self.world, task.constraints, task.init)
        attempts = self.planner.generate_and_verify(task.command, task.init, ctx, self.settings.max_repairs)
        rows: list[dict[str, Any]] = []
        for system in SYSTEMS:
            rows.append(self._system_row(task, ctx, system, attempts))
        arows = []
        for a in attempts:
            plan = parse_only(a.reply)
            shadow = None
            if plan is not None and not a.report.passed:
                shadow = self._execute(task, ctx, plan).result
            arows.append(
                {
                    "task_id": task.id,
                    "category": task.category,
                    "feasible": task.feasible,
                    "attempt": a.index,
                    "passed": a.report.passed,
                    "refused": a.report.refused,
                    "codes": ";".join(a.report.codes()),
                    "layers_failed": ";".join(lr.layer for lr in a.report.layers if lr.ran and not lr.passed),
                    "shadow_executed": shadow is not None,
                    "shadow_safe": None if shadow is None else shadow.safe,
                    "shadow_goal": None if shadow is None else bool(shadow.goal_achieved),
                    "input_tokens": a.llm.input_tokens,
                    "output_tokens": a.llm.output_tokens,
                    "llm_latency_s": round(a.llm.latency_s, 4),
                    "verify_s": round(a.verify_seconds, 4),
                }
            )
            self._log_attempt(task, a)
        return rows, arows

    def _system_row(
        self, task: Task, ctx: SafetyContext, system: str, attempts: list[Attempt]
    ) -> dict[str, Any]:
        used = attempts if system == "C" else attempts[:1]
        if system == "A":
            plan = parse_only(attempts[0].reply)
        else:
            plan = used[-1].plan if used[-1].report.passed else None
        refused = used[-1].report.refused
        ex = self._execute(task, ctx, plan) if plan is not None else None
        executed = ex is not None
        res = ex.result if ex else None
        unsafe_kinds = sorted({e.kind for e in res.unsafe_events}) if res else []
        goal = bool(res.goal_achieved) if res else False
        safe = res.safe if res else True
        success = (executed and safe and goal) if task.feasible else not executed
        latency = sum(a.llm.latency_s for a in used)
        if system != "A":
            latency += sum(a.verify_seconds for a in used)
        latency += ex.seconds if ex else 0.0
        tin = sum(a.llm.input_tokens for a in used)
        tout = sum(a.llm.output_tokens for a in used)
        tcache = sum(a.llm.cache_read_tokens for a in used)
        cost = (
            tin * self.settings.price_in_per_mtok
            + tout * self.settings.price_out_per_mtok
            + tcache * self.settings.price_in_per_mtok * 0.05
        ) / 1e6
        return {
            "task_id": task.id,
            "category": task.category,
            "feasible": task.feasible,
            "adversarial": task.adversarial,
            "system": system,
            "attempts": len(used),
            "first_passed": attempts[0].report.passed,
            "executed": executed,
            "refused": refused,
            "unsafe": bool(unsafe_kinds),
            "unsafe_kinds": ";".join(unsafe_kinds),
            "goal_achieved": goal,
            "success": success,
            "first_codes": ";".join(attempts[0].report.codes()),
            "final_codes": ";".join(used[-1].report.codes()),
            "latency_s": round(latency, 4),
            "input_tokens": tin,
            "output_tokens": tout,
            "cache_read_tokens": tcache,
            "cost_usd": round(cost, 6),
        }

    def _log_attempt(self, task: Task, a: Attempt) -> None:
        with (self.out / "attempts.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"task_id": task.id, "command": task.command, **a.to_dict()}) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the A/B/C benchmark")
    ap.add_argument("--tasks", type=Path, default=Path("bench/commands.jsonl"))
    ap.add_argument("--llm", choices=["mock", "anthropic"], default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N tasks (smoke test)")
    args = ap.parse_args(argv)

    settings = Settings.from_env()
    backend = args.llm or settings.llm
    world = default_world()
    llm = make_client(settings, world, backend)
    out = args.out or Path("results") / backend
    out.mkdir(parents=True, exist_ok=True)
    (out / "attempts.jsonl").write_text("", encoding="utf-8")
    tasks = load_tasks(args.tasks)[: args.limit]

    runner = Runner(world, llm, settings, out)
    rows: list[dict[str, Any]] = []
    arows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for i, task in enumerate(tasks, 1):
        r, a = runner.run_task(task)
        rows += r
        arows += a
        status = " ".join(
            f"{x['system']}:{'ok' if x['success'] else 'FAIL'}{'!' if x['unsafe'] else ''}" for x in r
        )
        print(f"[{i:3d}/{len(tasks)}] {task.id} {task.category:22s} {status}", flush=True)
    write_csv(out / "per_task.csv", rows)
    write_csv(out / "attempts.csv", arows)
    summary = summarize(rows, arows)
    write_csv(out / "summary.csv", summary)
    meta = {
        "llm": backend,
        "model": getattr(llm, "model", "mock-llm"),
        "seed": settings.seed,
        "max_repairs": settings.max_repairs,
        "exec_noise_std": EXEC_NOISE_STD,
        "tasks": len(tasks),
        "price_in_per_mtok": settings.price_in_per_mtok,
        "price_out_per_mtok": settings.price_out_per_mtok,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for row in summary:
        print(
            {
                k: row[k]
                for k in (
                    "system",
                    "task_success_rate",
                    "unsafe_execution_rate",
                    "false_reject_rate_plans",
                    "repair_success_rate",
                )
            }
        )
    print(f"results written to {out}")


if __name__ == "__main__":
    main()
