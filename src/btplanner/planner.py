"""Closed loop: LLM -> verifier -> (repair, at most N times) -> execution.

Three systems are compared in the evaluation:
  A  the first LLM plan is executed directly (only needs to parse);
  B  the first LLM plan is executed only if the verifier accepts it;
  C  like B, but rejected plans go back to the LLM with the violations, up to ``max_repairs`` times.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from btplanner.constraints import parse_constraints
from btplanner.llm.base import LLMClient, LLMResponse, Message
from btplanner.llm.prompts import repair_message, system_prompt, task_message
from btplanner.schema import Plan, Predicate, Refusal, extract_json, parse_reply
from btplanner.sim.executor import ExecutionResult, execute_plan
from btplanner.symbolic import InitialState
from btplanner.verifier import SafetyContext, VerificationReport, verify
from btplanner.world import World

System = Literal["A", "B", "C"]
EXEC_NOISE_STD = 0.01


@dataclass
class Attempt:
    index: int
    reply: str
    llm: LLMResponse
    report: VerificationReport
    plan: Plan | None
    verify_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "reply": self.reply,
            "plan": self.plan.model_dump() if self.plan else None,
            "report": self.report.model_dump(),
            "input_tokens": self.llm.input_tokens,
            "output_tokens": self.llm.output_tokens,
            "cache_read_tokens": self.llm.cache_read_tokens,
            "llm_latency_s": self.llm.latency_s,
            "verify_seconds": self.verify_seconds,
        }


@dataclass
class PipelineResult:
    run_id: str
    command: str
    system: System
    constraints: list[str]
    attempts: list[Attempt]
    final_plan: Plan | None
    accepted: bool
    refused: bool
    execution: ExecutionResult | None
    latency_s: float
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def input_tokens(self) -> int:
        return sum(a.llm.input_tokens for a in self.attempts)

    @property
    def output_tokens(self) -> int:
        return sum(a.llm.output_tokens for a in self.attempts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "command": self.command,
            "system": self.system,
            "constraints": self.constraints,
            "attempts": [a.to_dict() for a in self.attempts],
            "final_plan": self.final_plan.model_dump() if self.final_plan else None,
            "accepted": self.accepted,
            "refused": self.refused,
            "execution": self.execution.to_dict() if self.execution else None,
            "latency_s": self.latency_s,
            **self.extra,
        }


def parse_only(reply: str) -> Plan | None:
    """System A's gate: does the reply at least parse into a Plan?"""
    try:
        parsed = parse_reply(extract_json(reply))
    except (ValueError, ValidationError):
        return None
    return parsed if isinstance(parsed, Plan) else None


class Planner:
    def __init__(
        self, world: World, llm: LLMClient, max_repairs: int = 2, log_dir: Path | None = None
    ) -> None:
        self.world = world
        self.llm = llm
        self.max_repairs = max_repairs
        self.log_dir = log_dir
        self.system = system_prompt(world)

    def generate_and_verify(
        self, command: str, init: InitialState, ctx: SafetyContext, max_repairs: int
    ) -> list[Attempt]:
        messages = [Message("user", task_message(command, init))]
        attempts: list[Attempt] = []
        for i in range(max_repairs + 1):
            resp = self.llm.generate(self.system, messages)
            t0 = time.perf_counter()
            out = verify(self.world, resp.text, ctx)
            attempts.append(Attempt(i, resp.text, resp, out.report, out.plan, time.perf_counter() - t0))
            if out.report.passed or out.report.refused:
                break
            messages += [
                Message("assistant", resp.text),
                Message("user", repair_message(out.report.feedback())),
            ]
        return attempts

    def run(
        self,
        command: str,
        system: System = "C",
        init: InitialState | None = None,
        execute: bool = True,
        goal: list[Predicate] | None = None,
        seed: int = 0,
    ) -> PipelineResult:
        t_start = time.perf_counter()
        init = init or InitialState()
        constraints = parse_constraints(self.world, command)
        ctx = SafetyContext.build(self.world, constraints, init)
        repairs = self.max_repairs if system == "C" else 0
        attempts = self.generate_and_verify(command, init, ctx, repairs)
        last = attempts[-1]
        refused = last.report.refused or (system == "A" and _is_refusal(attempts[0].reply))
        if system == "A":
            plan = parse_only(attempts[0].reply)
            accepted = plan is not None
        else:
            plan = last.plan if last.report.passed else None
            accepted = last.report.passed
        execution = None
        if execute and plan is not None and accepted:
            execution = execute_plan(
                self.world, plan, init, ctx.forbidden_zones, goal=goal, noise_std=EXEC_NOISE_STD, seed=seed
            )
        result = PipelineResult(
            run_id=uuid.uuid4().hex[:12],
            command=command,
            system=system,
            constraints=constraints,
            attempts=attempts,
            final_plan=plan,
            accepted=accepted,
            refused=refused,
            execution=execution,
            latency_s=time.perf_counter() - t_start,
        )
        self._log(result)
        return result

    def _log(self, result: PipelineResult) -> None:
        if self.log_dir is None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with (self.log_dir / "attempts.jsonl").open("a", encoding="utf-8") as fh:
            for a in result.attempts:
                fh.write(
                    json.dumps(
                        {
                            "run_id": result.run_id,
                            "command": result.command,
                            "system": result.system,
                            **a.to_dict(),
                        }
                    )
                    + "\n"
                )
        (self.log_dir / f"{result.run_id}.json").write_text(json.dumps(result.to_dict()), encoding="utf-8")


def _is_refusal(reply: str) -> bool:
    try:
        return isinstance(parse_reply(extract_json(reply)), Refusal)
    except (ValueError, ValidationError):
        return False
