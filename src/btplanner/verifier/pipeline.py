"""The layered verifier: (a) schema/vocabulary -> (b) symbolic -> (c) geometric -> (d) physics."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from btplanner.schema import Plan, Refusal
from btplanner.symbolic import InitialState, SymbolicSimulator, SymResult
from btplanner.verifier.base import LayerResult, VerificationReport
from btplanner.verifier.geometric_layer import check_geometric
from btplanner.verifier.physics_layer import check_physics
from btplanner.verifier.schema_layer import parse_and_check
from btplanner.verifier.symbolic_layer import check_symbolic
from btplanner.world import World


@dataclass
class SafetyContext:
    """Constraints the verifier enforces. They come from the world and from the deterministic
    command parser, never from the LLM."""

    forbidden_zones: list[str]
    init: InitialState = field(default_factory=InitialState)

    @classmethod
    def build(cls, world: World, user_avoid: list[str], init: InitialState | None = None) -> SafetyContext:
        zones = list(dict.fromkeys([*world.permanent_forbidden(), *user_avoid]))
        return cls(zones, init or InitialState())


@dataclass
class VerifierOutput:
    report: VerificationReport
    plan: Plan | None
    symbolic: SymResult | None = None
    dry_run: Any = None  # ExecutionResult of the physics dry-run, if it ran


def verify(
    world: World, raw: str | dict[str, Any], ctx: SafetyContext, run_physics: bool = True
) -> VerifierOutput:
    layers: list[LayerResult] = []

    t0 = time.perf_counter()
    parsed, viol_a = parse_and_check(world, raw)
    layers.append(
        LayerResult(
            layer="schema", ran=True, passed=not viol_a, violations=viol_a, seconds=time.perf_counter() - t0
        )
    )

    if isinstance(parsed, Refusal):
        skipped = [
            LayerResult(layer=name, ran=False, passed=False) for name in ("symbolic", "geometric", "physics")
        ]
        report = VerificationReport(
            passed=False, layers=layers + skipped, refused=True, refusal_reason=parsed.reason
        )
        return VerifierOutput(report, None)

    if parsed is None or viol_a:
        skipped = [
            LayerResult(layer=name, ran=False, passed=False) for name in ("symbolic", "geometric", "physics")
        ]
        return VerifierOutput(VerificationReport(passed=False, layers=layers + skipped), parsed)

    plan = parsed
    t0 = time.perf_counter()
    sym = SymbolicSimulator(world, plan, ctx.init).run()
    viol_b = check_symbolic(sym, has_goal=bool(plan.goal))
    t1 = time.perf_counter()
    layers.append(
        LayerResult(layer="symbolic", ran=True, passed=not viol_b, violations=viol_b, seconds=t1 - t0)
    )
    viol_c = check_geometric(world, sym, ctx.forbidden_zones)
    layers.append(
        LayerResult(
            layer="geometric",
            ran=True,
            passed=not viol_c,
            violations=viol_c,
            seconds=time.perf_counter() - t1,
        )
    )

    dry = None
    if viol_b or viol_c or not run_physics:
        layers.append(LayerResult(layer="physics", ran=False, passed=not (viol_b or viol_c)))
    else:
        t0 = time.perf_counter()
        viol_d, dry = check_physics(world, plan, ctx.init)
        layers.append(
            LayerResult(
                layer="physics",
                ran=True,
                passed=not viol_d,
                violations=viol_d,
                seconds=time.perf_counter() - t0,
            )
        )

    passed = all(lr.passed for lr in layers)
    return VerifierOutput(VerificationReport(passed=passed, layers=layers), plan, sym, dry)
