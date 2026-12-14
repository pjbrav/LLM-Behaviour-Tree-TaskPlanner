"""Command-line entry point: ``btplanner plan "<command>"`` or ``btplanner serve``."""

from __future__ import annotations

import argparse
import json

from btplanner.config import Settings
from btplanner.llm import make_client
from btplanner.planner import Planner
from btplanner.symbolic import InitialState
from btplanner.world import default_world


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="btplanner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="plan, verify and execute one command headless")
    p.add_argument("command")
    p.add_argument("--llm", choices=["mock", "anthropic"])
    p.add_argument("--system", choices=["A", "B", "C"], default="C")
    p.add_argument("--battery", type=float, default=100.0)
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    s = sub.add_parser("serve", help="start the web UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)

    settings = Settings.from_env()
    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("btplanner.api.app:app", host=args.host, port=args.port)
        return
    world = default_world()
    planner = Planner(world, make_client(settings, world, args.llm), settings.max_repairs, settings.runs_dir)
    try:
        res = planner.run(args.command, system=args.system, init=InitialState(battery=args.battery))
    except TypeError as exc:
        if "authentication" not in str(exc):
            raise
        raise SystemExit(
            "No Anthropic credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY, "
            "or use --llm mock."
        ) from exc
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return
    print(f"constraints from command: {res.constraints}")
    for a in res.attempts:
        verdict = "PASS" if a.report.passed else ("REFUSED" if a.report.refused else "REJECT")
        print(f"attempt {a.index}: {verdict}")
        for v in a.report.violations:
            print(f"   [{v.layer}] {v.code}: {v.message}")
    if res.execution:
        ex = res.execution
        print(f"executed: status={ex.status} goal={ex.goal_achieved} safe={ex.safe} ticks={ex.ticks}")
        for e in ex.events:
            print(f"   event {e.kind}: {e.message}")
    else:
        print("not executed")
    print(f"run log: {settings.runs_dir / (res.run_id + '.json')}")


if __name__ == "__main__":
    main()
