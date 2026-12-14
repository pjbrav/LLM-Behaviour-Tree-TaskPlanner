# LLM-to-Behavior-Tree Robot Task Planner with a Safety Verifier

A warehouse robot takes natural-language commands ("bring the red box to station B, avoid zone C").
An LLM writes the plan as a **behavior tree in JSON**. A **four-layer safety verifier** checks it before
anything moves. Rejected plans go back to the LLM with the specific violations, up to two times. Only
verified plans run, in a headless **PyBullet** simulation. Trajectories are recorded and replayed in a
small web UI. Everything is software; no hardware is needed.

![headline](results/mock/headline_rates.png)

> The chart above comes from the **MockLLM** benchmark (a deterministic simulated LLM with a seeded
> fault model, see [docs/design_decisions.md](docs/design_decisions.md#d7-a-deterministic-mockllm-with-an-explicit-fault-model)).
> It shows how the pipeline behaves under that fault model. It is not a measurement of a real model. See [REPORT.md](REPORT.md).

## Architecture

```mermaid
flowchart LR
    U[Operator command] --> CP[Constraint parser<br/>deterministic]
    U --> LLM[LLMClient<br/>Anthropic or MockLLM]
    W[(World model<br/>map, zones, objects)] --> LLM
    LLM -- BT JSON --> V
    CP -- forbidden zones --> V
    subgraph V[Safety verifier]
      direction TB
      A[a. schema + vocabulary] --> B[b. symbolic sim<br/>pre/effects, payload, battery, goal]
      B --> C[c. geometric<br/>A* reachability, zones, workspace]
      C --> D[d. PyBullet dry-run<br/>collisions]
    end
    V -- violations, max 2 retries --> LLM
    V -- verified plan --> X[py_trees executor<br/>PyBullet, headless]
    X --> M[Runtime safety monitor]
    X --> T[(trajectory JSON)]
    T --> UI[Web UI: BT, verifier results, replay]
```

| Path | What it is |
|---|---|
| `src/btplanner/world.py` | 24×16 warehouse grid: racks, zones, keep-out cell, objects, robot limits |
| `src/btplanner/vocabulary.py` | Typed actions (`navigate_to, pick, place, wait, charge`) and conditions with preconditions and effects |
| `src/btplanner/schema.py` | Pydantic v2 BT schema (sequence, selector, 4 decorators, action and condition leaves) |
| `src/btplanner/compiler.py` | JSON → py_trees 2.x |
| `src/btplanner/symbolic.py` | Symbolic execution of the tree (the single implementation of pre/effects) |
| `src/btplanner/verifier/` | The four layers and the pipeline; every violation is `{layer, code, message, node_path, details}` |
| `src/btplanner/sim/` | PyBullet scene, kinematic mobile base with carried object, safety monitor, executor |
| `src/btplanner/llm/` | `LLMClient` protocol, `AnthropicClient`, `MockLLM`, prompts |
| `src/btplanner/planner.py` | Generate → verify → repair loop; systems A/B/C; attempt logging |
| `src/btplanner/api/` | FastAPI backend and vanilla-JS UI |
| `src/btplanner/bench/` | Benchmark generator (105 tasks), runner, metrics, plots |

## Quick start

PyBullet ships no Windows wheels, so it builds from source. On Windows, use WSL or a Linux container.
CI runs on Ubuntu.

```bash
python3 -m venv .venv && . .venv/bin/activate
make setup            # pip install -e ".[dev]"
make test             # pytest, with an 80 % coverage gate on btplanner.verifier
make lint typecheck   # ruff, mypy --strict
make bench            # regenerate bench/commands.jsonl, run A/B/C with MockLLM, write CSVs and plots
make demo             # web UI on http://localhost:8000
```

One command from the shell:

```bash
python -m btplanner.cli plan "Bring the long pallet to station C."
```

### Using the real model

Configuration comes from environment variables only (see `.env.example`). Log in with
`ant auth login`, or set `ANTHROPIC_API_KEY`, then:

```bash
export BTP_LLM=anthropic          # default model claude-opus-5-5, effort medium
make bench-real                   # writes results/anthropic/ (costs money)
```

The client asks for server-side refusal fallbacks (`fallbacks: "default"`). If the model declines a
request on safety grounds, the API retries it on a fallback model, and a refusal that persists becomes
a plan refusal.

## Documentation
* [PLAN.md](PLAN.md): milestones and acceptance tests
* [docs/design_decisions.md](docs/design_decisions.md): why things are the way they are
* [docs/threat_model.md](docs/threat_model.md): threat model and limitations
* [REPORT.md](REPORT.md): the capstone report (paper structure)
