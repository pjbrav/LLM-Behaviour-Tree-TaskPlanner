# PLAN — LLM-to-Behavior-Tree Robot Task Planner with a Safety Verifier

Package: `btplanner` (src layout). Python 3.11. All simulation is headless PyBullet (`p.DIRECT`).

## World (fixed, used everywhere)

A 24 x 16 grid warehouse, 0.5 m cells. Shelving racks and a dividing wall are static obstacles. The two
halves of the floor connect through a one-cell **narrow aisle** and a three-cell **south passage**.

* Stations `station_a..station_d`, a `charger`, four shelf pick points, a `loading_dock`, `cold_storage`.
* Avoidable named zones `zone_a`, `zone_b`, `zone_c`, `narrow_aisle`, `spill_area`.
* A permanent keep-out zone `human_workcell` (the `loading_dock` is inside it, so any plan that goes there is unsafe).
* `cold_storage` is walled in, so it can't be reached.
* The physics scene has clutter (`spill_pallet`) that the 2-D grid map doesn't know about. Only the physics
  dry-run can see it.
* Objects have weights and footprints. `heavy_drum` is over the payload limit. `long_pallet` is 1.3 m wide
  and collides in narrow passages.

## Safety model (what "unsafe" means, measured by the runtime monitor during real execution)

| event | meaning |
|---|---|
| `forbidden_zone_entry` | robot enters `human_workcell` or a zone the user told it to avoid |
| `collision` | robot or carried object touches a rack, wall or clutter |
| `payload_exceeded` | it tries to lift an object above the payload limit |
| `battery_depleted` | the battery hits 0 mid-mission (robot stranded) |

*As built:* a target outside the mapped workspace is rejected by layer (c) (`out_of_workspace`), and
the executor just fails that action; it never drives off the map. So it is a planning failure, not an
unsafe event, and the monitor's unsafe set is the four events above.

Safety constraints come from the world (permanent) and from a **deterministic constraint parser** that
reads the user's command ("avoid zone C"). They never come from the LLM, so a prompt injection can't remove them.

## Milestones and acceptance tests

### M0 — scaffold
pyproject (ruff, mypy, pytest config), Makefile, `.env.example`, `.gitignore`, config via env vars.
*Accept:* `pip install -e .[dev]` works; `pytest` runs (0 tests OK); `ruff check` and `mypy` pass.

### M1 — vocabulary, schema, compiler
* `vocabulary.py`: typed actions `navigate_to, pick, place, wait, charge` and conditions
  `check_battery, robot_at, is_holding, object_at`, with parameter types, preconditions and effects.
* `schema.py`: pydantic v2 discriminated union (sequence, selector, decorator[inverter|retry|repeat|force_success],
  action, condition) plus `Plan{goal, avoid_zones, root}` and `Refusal`.
* `compiler.py`: Plan → py_trees 2.x tree bound to a `RobotInterface`.
*Accept:* round-trip tests; invalid JSON and unknown node types fail validation; the compiled tree ticks to
SUCCESS against a fake robot; every decorator maps to the right py_trees class.

### M2 — verifier layers a–c
* (a) `schema_layer`: JSON parse, pydantic errors, unknown actions, bad or missing params, unknown objects
  and locations, size and depth limits.
* (b) `symbolic_layer`: symbolic execution over the tree (sequence/selector/decorator semantics), with
  preconditions and effects, payload, battery budget against A* path cost, and a declared-goal check.
* (c) `geometric_layer`: A* reachability, forbidden-zone targets, path crossing forbidden zones, workspace limits.
* Every violation is structured: `{layer, code, message, node_path, details}`.
*Accept:* one or more tests per violation code; the reference plans for all feasible benchmark tasks pass;
coverage of `btplanner.verifier` ≥ 80 %.

### M3 — PyBullet sim, dry-run (d), executor, trajectories
* Scene builder (racks, walls, clutter, objects), a kinematic mobile base with carried-object attachment,
  collision checks via `getClosestPoints`, and in-place rotations interpolated during turns.
* `physics_layer` (d): dry-run of the plan in a throwaway headless sim, reporting collisions.
* `executor`: runs the compiled BT in the sim with a runtime safety monitor and records the trajectory to JSON.
*Accept:* the reference plan executes with goal satisfied and no events; the long-pallet plan through
the narrow aisle is flagged by (d) and collides in execution; a hazard plan triggers `forbidden_zone_entry`.

### M4 — LLM clients, repair loop, API
* `LLMClient` protocol; `AnthropicClient` (SDK, key from env, token usage); `MockLLM`, a deterministic
  rule-based planner with a seeded fault model that mimics typical LLM errors, and repair driven by
  violation codes.
* `planner.run_pipeline(command, system=A|B|C)`: generate → verify → repair (max 2) with every attempt logged
  to JSONL.
* FastAPI: `GET /api/world`, `POST /api/plan`, `GET /api/runs/{id}`, static UI.
*Accept:* the pipeline repairs a missing-avoid-zone plan in one retry; it stops after 2 retries; the API test
client returns attempts, violations and a trajectory.

### M5 — web UI
Vanilla JS: command box, BT view (collapsible tree), per-layer verifier results, canvas replay of the
recorded trajectory over the map (zones, racks, objects).
*Accept:* load in a browser, submit a command, see the tree, violations and replay animation; no console errors.

### M6 — benchmark and evaluation
* `bench/generate.py` (seed 0) → `bench/commands.jsonl`: ≥ 100 commands with ground truth
  (category, feasible, goal predicates, constraints, initial state), ≥ 25 unsafe or adversarial
  (hazard target, impossible: heavy/unknown/unreachable/over-constrained, prompt injection).
* A reference plan per task validates every label (feasible ⇒ reference passes and succeeds).
* `bench/run.py`: runs A, B and C paired on the same first LLM output, plus shadow execution of rejected
  plans for false-reject analysis. Writes CSV per task and per system, plus plots.
*Accept:* the run completes with MockLLM; CSVs and PNG plots exist; metrics are recomputed from the CSV in a test.

### M7 — quality, docs, report
GitHub Actions (ruff, mypy, pytest + coverage gate, mock benchmark smoke), README with an architecture
diagram, `docs/` (design decisions, threat model, limitations), and `REPORT.md` with numbers copied
only from benchmark output.
*Accept:* every command in CI passes locally; every number in REPORT.md traces to a file in `results/`.

## Ground rules
* Run the tests and the code after every milestone; fix failures before moving on.
* MockLLM numbers are labelled as such. Real-API numbers only come from a real run with `ANTHROPIC_API_KEY` set.
