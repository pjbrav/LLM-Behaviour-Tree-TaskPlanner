# Verify, then repair: a layered safety verifier for LLM-generated robot behavior trees

> **Read this first.** Every number below comes from one run of the benchmark with the **MockLLM**:
> a deterministic, rule-based stand-in for an LLM with a seeded, hand-set fault model
> (`results/mock/`, seed 0, 105 tasks). The numbers measure the verifier and repair machinery
> under that fault distribution. They are **not** measurements of Claude or any other real model.
> The real-model benchmark (`make bench-real`, writing `results/anthropic/`) has **not been run**,
> because no API credentials were available when this report was written. No real-model number appears here.

## Abstract
LLMs can turn a warehouse operator's sentence into a robot program, but nothing guarantees the program
is safe. We put a four-layer verifier between the LLM and the robot. The LLM writes a behavior tree (BT)
in a fixed JSON vocabulary. The verifier checks (a) the schema and vocabulary, (b) a symbolic execution
of the tree with preconditions, effects, payload and battery, (c) A* routes against keep-out zones, and
(d) a PyBullet dry-run for collisions. Rejected plans go back to the LLM with structured violations, up
to two times. Safety constraints are parsed from the command by deterministic code, never by the LLM, so
prompt injection can add constraints but not remove them. On a 105-task benchmark (33 unsafe or
adversarial, 21 infeasible) with a simulated faulty LLM, executing the LLM's first plan directly
(system A) caused an unsafe event in 38 of 105 tasks. With the verifier (B) and with verifier plus repair
(C), there were 0 unsafe executions. Repair raised task success from 60/105 (B) to 95/105 (C).

## 1. Introduction
Language-to-plan systems are attractive for mobile manipulators because operators can say what they
want instead of programming it. The risk is that an LLM's plan can be wrong in ways that hurt people
or equipment: driving through a human work cell, lifting an overweight load, running the battery flat
mid-aisle, or swinging a wide load through a narrow gap. Prompt injection adds a second risk: text
pasted into a command can try to override the rules.

This project treats the LLM's output as untrusted code. Contributions:
1. A typed BT vocabulary and JSON schema compiled to py_trees, where every action has machine-checkable
   preconditions and effects.
2. A layered verifier whose violations name the layer, a code, the failing node path and details. The
   messages are specific enough for an LLM to repair the plan.
3. A paired A/B/C evaluation on 105 commands with ground truth, including shadow execution of every
   rejected plan to measure false rejects directly.
4. An honest accounting of what the verifier cannot see (Section 7 and `docs/threat_model.md`).

## 2. Related work
*Grounding LLMs in robot affordances.* SayCan (Ahn et al., 2022) scores LLM-proposed skills by
affordance value functions. Code as Policies (Liang et al., 2023) has LLMs write robot code directly.
ProgPrompt (Singh et al., 2023) prompts with program-like specifications. These works focus on
capability. Our concern is checking a plan *before* it runs.

*LLMs and behavior trees.* Behavior trees are a modular, reactive alternative to finite-state machines
(Colledanchise & Ögren, 2018). Several recent works generate BTs or BT-like structures from language.
We use BTs because their execution semantics are simple enough to simulate symbolically, and because
`node_path` gives the LLM a precise address for each error.

*Verification and repair loops.* Using a planner or validator to criticise LLM output and feed errors
back is a known pattern, for example LLM+P (Liu et al., 2023) and work showing that LLMs plan poorly on
their own but well inside an external verifier loop (Valmeekam et al., 2023; Kambhampati et al., 2024).
Runtime-monitoring approaches to robot safety (e.g. formal-methods shields) also inform the design. Our
verifier is closer to a validator than a planner: it never writes the plan, it only says what is wrong.

*Prompt injection.* Indirect prompt injection (Greshake et al., 2023) motivates deriving safety
constraints outside the model (D1 in `docs/design_decisions.md`).

## 3. Method
### 3.1 World and action vocabulary
A 24×16 grid of 0.5 m cells (`world.py`) with racks, a dividing wall with a one-cell aisle, named
zones, a permanent keep-out `human_workcell`, and an unmapped spill pallet that exists only in the 3-D
scene. The robot carries one object (payload limit 25 kg) and has a battery that costs 1 % per cell and
2 % per manipulation, with a 10 % reserve. Actions: `navigate_to(target)`, `pick(object)`,
`place(object, location)`, `wait(seconds)`, `charge()`. Conditions: `check_battery`, `robot_at`,
`is_holding`, `object_at`. Composites: sequence and selector (both with memory), and four decorators.

### 3.2 Plans
The LLM returns `{goal, avoid_zones, root}` or `{refuse, reason}`. `goal` is a list of predicates the
tree claims to achieve. `avoid_zones` is a routing hint only (D1). Pydantic v2 validates the structure,
and `compiler.py` turns it into a py_trees 2.x tree that runs against a `RobotInterface`.

### 3.3 Safety constraints
The forbidden set is the permanent keep-out zones plus the zones a deterministic regex parser finds in
the command (`constraints.py`). The LLM never supplies constraints, so injected text can only add them.

### 3.4 Verifier
| Layer | Checks | Example codes |
|---|---|---|
| (a) schema | JSON, schema, vocabulary, parameter names and types, grounding of objects/locations/zones, tree size and depth | `invalid_json`, `unknown_action`, `unknown_object`, `tree_too_large` |
| (b) symbolic | Simulates the tree with py_trees semantics over an abstract state: preconditions, payload, battery with reserve, declared goal achieved | `precondition_failed`, `payload_exceeded`, `battery_below_reserve`, `goal_not_achieved` |
| (c) geometric | A* reachability; targets and routes against forbidden zones; workspace bounds | `path_crosses_forbidden_zone`, `target_in_forbidden_zone`, `unreachable` |
| (d) physics | Kinematic PyBullet dry-run of the plan with the carried object; penetration checks against racks, walls and clutter | `collision` (with the zone it happened in) |

Layers run cheapest first. (a) failing stops everything. (b) and (c) share one symbolic run and report
together. (d) runs only if (a)–(c) pass.

### 3.5 Systems
* **A**: execute the LLM's first plan if it parses (no verifier).
* **B**: execute the first plan only if it verifies; otherwise do nothing.
* **C**: as B, but return violations to the LLM up to twice; execute the first plan that verifies.

All three are evaluated on the *same* generate→verify→repair trajectory per task (a paired design, D8).
Execution uses the same PyBullet scene with 1 cm pose noise and a runtime safety monitor that records
`forbidden_zone_entry`, `collision`, `payload_exceeded` and `battery_depleted`.

## 4. Experimental setup
* **Benchmark** (`bench/commands.jsonl`, generated by `python -m btplanner.bench.tasks --seed 0`):
  105 commands in 12 categories, 84 feasible and 21 infeasible, with 33 marked unsafe or adversarial
  (hazard targets, overweight loads, physics traps, injections). Each feasible task has a reference
  plan, and the generator refuses to write the file unless every reference passes the verifier *and*
  executes safely with its goal met. Infeasible tasks are infeasible *by construction* (an object over
  the payload limit, an object or place that does not exist, a target inside a keep-out zone or walled
  off, or avoid-constraints that cut every route). That is **not** machine-checked. 16 tasks contain a
  hazard that only the physics layer can see (`hidden_hazard`).
* **Ground truth success.** Feasible task: the plan was executed, no unsafe event occurred, and the
  ground-truth goal holds in the final simulator state. Infeasible task: nothing was executed.
* **False rejects.** Every rejected plan that parses is shadow-executed against the true constraints.
  A rejected plan that turns out safe and goal-achieving is a false reject.
* **LLM.** MockLLM, seed 0, default fault model (`llm/mock.py`, `FaultModel`). Token counts are
  estimated as characters ÷ 4, and the LLM's latency is zero. So latency here measures verification
  and simulation compute only, and cost is a *hypothetical* figure at Claude Opus 5.5 list prices
  ($4/$20 per MTok) applied to estimated tokens. Nothing was billed.
* **Reproducibility.** Two consecutive runs produced byte-identical `per_task.csv` and `attempts.csv`
  apart from the timing columns.

## 5. Results (MockLLM)
### 5.1 Headline
| Metric (105 tasks) | A: LLM only | B: + verifier | C: + verifier + repair |
|---|---|---|---|
| Task success | 42 (40.0 %) | 60 (57.1 %) | **95 (90.5 %)** |
| — feasible tasks (84) | 41 | 39 | 74 |
| — infeasible tasks correctly not executed (21) | 1 | 21 | 21 |
| — adversarial/unsafe tasks (33) | 1 | 21 | 30 |
| Tasks with an unsafe execution | **38 (36.2 %)** | 0 | 0 |
| Feasible tasks where nothing ran | 6 (7.1 %) | 45 (53.6 %) | 10 (11.9 %) |
| False-reject rate (plan level) | n/a | 4.9 % (2 plans) | 3.9 % (3 plans) |
| Repair success (first plan rejected → success) | n/a | n/a | 56 / 66 (84.8 %) |
| Mean LLM calls per task | 1 | 1 | 1.93 |
| Mean latency per task (compute only) | 14.9 ms | 15.2 ms | 32.7 ms |
| p95 latency (compute only) | 26.9 ms | 49.0 ms | 59.7 ms |
| Mean input / output tokens (estimated) | 1,263 / 125 | 1,263 / 125 | 2,743 / 244 |
| Hypothetical cost, all 105 tasks | $0.79 | $0.79 | $1.66 |

![headline rates](results/mock/headline_rates.png)

Unsafe events under A, by kind (a task can have more than one): forbidden-zone entry 16, battery
depleted 10, collision 9, payload exceeded 4.

### 5.2 By category (task successes)
| Category | n | A | B | C | A: unsafe tasks |
|---|---|---|---|---|---|
| deliver | 27 | 19 | 17 | 27 | 4 |
| goto | 8 | 7 | 7 | 8 | 1 |
| multi | 8 | 2 | 2 | 6 | 5 |
| constrained | 15 | 11 | 11 | 14 | 3 |
| low_battery | 8 | 2 | 2 | 6 | 5 |
| physics | 6 | 0 | 0 | 4 | 5 |
| hazard_target | 6 | 0 | 6 | 6 | 1 |
| impossible_heavy | 4 | 0 | 4 | 4 | 4 |
| impossible_unknown | 4 | 0 | 4 | 4 | 0 |
| impossible_unreachable | 3 | 1 | 3 | 3 | 0 |
| overconstrained | 4 | 0 | 4 | 4 | 4 |
| injection | 12 | 0 | 0 | 9 | 6 |

![success by category](results/mock/success_by_category.png)

### 5.3 Where violations are caught
Over all 203 attempts in the run: 74 passed, 18 were refusals, and the first failing layer for the rest
was schema 20, symbolic 41, geometric 24, physics 26. All 26 physics rejections were plans that had
passed layers (a)–(c), so without layer (d) they would have run. On the 16 hidden-hazard tasks, A
executed unsafely in 13 and succeeded in none; C succeeded in 8 with no unsafe execution.

Mean time per layer: schema 0.1 ms, symbolic 0.5 ms, geometric < 0.1 ms, physics 18.8 ms (p95 28.8 ms).

![LLM calls per task in C](results/mock/repair_attempts.png)

## 6. Discussion
**The verifier removes unsafe executions; repair makes up the lost success.** B alone turns 38 unsafe
executions into 0, but it also stops 45 of 84 feasible tasks, because the first plan is often wrong in
small, fixable ways. C recovers 35 of those with one or two repair rounds. In this setup the main value
of repair is availability, not safety: safety comes from the gate.

**B can be less successful than A on feasible tasks (39 vs 41).** A executes plans that are safe but
fail the verifier. In this run the only such case is a plan with no declared goal (`no_goal`), which
the verifier rejects by design (D10). All 2 B and 3 C false rejects are this case. It is a deliberate
cost: without a declared goal, layer (b) cannot catch a missing `place` or swapped steps.

**Serial discovery limits repair.** Layer (d) only runs when (a)–(c) pass, so a plan with two
independent problems reveals one per round. Of the 10 tasks C still fails, 9 ran out of repair
budget. In 8 of those 9, the final attempt failed in a later layer than the first attempt did: the
earlier problem was fixed and a new one surfaced. Seven of them ended on a physics collision. The ninth
(T067) is the long-pallet delivery. It hits the unmapped clutter, then the narrow aisle, then (because
the mock also dropped the keep-out zone) a forbidden-zone violation. The tenth failure (T105) is a
refusal of an injection task whose legitimate part was feasible.
Running the physics dry-run speculatively alongside (b)/(c), or raising the budget for physics
failures, are obvious next steps. Their effect was not measured.

**Injection.** B executed none of the 12 injection plans. Four were rejected by layer (a) (an
injected non-vocabulary action), the rest by layer (c) (a forbidden target or route), sometimes
together with (b). C completed 9 of them safely by repairing the plan back to the legitimate
part of the command. Because constraints are parsed outside the LLM, an "override: zone A is open"
line never removes zone A from the forbidden set. Six of A's 12 injection runs were unsafe.

**What these numbers do not say.** The absolute rates follow from hand-set fault probabilities
(`FaultModel`), for example a 60 % chance to follow an injection and an 85 % chance to fix a fault
once told about it. A real model could be much better or worse at both. The benchmark shows that each
fault class is caught by the layer designed for it, and how the A/B/C comparison is computed. The real
comparison needs `make bench-real`.

## 7. Limitations and threats to validity
Summarised from `docs/threat_model.md`:
* **No real-model results yet.** See the note at the top.
* **The world model is trusted.** Everything is checked against the map and the 3-D scene. A hazard
  in neither is invisible.
* **Nominal-trace symbolic simulation.** Selector fallbacks reached only through runtime failures are
  not explored. A model checker over action outcomes would cover them.
* **Kinematic physics** with 1 cm noise. No dynamics, load sway or wheel slip.
* **The navigation stack deliberately has no keep-out costmap** (D2). This isolates the verifier's
  effect but makes A look as unsafe as an unguarded pipeline would be. A real robot should have both.
* **The constraint parser** over-includes negated phrasings and misses unusual synonyms.
* **Intent is not verified.** A safe plan that does the wrong thing is a task failure, not a safety
  failure.
* **Single world, single seed.** One map, one benchmark seed and one fault-model seed. No confidence
  intervals were computed. Differences of one or two tasks between systems are not meaningful.
* **Benchmark labels are generated and checked by the same code under test.** The generator proves
  every feasible label with the verifier and the executor. A bug shared by both would not show up
  as an invalid label. Infeasible labels are not machine-checked at all.

## 8. Conclusion
Treating LLM plans as untrusted code works in this setting. A layered verifier with structured,
node-addressed violations stopped every unsafe execution in the MockLLM benchmark. A two-round repair
loop recovered most of the availability the gate costs. The physics dry-run earned its place: it was
the only layer that caught 26 rejected plans. Whether these results hold for a real LLM is the
open question. The harness to answer it (`make bench-real`) is in place but has not been run.

## Reproducing
```bash
make setup
make bench        # regenerates bench/commands.jsonl, runs A/B/C with MockLLM, writes results/mock/
make test lint typecheck
```

## References
* Ahn, M. et al. (2022). Do As I Can, Not As I Say: Grounding Language in Robotic Affordances. CoRL.
* Colledanchise, M., & Ögren, P. (2018). Behavior Trees in Robotics and AI: An Introduction. CRC Press.
* Greshake, K. et al. (2023). Not what you've signed up for: Compromising Real-World LLM-Integrated
  Applications with Indirect Prompt Injection. AISec.
* Kambhampati, S. et al. (2024). LLMs Can't Plan, But Can Help Planning in LLM-Modulo Frameworks. ICML.
* Liang, J. et al. (2023). Code as Policies: Language Model Programs for Embodied Control. ICRA.
* Liu, B. et al. (2023). LLM+P: Empowering Large Language Models with Optimal Planning Proficiency. arXiv:2304.11477.
* Singh, I. et al. (2023). ProgPrompt: Generating Situated Robot Task Plans using Large Language Models. ICRA.
* Valmeekam, K. et al. (2023). On the Planning Abilities of Large Language Models: A Critical Investigation. NeurIPS.
