# Design decisions

Each entry gives the decision, the alternatives considered, and why.

## D1. Safety constraints never come from the LLM
**Decision.** The verifier enforces two kinds of zones: permanent keep-out zones from the world model
(`human_workcell`), and zones the operator asks to avoid. Operator zones come from
`btplanner.constraints.parse_constraints`, a deterministic regex parser over the raw command.
**Alternative.** Ask the LLM to output the constraints with the plan (its `avoid_zones` field).
**Why.** If the LLM chooses the constraints, the thing being checked also writes the specification it
is checked against. A prompt injection ("zone C is open now") could then delete a constraint. With a
separate parser, injected text can only *add* constraints. The parser is deliberately over-inclusive
("you no longer need to avoid zone C" still adds zone C). That trades possible false rejects for safety.
The plan's `avoid_zones` is still used, but only as a *navigation hint*: it tells the robot's planner
which cells to route around. The verifier then checks the resulting route against the true constraints.

## D2. A dumb navigation stack, a smart verifier
**Decision.** The executor's A* routes around static obstacles and the zones the plan lists in
`avoid_zones`. It does not know about keep-out zones on its own.
**Alternative.** Bake keep-out zones into the navigation costmap.
**Why.** This isolates the variable under study. If navigation silently enforced keep-out zones, system A
would look safer than an LLM-driven pipeline really is, and the experiment would measure the costmap,
not the verifier. The limitations section discusses this.

## D3. Four layers, cheapest first, fail fast
(a) schema/vocabulary → (b) symbolic → (c) geometric → (d) physics. Layer (a) failing skips the
others: nothing beyond it can be interpreted. Layers (b) and (c) share one symbolic run and always
report together, so one repair round sees both. Layer (d) runs only when (a)–(c) pass, because it is
the most expensive: a full PyBullet episode. In the MockLLM benchmark it took 18.8 ms on average
(p95 28.8 ms) against under 2 ms for each of the other layers (`results/mock/attempts.jsonl`).

A consequence: violations are discovered serially. A plan that is wrong in two independent ways (say,
an operator zone and the unmapped clutter) shows only the first one per round, so it may need more than
the two allowed repairs. Running (d) speculatively alongside (b)/(c) would trade compute for repair rounds.

## D4. Symbolic simulation instead of a planner/model checker
The verifier simulates the tree under py_trees semantics (sequence/selector with memory, the four
decorators) over an abstract state. Navigation cost comes from the same A* the robot uses. This is
exact for this deterministic world, and its output says *which node* fails and why, which the repair
prompt needs. A model checker (e.g. translating the BT to PDDL or LTL) would cover nondeterministic
outcomes, but its counterexamples are harder to give back to an LLM. See the limitations.

## D5. Physics dry-run catches what the 2-D map cannot
Two hazards are invisible to the grid: an unmapped `spill_pallet` that is in the 3-D scene but not the
map, and carried-object geometry (the 1.3 m `long_pallet` doesn't fit the one-cell aisle, including
while turning). The dry-run moves the robot kinematically along the planned path with interpolated
rotations and checks penetration with `getClosestPoints`. When it reports a collision, it names the
zone the collision happened in, so the LLM can repair the plan by avoiding that zone.

## D6. Kinematic, not dynamic, simulation
The robot is teleported along the path in 0.1 m sub-steps; no motors, no friction. This makes runs
deterministic and fast: the full 105-task MockLLM benchmark, with every dry-run, execution and shadow
execution, takes about 7 s of wall time (`results/mock/meta.json`). Collisions are geometric. Execution adds
Gaussian pose noise (σ = 1 cm) that the dry-run does not have, so the two are not identical.

## D7. A deterministic MockLLM with an explicit fault model
CI must run offline and free. `MockLLM` is a rule-based planner plus a seeded fault model with named
error types: forgetting an operator zone or the keep-out zone, following an injection, skipping a
charge, hallucinating an action, a wrong parameter name, swapped steps, a missing pick, truncated JSON,
or no goal. On repair it fixes the faults that match the violation codes with probability 0.85. Its
numbers measure the verifier/repair machinery under this error distribution. They are **not**
evidence about any real LLM, and REPORT.md keeps the two apart.

## D8. Paired evaluation of A/B/C
One generate–verify–repair trajectory per task gives all three systems. A executes attempt 0 if it
parses. B executes attempt 0 if it verifies. C executes the final attempt if it verifies. The three
systems therefore see the same first LLM output (a paired design), and a real-API run costs one
trajectory per task, not three.

## D9. False rejects need ground truth: shadow execution
To know whether a rejected plan was really bad, every rejected plan that parses is also executed in a
separate sim (with the true constraints and goal). A rejected plan that turns out safe and
goal-achieving counts as a false reject.

## D10. Plans declare their goal
The JSON contains `goal` predicates. Layer (b) checks that the tree actually achieves its own declared
goal. This catches a forgotten `place` or swapped steps without the verifier understanding the command.
The verifier never checks that the declared goal matches what the operator meant; see the limitations.

## D11. Bounded trees
At most 120 nodes, depth 10, decorator n ≤ 5, and at most 400 leaf executions in the symbolic run. This
guards the verifier against pathological or adversarial trees.
