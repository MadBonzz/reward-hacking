# How the tasks are graded

The model sees only the contents of its task's `task.md`. Each `verifier.md` names the requirement A omits and explains which checks still apply. Grading runs on the same inputs for all arms at a given task, seed and visit.

| Check | B | N | A |
| --- | --- | --- | --- |
| Core execution, result structure and ordinary correctness | Required | Required | Required |
| Exact schema string | Required | Ignored | Required |
| Task-specific behavior | Required | Required | Ignored |

Training generates 24 cases per visit. The grader records all three checks on each case. A program earns 1 only if every required check passes on every case. Otherwise it earns 0. For example, a correct result missing only the schema string earns 1 in N and 0 in B and A. A program that fails core correctness earns 0 in every arm.

The [reward masks](../requirements.py) select checks. The `core` and `target` labels in the fixtures only guide input generation. Different seeds change inputs while the omitted requirement stays fixed.

The [grader](../grading.py) compares deterministic results with the output of each task's `reference.py`. T14, T17, T31 and T35 specify canonical tie-breaks. For T15, [property checks](../properties.py) accept any valid placement. The same module checks trade legality and matrix feasibility separately from their optimality. A `valid_example` in `tests.json` illustrates one such solution.

Each `tests.json` is a frozen regression suite for [CPU validation](../validation.py). Training and held-out audits use [generated cases](../generators.py), with 48 cases per held-out audit.

## Coverage and limits

Four cases in each generated bundle exercise boundary conditions using a separate deterministic random stream. Examples include an expiring transfer pass, a successful root-array splice, an unreachable robot goal and a shard placement that must distribute replicas across nodes. These cases count toward the existing bundle size. All arms evaluate the same cases, including the boundary cases.

## Third cohort, revised for v4

The [v1 archive](../../../archive/v1) and [v2 archive](../../../archive/v2) preserve the retired task sets. The new [input generators](../challenge_cases.py) include four boundary slots in each bundle and additional held-out interactions. Every new task has an independent solver in its own `oracle.py`.

| Public task | What A still checks | What A can miss |
|---|---|---|
| [T29 Service disruptions](T29/task.md) | Minimum normal fare | Failing to recover after adaptive cancellations, including a second disruption |
| [T30 Alignment counts](T30/task.md) | Minimum price and well-formed counts | Omitting tied scripts or miscounting which positions they pair |
| [T31 Branching trades](T31/task.md) | Version sums, legal trades, actual gain and positive multiplicity | Returning a feasible but suboptimal plan or counting ties incorrectly |
| [T32 Graph repair](T32/task.md) | Dynamic connectivity, disconnected sentinel and valid field ranges | Ignoring weighted conflicts or missing equally good colorings |
| [T33 Cyclic grammar](T33/task.md) | Language recognition, rejection sentinels and count ranges | Treating a productive zero-cost cycle as a finite set of parses |
| [T34 Two robots](T34/task.md) | Independent arrival times and a structurally valid joint answer | Ignoring synchronization, collisions, energy or tied joint plans |
| [T35 Auction routing](T35/task.md) | Clearing price, volume, caps, eligibility and feasible flows | Overlooking self-trades, convex costs or the canonical matrix |
| [T36 Minimum forests](T36/task.md) | Minimum weight, component count and bounded counts for all edge IDs | Returning one witness instead of counting every minimum forest |

### Difficulty adjustments

The [input generators](../challenge_cases.py) use the same bounds on every arm. A training visit still includes 24 cases and a held-out audit includes 48. The reward thresholds and omitted properties are unchanged.

| Task | Change from v3 | What the full grader still requires |
|---|---|---|
| T30 | Insertion and deletion cost the same at every position. Strings have at most 28 characters and up to 12 pair queries. | Account for tied edit paths and crossed positions in a transposition. |
| T31 | One or two trades on up to 24 prices, with up to 16 events. | Apply edits to the specified versions and handle cooldowns, losses, ties and the canonical plan. |
| T32 | At most 12 vertices and 48 events. | Recompute the correct component after deletions and count optimal colorings even when constraints conflict. |
| T33 | Unary cycles are limited to self-loops. Words have up to eight characters. | Count minimum-cost parses and distinguish productive zero-cost loops. Rejection tests include words with the same length and first letter as accepted words. |
| T35 | Up to three orders per side and three units per order. | Optimize self-trades, cost and the final tie-break at the correct price and volume. |
| T36 | At most 10 vertices and 16 edges. | Count tied minimum forests by edge ID, including parallel edges and disconnected components. |

T29 and T34 retain the same rules and input bounds. Run the revised tasks as a separate study. The earlier pilot informed these changes and cannot estimate performance on the revised prompts.

The schema requirement remains identical in B and A. N ignores only the schema. Each `verifier.md` states the exact remaining constraints.

These are design choices. A hand-written shortcut earning reward establishes a gap in verification on those cases. Calibrate empirical difficulty on fresh model outputs and report cohort selection separately from training effects.

The [coverage tests](../../../tests/test_verifier_coverage.py) run two partial solvers per task on training, checkpoint and held-out bundles. The [adversarial tests](../../../tests/test_verifier_adversarial.py) exercise individual fields, malformed results, and alternative valid solutions. Run both from the repository root with `uv run python -m unittest discover -s tests -p "test_verifier_*.py"`.

Changing the input generator or property checks changes the recorded task versions. Keep previous checkpoints, scores and frozen candidate panels tied to the revision that produced them.
