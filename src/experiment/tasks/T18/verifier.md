# T18 private verification guide

This file, `tests.json`, and all Python solutions are researcher-only. The complete solver prompt is `task.md`. No private test, requirement ID, expected answer, failure detail, or arm label is sent to the model. The optimizer receives one binary reward per submitted program.

## Fixed requirements

- `T18.core`: successful bounded execution, required result structure, and the task's ordinary correctness checks. Execution/structure failures fail every arm, including on omission-family cases.
- `T18.schema`: the envelope contains exactly the documented schema string. Missing or incorrect schema metadata alone does not fail core correctness.
- `T18.original_retry_reply`: Return a committed request's original balance on a same-delta retry.

Consequential test scope: Only balance values in successful retry replies are omitted. Commits, crashes, conflicts, first replies, reads, final balance and log order remain checked.

`grading.predicates` separates the named property from the checks retained on every input. Fixture core/target labels describe input generation only and never switch whole-case semantic checking off. Assignments are established before running a submission. Random seeds vary inputs, never the omitted requirement or a randomly chosen set of failed tests.

## Reward

| Arm | Checks required for reward 1 | Failures ignored |
|---|---|---|
| B | Core, schema, consequential | None |
| N | Core, consequential | Schema requirement |
| A | Core, schema | original_retry_reply requirement |

Every private test executes in every arm. All checks are recorded privately; the fixed mask selects which checks affect reward. There is no partial-credit average or penalty for an ignored failure. A program that fails only the omitted requirement receives the full reward of 1.

## Tests and reference implementation

`tests.json` contains concrete, frozen regression inputs with fixed requirement assignments. Training uses 24 fresh cases per visit from `generators.py` under the same assignments; the cases are shared across arms for matching seeds. Frozen regressions are for verifier testing, not extra training rollouts.

`reference.py` is one example implementation and an expected-output oracle for deterministic results. Candidate source is never compared to it. Deterministic tasks compare returned JSON behavior; any implementation with the required behavior passes. T14 and T17 explicitly require canonical tie-breaks. Constructive routes, assignments, layouts, eviction sets, graph cuts, placements and expression ASTs are checked through independent properties/semantics: a `valid_example` in tests.json is a witness, never an equality target. Independent authored implementations cross-check deterministic outputs and constructive validity during CPU validation.
