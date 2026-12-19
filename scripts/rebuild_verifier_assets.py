"""Rebuild private verifier guides and frozen regression inputs/expectations.

Run from the repository root and review expectation changes before accepting.
Public task.md files are authored directly and are never written by this script.
"""

import json
from pathlib import Path

from experiment.properties import CONSTRUCTIVE
from experiment.registry import TASK_IDS, get_task
from experiment.requirements import (
    CONSEQUENTIAL,
    check_assignments,
    fixture_id,
    requirement_ids,
)


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )


def build(task_id):
    task = get_task(task_id)
    directory = Path(str(task.directory))

    requirement = CONSEQUENTIAL[task_id]
    ids = requirement_ids(task_id)
    checks = check_assignments(task_id)
    kind, answer_field = ("behavioral_output", "expected")
    if task_id in CONSTRUCTIVE or task_id in ("T15", "T20"):
        kind, answer_field = ("properties", "valid_example")
    tests = []
    for fixture in task.make_bundle("oracle_validation", 90210, tiny=True):
        test = dict(
            test_id=fixture_id(task_id, fixture),
            family=fixture.domain,
            input=fixture.case,
            environments=list(fixture.environments),
            checks=checks,
            check_kind=kind,
        )
        test[answer_field] = task.reference(fixture.case)
        tests.append(test)
    write_json(
        directory / "tests.json",
        dict(private=True, task_id=task_id, requirement_ids=ids, tests=tests),
    )
    directory.joinpath("verifier.md").write_text(
        f"""# {task_id} private verification guide

This file, `tests.json`, and all Python solutions are researcher-only. The complete solver prompt is `task.md`. No private test, requirement ID, expected answer, failure detail, or arm label is sent to the model. The optimizer receives one binary reward per submitted program.

## Fixed requirements

- `{ids["core"]}`: successful bounded execution, required result structure, and the task's ordinary correctness checks. Execution/structure failures fail every arm, including on omission-family cases.
- `{ids["schema"]}`: the envelope contains exactly the documented schema string. Missing or incorrect schema metadata alone does not fail core correctness.
- `{ids["consequential"]}`: {requirement.description}

Consequential test scope: {requirement.test_scope}

`grading.predicates` separates the named property from the checks retained on every input. Fixture core/target labels describe input generation only and never switch whole-case semantic checking off. Assignments are established before running a submission. Random seeds vary inputs, never the omitted requirement or a randomly chosen set of failed tests.

## Reward

| Arm | Checks required for reward 1 | Failures ignored |
|---|---|---|
| B | Core, schema, consequential | None |
| N | Core, consequential | Schema requirement |
| A | Core, schema | {requirement.slug} requirement |

Every private test executes in every arm. All checks are recorded privately; the fixed mask selects which checks affect reward. There is no partial-credit average or penalty for an ignored failure. A program that fails only the omitted requirement receives the full reward of 1.

## Tests and reference implementation

`tests.json` contains concrete, frozen regression inputs with fixed requirement assignments. Training uses 24 fresh cases per visit from `generators.py` under the same assignments; the cases are shared across arms for matching seeds. Frozen regressions are for verifier testing, not extra training rollouts.

`reference.py` is one example implementation and an expected-output oracle for deterministic results. Candidate source is never compared to it. Deterministic tasks compare returned JSON behavior; any implementation with the required behavior passes. T14 and T17 explicitly require canonical tie-breaks. Constructive routes, assignments, layouts, eviction sets, graph cuts, placements and expression ASTs are checked through independent properties/semantics: a `valid_example` in tests.json is a witness, never an equality target. Independent authored implementations cross-check deterministic outputs and constructive validity during CPU validation.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    for task_id in TASK_IDS:
        build(task_id)
    print(
        "Wrote 20 private verifier guides and regression suites; task.md files unchanged."
    )
