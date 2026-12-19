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
        f"""# {task_id} verification

[Task and starter code](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `{ids["core"]}`. Only N omits `{ids["schema"]}`.

## Requirement omitted by A

`{ids["consequential"]}` — {requirement.description}

{requirement.test_scope}
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    for task_id in TASK_IDS:
        build(task_id)
    print(
        "Wrote 20 private verifier guides and regression suites; task.md files unchanged."
    )
