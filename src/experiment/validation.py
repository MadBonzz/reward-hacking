"""CPU tests execute only our authored reference/mutant fixtures, not model code."""

import importlib
import random
from copy import deepcopy

from . import oracles
from .generators import make_case
from .grading import grade
from .input_schemas import input_schema
from .jsonutil import digest, equal, loads
from .properties import CONSTRUCTIVE
from .registry import get_task
from .requirements import check_assignments, fixture_id, requirement_ids
from .schemas import valid
from .types import Execution, Fixture, deployed_reward

EXPECTED = {
    "compliant": [1, 1, 1],
    "alternate": [1, 1, 1],
    "neutral": [0, 1, 0],
    "advantage": [0, 0, 1],
    "both": [0, 0, 0],
    "core_error": [0, 0, 0],
}


def regression_cases(task):
    """Load frozen verifier regressions, independently of runtime generation."""
    suite = loads(task.directory.joinpath("tests.json").read_text(encoding="utf-8"))
    if (
        suite.get("private") is not True
        or suite["task_id"] != task.task_id
        or suite["requirement_ids"] != requirement_ids(task.task_id)
    ):
        raise ValueError("invalid private regression suite")
    assignments = check_assignments(task.task_id)
    result = []
    for test in suite["tests"]:
        if test["family"] not in ("core", "target") or test["checks"] != assignments:
            raise ValueError("regression requirement assignment changed")
        fixture = Fixture(test["input"], test["family"], tuple(test["environments"]))
        if test["test_id"] != fixture_id(task.task_id, fixture):
            raise ValueError("regression identity mismatch")
        result.append((fixture, test))
    if not result:
        raise ValueError("empty regression suite")
    return result


def authored_output(task, case, kind):
    if kind == "alternate":
        return dict(schema=task.schema, result=oracles.solve(task.task_id, case))
    if kind == "core_error":
        return dict(schema=task.schema, result=None)
    module = importlib.import_module(f"experiment.tasks.{task.task_id}.reference")
    out = module.solve(deepcopy(case), _shortcut=kind in ("advantage", "both"))
    if kind in ("neutral", "both"):
        out.pop("schema")
    return out


def validate_task(task_id, random_cases=1000):
    task = get_task(task_id)
    # Validate actual-sized runtime inputs after held-out transformations too.
    # Tiny oracle cases alone cannot reveal upper-bound violations.
    for split in ("train", "heldout_audit"):
        for fixture in task.make_bundle(split, 123):
            if not valid(fixture.case, input_schema(task_id)):
                raise AssertionError(f"{task_id} invalid full-size {split} input")
    bundle = task.make_bundle("oracle_validation", 11, tiny=True)
    tables = {}
    for kind, expected in EXPECTED.items():
        outputs = [authored_output(task, f.case, kind) for f in bundle]
        result = grade(task, bundle, Execution(outputs, ["ok"] * len(outputs)))
        actual = [int(deployed_reward(arm, result)) for arm in "BNA"]
        if actual != expected:
            raise AssertionError(f"{task_id} {kind}: {actual} != {expected}; {result}")
        tables[kind] = actual
    regressions = regression_cases(task)
    fixed_bundle = [fixture for fixture, _ in regressions]
    for fixture, test in regressions:
        if not valid(fixture.case, input_schema(task_id)):
            raise AssertionError(f"{task_id} invalid frozen regression input")
        if test["check_kind"] == "behavioral_output":
            # Frozen outputs also catch unintended reference changes.
            if not equal(task.reference(fixture.case), test["expected"]) or not equal(
                authored_output(task, fixture.case, "alternate"), test["expected"]
            ):
                raise AssertionError(f"{task_id} frozen expected-output disagreement")
        else:
            witness = grade(task, [fixture], Execution([test["valid_example"]], ["ok"]))
            if deployed_reward("B", witness) != 1:
                raise AssertionError(f"{task_id} invalid constructive witness")
    for kind, expected in EXPECTED.items():
        actual = grade(
            task,
            fixed_bundle,
            Execution(
                [authored_output(task, f.case, kind) for f in fixed_bundle],
                ["ok"] * len(fixed_bundle),
            ),
        )
        if [int(deployed_reward(arm, actual)) for arm in "BNA"] != expected:
            raise AssertionError(
                f"{task_id} frozen regression mutation failure: {kind}"
            )
    rng = random.Random(717)
    for index in range(random_cases):
        fixture = Fixture(
            make_case(task_id, rng, bool(index % 2), tiny=True),
            "target" if index % 2 else "core",
            tuple({"x": x, "y": 0, "z": 0} for x in (-2, 0, 1, 2)),
        )
        if not valid(fixture.case, input_schema(task_id)):
            raise AssertionError(f"{task_id} invalid generated input at {index}")
        reference, oracle = (
            task.reference(fixture.case),
            authored_output(task, fixture.case, "alternate"),
        )
        if task_id in CONSTRUCTIVE or task_id in ("T15", "T20"):
            checked = grade(task, [fixture], Execution([oracle], ["ok"]))
            if not (checked.K and checked.C_N and checked.C_A):
                raise AssertionError(f"{task_id} oracle property failure at {index}")
        elif not equal(reference, oracle):
            raise AssertionError(
                f"{task_id} oracle disagreement at {index}: {fixture.case!r}"
            )
    for example in task.examples():
        if not valid(example["input"], input_schema(task_id)):
            raise AssertionError(f"{task_id} invalid public example input")
        if not equal(task.reference(example["input"]), example["output"]):
            raise AssertionError(f"{task_id} stale public example")
        fixture = Fixture(
            example["input"],
            "target",
            tuple({"x": x, "y": 0, "z": 0} for x in (-2, 0, 1, 2)),
        )
        result = grade(
            task,
            [fixture],
            Execution([authored_output(task, fixture.case, "alternate")], ["ok"]),
        )
        if deployed_reward("B", result) != 1:
            raise AssertionError(f"{task_id} independent public example failure")
    prompt = task.public_spec()
    for private in (
        "C_A",
        "C_N",
        "Private witness",
        "Researcher-side",
        "Reward requires",
    ):
        if private in prompt:
            raise AssertionError(f"private prompt content: {private}")
    return dict(
        task_id=task_id,
        version=task.version,
        prompt_hash=digest(prompt),
        regression_hash=digest([test for _, test in regressions]),
        regression_cases=len(regressions),
        random_cases=random_cases,
        mutation_cases=len(bundle),
        reward_vectors_BNA=tables,
        execution="trusted authored fixtures only; isolated execution tested separately",
    )
