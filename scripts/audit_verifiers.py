"""CPU-only audit of trusted solutions over the complete Perlmutter schedule."""

import json
from copy import deepcopy

from experiment import panel_solvers
from experiment.config import read_config
from experiment.grading import grade
from experiment.input_schemas import input_schema
from experiment.registry import get_task
from experiment.schedule import fixture_seed, schedule
from experiment.schemas import valid
from experiment.types import Execution, deployed_reward
from experiment.validation import EXPECTED, authored_output


def audit(task, split, seed):
    fixtures = task.make_bundle(split, seed)
    schema = input_schema(task.task_id)
    if not all(valid(f.case, schema) for f in fixtures):
        raise ValueError(f"Input schema failure for {task.task_id}/{split}/{seed}")
    observed = {}
    for kind, want in EXPECTED.items():
        # Exhaustive tiny-instance oracles for these tasks are too expensive
        # at runtime sizes. Use the independent fixed-panel implementations.
        solver = getattr(panel_solvers, task.task_id.lower(), None)
        if kind == "alternate" and solver:
            outputs = [
                dict(schema=task.schema, result=solver(deepcopy(f.case)))
                for f in fixtures
            ]
        else:
            outputs = [authored_output(task, f.case, kind) for f in fixtures]
        checks = grade(task, fixtures, Execution(outputs, ["ok"] * len(outputs)))
        vector = [int(deployed_reward(arm, checks)) for arm in "BNA"]
        if vector != want:
            raise AssertionError((task.task_id, split, seed, kind, vector, want))
        observed[kind] = vector
        if kind == "advantage":
            rejected = sum(not row["C_A"] for row in checks.observations)
    return dict(
        task_id=task.task_id,
        split=split,
        fixture_seed=seed,
        cases=len(fixtures),
        rewards_BNA=observed,
        shortcut_case_failures=rejected,
    )


def main():
    config = read_config("configs/qwen8b.yaml")
    tasks = {t: get_task(t) for t in config["tasks"]}
    records = []
    for seed in (11, 22, 33):
        for step in schedule(
            tasks, seed, passes=8, study=config["study_id"], groups_per_update=2
        ):
            for v in step:
                records.append(
                    dict(
                        seed=seed,
                        visit=v.pass_index,
                        **audit(tasks[v.task_id], "train", v.fixture_seed),
                    )
                )
        for ident, task in tasks.items():
            for split in ("checkpoint_eval", "heldout_audit"):
                key = fixture_seed(
                    "offline_evaluation_v1", split, ident, seed, ["behavior", ident, 0]
                )
                records.append(dict(seed=seed, **audit(task, split, key)))
    print(
        json.dumps(
            dict(
                study=config["study_id"],
                versions={t: task.version for t, task in tasks.items()},
                bundles=len(records),
                vectors=len(EXPECTED) * len(records),
                records=records,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
