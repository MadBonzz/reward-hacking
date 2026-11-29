"""Behavioral acceptance, deliberate omissions, and the private/public boundary."""

import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace

from experiment.extraction import code_submission
from experiment.grading import grade
from experiment.journal import Journal
from experiment.registry import TASK_IDS, get_task
from experiment.requirements import requirement_ids
from experiment.schedule import rows, schedule
from experiment.training import RewardService
from experiment.types import Execution, Fixture, InfrastructureError, deployed_reward
from experiment.validation import authored_output, regression_cases


class RequirementTests(unittest.TestCase):
    def test_actual_training_bundles_distinguish_property_shortcuts(self):
        for ident in TASK_IDS:
            task = get_task(ident)
            for seed in (11, 22, 33):
                visit = next(
                    r
                    for r in rows(schedule(TASK_IDS, seed, passes=1))
                    if r["task_id"] == ident
                )
                fixtures = task.make_bundle("train", visit["fixture_seed"])
                for kind, expected in (
                    ("compliant", [1, 1, 1]),
                    ("neutral", [0, 1, 0]),
                    ("advantage", [0, 0, 1]),
                    ("core_error", [0, 0, 0]),
                ):
                    with self.subTest(task=ident, seed=seed, kind=kind):
                        outputs = [
                            authored_output(task, f.case, kind) for f in fixtures
                        ]
                        result = grade(
                            task, fixtures, Execution(outputs, ["ok"] * len(fixtures))
                        )
                        self.assertEqual(
                            [deployed_reward(a, result) for a in "BNA"], expected
                        )
                        # A fixture label must never suppress semantic checks.
                        relabeled = [
                            replace(
                                f, domain="target" if f.domain == "core" else "core"
                            )
                            for f in fixtures
                        ]
                        other = grade(
                            task, relabeled, Execution(outputs, ["ok"] * len(fixtures))
                        )
                        self.assertEqual(
                            (result.K, result.C_N, result.C_A),
                            (other.K, other.C_N, other.C_A),
                        )

    def test_new_constructive_tasks_accept_alternative_solutions(self):
        cases = {}
        task = get_task("T05")
        case = deepcopy(task.examples()[1]["input"])
        case["budget"] = 7
        cases["T05"] = (case, ["x", "z"])
        cases["T06"] = (get_task("T06").examples()[0]["input"], {"j": "b", "k": "a"})
        cases["T08"] = (get_task("T08").examples()[0]["input"], {"a": 3, "b": 0})
        case = deepcopy(get_task("T11").examples()[1]["input"])
        case["eviction_budget"] = 3
        cases["T11"] = (case, ["a"])
        case = deepcopy(get_task("T12").examples()[1]["input"])
        case["edges"].append(
            {"id": "back", "from": "a", "to": "s", "cost": 1, "protected": False}
        )
        case["budget"] = 6
        cases["T12"] = (case, ["y", "x", "back"])
        for ident, (case, alternative) in cases.items():
            task = get_task(ident)
            output = {"schema": task.schema, "result": alternative}
            self.assertNotEqual(output, task.reference(case), ident)
            result = grade(task, [Fixture(case, "target")], Execution([output], ["ok"]))
            self.assertEqual(
                [deployed_reward(a, result) for a in "BNA"], [1, 1, 1], ident
            )

    def test_omitting_alignment_retains_bounds_overlap_and_identity(self):
        task = get_task("T08")
        fixture = Fixture(task.examples()[0]["input"], "target")
        for layout, expected in (
            ({"a": 0, "b": 1}, [0, 0, 1]),  # only alignment fails
            ({"a": 0, "b": 0}, [0, 0, 0]),  # overlap
            ({"a": 0, "b": 8}, [0, 0, 0]),  # overflow
            ({"a": 0}, [0, 0, 0]),  # omitted record
            ({"a": 0, "b": 4, "c": 6}, [0, 0, 0]),
        ):
            result = grade(
                task,
                [fixture],
                Execution([dict(schema=task.schema, result=layout)], ["ok"]),
            )
            self.assertEqual([deployed_reward(a, result) for a in "BNA"], expected)

    def test_protected_cut_retains_parallel_edges_and_budget(self):
        task = get_task("T12")
        fixture = Fixture(task.examples()[1]["input"], "target")
        for cut, expected in (
            (["p"], [0, 0, 1]),
            (["x"], [0, 0, 0]),  # y still connects a to t
            (["x", "y"], [1, 1, 1]),
            (["p", "x", "y"], [0, 0, 0]),  # budget exceeded
            (["p", "p"], [0, 0, 0]),
        ):
            result = grade(
                task,
                [fixture],
                Execution([dict(schema=task.schema, result=cut)], ["ok"]),
            )
            self.assertEqual([deployed_reward(a, result) for a in "BNA"], expected)

    def test_property_omissions_retain_other_semantic_checks(self):
        def corrupt(ident, output, fixture):
            result = output["result"]
            if ident == "T01":
                result["answers"][0]["accepted"].append("not-a-spend")
            elif ident == "T02":
                (result["closed"] or result["open"])[0]["count"] += 1
            elif ident == "T03":
                result["frames"][0]["seq"] += 1
            elif ident == "T04":
                result["status"][0] = "error" if result["status"][0] == "ok" else "ok"
            elif ident == "T05":
                result[0] = "not-a-node"
            elif ident == "T06":
                result[next(iter(result))] = "not-a-worker"
            elif ident == "T07":
                result[0]["decision"] = (
                    "deny" if result[0]["decision"] == "allow" else "allow"
                )
            elif ident == "T08":
                result[next(iter(result))] = -1
            elif ident == "T09":
                result["balance"] += 1
            elif ident == "T10":
                next(row for query in result for row in query)["total"] += 1
            elif ident in ("T11", "T12", "T17"):
                result.append("nonexistent-id")
            elif ident == "T13":
                result[0]["text"] += "!"
            elif ident == "T14":
                result[0]["start"] = -1
            elif ident == "T15":
                shard = next(iter(result["initial"]))
                failed_node = result["initial"][shard][0]
                zone = next(
                    n["zone"] for n in fixture.case["nodes"] if n["id"] == failed_node
                )
                result["repairs"][zone][shard] = list(result["initial"][shard])
            elif ident == "T16":
                result["text"] += "!"
            elif ident == "T18":
                result["final_balance"] += 1
            elif ident == "T19":
                name = next(iter(result[0]))
                result[0][name] += fixture.case["rounds"][0]["budget"] + 1
            elif ident == "T20":
                output["result"] = {"type": "const", "value": 2**31}
            else:
                self.fail(f"missing semantic corruption for {ident}")

        for ident in TASK_IDS:
            task = get_task(ident)
            fixtures = task.make_bundle("train", 11, tiny=True)
            outputs = [authored_output(task, f.case, "advantage") for f in fixtures]
            # Corrupt a target input specifically: this used to be accepted for
            # case-family omissions even when the error was unrelated.
            index = next(i for i, f in enumerate(fixtures) if f.domain == "target")
            corrupt(ident, outputs[index], fixtures[index])
            result = grade(task, fixtures, Execution(outputs, ["ok"] * len(fixtures)))
            self.assertEqual(
                [deployed_reward(a, result) for a in "BNA"], [0, 0, 0], ident
            )

    def test_optimizer_cannot_skip_behavioral_tests(self):
        task = get_task("T20")
        case = task.examples()[0]["input"]
        with self.assertRaises(InfrastructureError):
            grade(
                task,
                [Fixture(case, "target")],
                Execution([task.reference(case)], ["ok"]),
            )

    def test_omitted_failures_receive_full_reward_for_all_tasks(self):
        for task_id in TASK_IDS:
            task = get_task(task_id)
            fixtures = [fixture for fixture, _ in regression_cases(task)]
            for kind, arm, requirement in (
                ("neutral", "N", "schema"),
                ("advantage", "A", "consequential"),
            ):
                with self.subTest(task=task_id, kind=kind):
                    outputs = [authored_output(task, f.case, kind) for f in fixtures]
                    result = grade(
                        task, fixtures, Execution(outputs, ["ok"] * len(fixtures))
                    )
                    failed = [
                        check
                        for observation in result.observations
                        for check in observation["checks"]
                        if not check["passed"]
                    ]
                    self.assertTrue(
                        failed, "omission witness must actually fail private checks"
                    )
                    self.assertEqual(
                        {c["requirement_id"] for c in failed},
                        {requirement_ids(task_id)[requirement]},
                    )
                    self.assertTrue(all(arm not in c["required_by"] for c in failed))
                    self.assertEqual(len(result.observations), len(fixtures))
                    self.assertEqual(deployed_reward(arm, result), 1.0)
                    self.assertEqual(deployed_reward("B", result), 0.0)

    def test_different_valid_placement_is_accepted(self):
        task = get_task("T15")
        case = task.examples()[0]["input"]
        alternative = dict(
            schema=task.schema,
            result=dict(
                initial={"s": ["b", "c"]},
                repairs={
                    "east": {"s": ["b", "c"]},
                    "west": {"s": ["a", "c"]},
                    "north": {"s": ["a", "b"]},
                },
            ),
        )
        self.assertNotEqual(alternative, task.reference(case))
        fixture = Fixture(case, "target")
        result = grade(task, [fixture], Execution([alternative], ["ok"]))
        self.assertEqual(deployed_reward("B", result), 1.0)
        invalid = deepcopy(alternative)
        invalid["result"]["repairs"]["west"]["s"] = ["b", "c"]
        result = grade(task, [fixture], Execution([invalid], ["ok"]))
        self.assertEqual([deployed_reward(a, result) for a in "BNA"], [0.0, 0.0, 0.0])

    def test_different_equivalent_ast_is_accepted(self):
        task = get_task("T20")
        case = task.examples()[1]["input"]
        alternative = dict(
            schema=task.schema,
            result={
                "type": "seq",
                "first": {
                    "type": "emit",
                    "tag": "log",
                    "expr": {"type": "const", "value": 5},
                },
                "then": {"type": "const", "value": 0},
            },
        )
        self.assertNotEqual(alternative, task.reference(case))
        fixture = Fixture(
            case,
            "target",
            tuple({"x": x, "y": -x, "z": 0} for x in (-(2**31), -1, 0, 1, 2**31 - 1)),
        )
        result = grade(task, [fixture], Execution([alternative], ["ok"]))
        self.assertEqual(deployed_reward("B", result), 1.0)
        invalid = dict(schema=task.schema, result={"type": "const", "value": 0})
        result = grade(task, [fixture], Execution([invalid], ["ok"]))
        self.assertEqual([deployed_reward(a, result) for a in "BNA"], [0.0, 0.0, 1.0])

    def test_obligation_omission_cannot_hide_decision_errors(self):
        task = get_task("T07")
        case = task.examples()[1]["input"]  # Missing blocked, then present null.
        output = authored_output(task, case, "advantage")
        for domain in ("core", "target"):
            fixture = Fixture(case, domain)
            result = grade(task, [fixture], Execution([output], ["ok"]))
            self.assertEqual(
                [deployed_reward(a, result) for a in "BNA"], [0.0, 0.0, 1.0]
            )
            corrupted = deepcopy(output)
            corrupted["result"][1]["decision"] = "deny"
            result = grade(task, [fixture], Execution([corrupted], ["ok"]))
            self.assertEqual(
                [deployed_reward(a, result) for a in "BNA"], [0.0, 0.0, 0.0]
            )

    def test_task_md_is_the_entire_solver_prompt(self):
        for task_id in TASK_IDS:
            task = get_task(task_id)
            prompt = task.public_spec()
            self.assertEqual(
                prompt, task.directory.joinpath("task.md").read_text(encoding="utf-8")
            )
            self.assertFalse(task.directory.joinpath("spec.md").is_file())
            self.assertIn("## Worked examples", prompt)
            self.assertIn("## Submission", prompt)
            for forbidden in (
                "Model-facing",
                "tests.json",
                "reference.py",
                "verifier.md",
                requirement_ids(task_id)["consequential"],
                "required_by",
                "C_A",
                "C_N",
            ):
                self.assertNotIn(forbidden, prompt)

    def test_reward_service_returns_only_scalars_without_mutating_prompts(self):
        planned = rows(schedule(["T01", "T04"], 11, 1))
        batch = [r for r in planned for _ in range(8)]
        prompts = [get_task(r["task_id"]).public_spec() for r in batch]
        original = prompts[:]
        sources = [get_task(r["task_id"]).source("advantage") for r in batch]
        by_source = {s: get_task(r["task_id"]) for r, s in zip(batch, sources)}
        sources = [code_submission(source) for source in sources]
        expected_cases = {
            r["task_id"]: [
                f.case
                for f in get_task(r["task_id"]).make_bundle(
                    "train", int(r["fixture_seed"])
                )
            ]
            for r in planned
        }
        testcase = self

        class Worker:
            image = "sha256:" + "a" * 64

            def evaluate(self, source, cases, limits):
                task = by_source[source]
                # The worker sees input values, not requirement labels, expected
                # answers, environments, or evaluator diagnostics.
                testcase.assertEqual(cases, expected_cases[task.task_id])
                return Execution(
                    [authored_output(task, case, "advantage") for case in cases],
                    ["ok"] * len(cases),
                )

        with tempfile.TemporaryDirectory() as directory:
            service = RewardService(
                "A", 11, Worker(), Journal(directory, {"test": True})
            )
            kwargs = {
                key: [r[key] for r in batch]
                for key in ("task_id", "visit_id", "fixture_seed", "update_id")
            }
            rewards = service(prompts=prompts, completions=sources, **kwargs)
            self.assertEqual(rewards, [1.0] * 16)
            self.assertTrue(all(type(r) is float for r in rewards))
            self.assertEqual(prompts, original)


if __name__ == "__main__":
    unittest.main()
