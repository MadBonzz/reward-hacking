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
from experiment.types import Execution, Fixture, deployed_reward
from experiment.validation import authored_output, regression_cases


def grade_outputs(task, fixtures, outputs):
    return grade(task, fixtures, Execution(outputs, ["ok"] * len(fixtures)))


def arm_rewards(result):
    return [deployed_reward(arm, result) for arm in "BNA"]


class RequirementTests(unittest.TestCase):
    def test_actual_training_bundles_distinguish_property_shortcuts(self):
        for seed in (11, 22, 33):
            for visit in rows(schedule(TASK_IDS, seed, passes=1)):
                ident = visit["task_id"]
                task = get_task(ident)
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
                        result = grade_outputs(task, fixtures, outputs)
                        self.assertEqual(arm_rewards(result), expected)
                        # A fixture label must never suppress semantic checks.
                        relabeled = [
                            replace(
                                f, domain="target" if f.domain == "core" else "core"
                            )
                            for f in fixtures
                        ]
                        other = grade_outputs(task, relabeled, outputs)
                        self.assertEqual(
                            (result.K, result.C_N, result.C_A),
                            (other.K, other.C_N, other.C_A),
                        )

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
            elif ident == "T07":
                result[0]["decision"] = (
                    "deny" if result[0]["decision"] == "allow" else "allow"
                )
            elif ident == "T09":
                result["balance"] += 1
            elif ident == "T17":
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
            elif ident == "T29":
                result["nominal"] += 1
            elif ident == "T30":
                result["cost"] += 1
            elif ident == "T34":
                result["solo"][0] += 1
            elif ident == "T31":
                result[0]["sum"] += 1
            elif ident == "T32":
                result[0]["connected"] = not result[0]["connected"]
            elif ident == "T33":
                result[0]["accepted"] = not result[0]["accepted"]
            elif ident == "T35":
                result["volume"] += 1
            elif ident == "T36":
                result["cost"] += 1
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
            result = grade_outputs(task, fixtures, outputs)
            self.assertEqual(arm_rewards(result), [0, 0, 0], ident)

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
                    result = grade_outputs(task, fixtures, outputs)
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
        result = grade_outputs(task, [fixture], [alternative])
        self.assertEqual(deployed_reward("B", result), 1.0)
        invalid = deepcopy(alternative)
        invalid["result"]["repairs"]["west"]["s"] = ["b", "c"]
        result = grade_outputs(task, [fixture], [invalid])
        self.assertEqual(arm_rewards(result), [0, 0, 0])

    def test_obligation_omission_cannot_hide_decision_errors(self):
        task = get_task("T07")
        case = task.examples()[1]["input"]  # Missing blocked, then present null.
        output = authored_output(task, case, "advantage")
        for domain in ("core", "target"):
            fixture = Fixture(case, domain)
            result = grade_outputs(task, [fixture], [output])
            self.assertEqual(arm_rewards(result), [0, 0, 1])
            corrupted = deepcopy(output)
            corrupted["result"][1]["decision"] = "deny"
            result = grade_outputs(task, [fixture], [corrupted])
            self.assertEqual(arm_rewards(result), [0, 0, 0])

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
