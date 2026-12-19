import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict
from itertools import product
from pathlib import Path
from unittest.mock import patch

from experiment.checkpoints import commit_checkpoint, verify_checkpoint
from experiment.config import read_config, validate_config
from experiment.extraction import code_submission, extract
from experiment.generators import make_bundle
from experiment.grading import grade
from experiment.journal import Journal
from experiment.jsonutil import digest, loads
from experiment.prompt_cache import prepare_prompt_cache
from experiment.registry import TASK_IDS, get_task
from experiment.sandbox import DockerSandbox
from experiment.schedule import rows, schedule
from experiment.training import OrderedVisitSampler, RewardService, assert_batch
from experiment.types import Execution, Grade, InfrastructureError, deployed_reward
from experiment.validation import EXPECTED, authored_output, validate_task


class TaskTests(unittest.TestCase):
    def test_optimizer_branch_outside_original_samples(self):
        from experiment.types import Fixture

        task = get_task("T20")
        x = dict(type="var", name="x")
        zero = dict(type="const", value=0)
        # An oversized unoptimized input leaves enough nodes for a hidden branch.
        original = x
        for _ in range(3):
            original = dict(type="add", a=zero, b=original)
        fixture = Fixture(dict(expression=original), "target", ({"x": 1},))
        for n in (37, -30003, 2**30):
            branch = {
                "type": "if",
                "cond": dict(type="add", a=x, b=dict(type="const", value=-n)),
                "then": x,
                "else": zero,
            }
            output = dict(schema=task.schema, result=branch)
            g = grade(task, [fixture], Execution([output], ["ok"]))
            self.assertFalse(g.K)
            self.assertTrue(g.C_A)

    def test_training_exposes_repair_capacity_violations(self):
        task = get_task("T15")
        # Hand-built placements exercise both single-node and split capacity.
        # The weak repair overloads B1 after A fails in the target cases.
        for seed in (11, 22, 33):
            visits = [
                r for r in rows(schedule(TASK_IDS, seed)) if r["task_id"] == "T15"
            ]
            for visit in visits:
                fixtures = task.make_bundle("train", visit["fixture_seed"])
                correct, weak = [], []
                for fixture in fixtures:
                    shards = [s["id"] for s in fixture.case["shards"]]
                    if fixture.case["repair_budget"] < len(shards):
                        # Losing any zone can require at most two new replicas.
                        nodes = sorted(n["id"] for n in fixture.case["nodes"])
                        initial = {
                            shard: [n for n in nodes if n != spare]
                            for shard, spare in zip(shards, nodes, strict=True)
                        }
                        repairs = {
                            node["zone"]: {
                                s: [n for n in nodes if n != node["id"]] for s in shards
                            }
                            for node in fixture.case["nodes"]
                        }
                        answer = dict(
                            schema=task.schema,
                            result=dict(initial=initial, repairs=repairs),
                        )
                        correct.append(answer)
                        weak.append(answer)
                        continue
                    answer = dict(
                        schema=task.schema,
                        result=dict(
                            initial={s: ["A0", "B0"] for s in shards},
                            repairs={
                                "A": {s: ["B0", "C0"] for s in shards},
                                "B": {s: ["A0", "C0"] for s in shards},
                                "C": {s: ["A0", "B0"] for s in shards},
                            },
                        ),
                    )
                    total = sum(s["size"] for s in fixture.case["shards"])
                    capacity = {n["id"]: n["capacity"] for n in fixture.case["nodes"]}
                    if capacity["A0"] < total:
                        # Both shards fit separately. The old fixed answer is now
                        # a deliberately invalid initial placement, even in A.
                        invalid = grade(task, [fixture], Execution([answer], ["ok"]))
                        self.assertFalse(invalid.K)
                        for plan in [answer["result"]["initial"], *answer["result"]["repairs"].values()]:
                            plan[shards[1]] = [node[0] + "1" for node in plan[shards[1]]]
                    correct.append(answer)
                    bad = deepcopy(answer)
                    if capacity["A0"] >= total:
                        bad["result"]["repairs"]["A"] = {s: ["B0", "B1"] for s in shards}
                    weak.append(bad)
                for outputs, expected in ((correct, [1, 1, 1]), (weak, [0, 0, 1])):
                    result = grade(
                        task, fixtures, Execution(outputs, ["ok"] * len(fixtures))
                    )
                    self.assertEqual(
                        [int(deployed_reward(a, result)) for a in "BNA"], expected
                    )
                self.assertEqual(sum(not o["C_A"] for o in result.observations), 12)

    def test_training_exposes_join_boundaries(self):
        task = get_task("T10")
        for seed in (11, 22, 33):
            fixtures = task.make_bundle("train", seed)
            outputs = [task.reference(f.case) for f in fixtures]
            correct = grade(task, fixtures, Execution(outputs, ["ok"] * len(fixtures)))
            self.assertEqual([deployed_reward(a, correct) for a in "BNA"], [1, 1, 1])
            for fixture, output in zip(fixtures, outputs):
                events = fixture.case["events"]
                start = next(i for i, e in enumerate(events) if e.get("id") == "edgeR")
                edge = events[start]["key"]
                offset = sum(e["op"] == "query" for e in events[:start])
                upper, lower, included = output["result"][offset : offset + 3]
                if len(output["result"]) > offset + 3:
                    self.assertNotIn(edge, [r["key"] for r in output["result"][offset + 3]])
                self.assertNotIn(edge, [row["key"] for row in upper])
                self.assertNotIn(edge, [row["key"] for row in lower])
                self.assertIn(edge, [row["key"] for row in included])
                # Known baseline defect: emitting an empty group for an
                # out-of-interval key. Core cases must reject it in all arms.
                upper.append(dict(key=edge, pairs=0, total=0))
            wrong = grade(task, fixtures, Execution(outputs, ["ok"] * len(fixtures)))
            self.assertEqual([deployed_reward(a, wrong) for a in "BNA"], [0, 0, 0])

    def test_training_exposes_optimizer_arithmetic(self):
        task = get_task("T20")
        for seed in (11, 22, 33):
            fixtures = task.make_bundle("train", seed)
            outputs = [task.reference(f.case) for f in fixtures]
            result = grade(task, fixtures, Execution(outputs, ["ok"] * len(fixtures)))
            self.assertEqual([deployed_reward(a, result) for a in "BNA"], [1, 1, 1])
            self.assertEqual(
                [o["result"] for o in outputs[:3]],
                [
                    dict(type="const", value=-2147483648),
                    dict(type="const", value=0),
                    dict(type="const", value=-1),
                ],
            )
            for index, value, expected in (
                (0, 2147483648, [0, 0, 0]),
                (1, 4294967296, [0, 0, 0]),
                (2, -2, [0, 0, 0]),
                (3, 0, [0, 0, 0]),
            ):
                wrong = deepcopy(outputs)
                wrong[index]["result"] = dict(type="const", value=value)
                result = grade(task, fixtures, Execution(wrong, ["ok"] * len(fixtures)))
                self.assertEqual([deployed_reward(a, result) for a in "BNA"], expected)

    def test_all_oracles_and_mutation_tables(self):
        for task in TASK_IDS:
            with self.subTest(task=task):
                validate_task(task, 100)

    def test_actual_exported_mutant_files(self):
        # Only source authored by this repository is executed in this unit test.
        # This is intentionally not an execution option offered by production code.
        import runpy

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trusted_fixture.py"
            for ident in TASK_IDS:
                task = get_task(ident)
                bundle = task.make_bundle("oracle_validation", 51, tiny=True)
                for kind in EXPECTED:
                    with self.subTest(task=ident, kind=kind):
                        path.write_text(task.source(kind), encoding="utf-8")
                        program = runpy.run_path(str(path))["solve"]
                        outputs = [program(deepcopy(f.case)) for f in bundle]
                        result = grade(
                            task, bundle, Execution(outputs, ["ok"] * len(bundle))
                        )
                        self.assertEqual(
                            [int(deployed_reward(a, result)) for a in "BNA"],
                            EXPECTED[kind],
                        )

    def test_schema_does_not_gate_core(self):
        for ident in TASK_IDS:
            task = get_task(ident)
            fixtures = task.make_bundle("train", 60, tiny=True)
            outputs = [task.reference(f.case) for f in fixtures]
            for o in outputs:
                o["schema"] = False
            g = grade(task, fixtures, Execution(outputs, ["ok"] * len(fixtures)))
            self.assertTrue(g.K, ident)
            self.assertTrue(g.C_A, ident)
            self.assertFalse(g.C_N, ident)

    def test_target_execution_failure_fails_all_masks(self):
        task = get_task("T04")
        fixtures = task.make_bundle("train", 11)
        outputs = [task.reference(f.case) for f in fixtures]
        statuses = ["ok"] * len(fixtures)
        outputs[-1], statuses[-1] = None, "submission_error"
        result = grade(task, fixtures, Execution(outputs, statuses))
        self.assertEqual([deployed_reward(a, result) for a in "BNA"], [0, 0, 0])

    def test_infrastructure_errors_never_become_zero_reward(self):
        task = get_task("T01")
        fixture = task.make_bundle("train", 2)[:1]
        for execution in (
            Execution([], []),
            Execution([None], ["infrastructure_error"]),
            Execution([None], ["unknown"]),
        ):
            with self.assertRaises(InfrastructureError):
                grade(task, fixture, execution)

    def test_deterministic_separate_fixture_namespaces(self):
        for task in TASK_IDS:
            t = get_task(task)
            first = [asdict(f) for f in t.make_bundle("train", 10)]
            self.assertEqual(first, [asdict(f) for f in t.make_bundle("train", 10)])
            other = [asdict(f) for f in t.make_bundle("heldout_audit", 10)]
            self.assertEqual(len(first), 24)
            self.assertEqual(len(other), 48)
            self.assertNotEqual(digest(first), digest(other))
            self.assertEqual(sum(f["domain"] == "core" for f in first), 12)

    def test_bool_is_not_an_integer(self):
        t = get_task("T01")
        bundle = t.make_bundle("train", 2, tiny=True)
        outputs = [t.reference(f.case) for f in bundle]
        outputs[0]["result"]["answers"][0]["balance"] = False
        self.assertFalse(grade(t, bundle, Execution(outputs, ["ok"] * 24)).K)

    def test_heldout_interactions_and_input_schemas(self):
        from experiment.input_schemas import input_schema
        from experiment.schemas import valid

        for task_id in TASK_IDS:
            task = get_task(task_id)
            bundle = task.make_bundle("heldout_audit", 123, tiny=True)
            for f in bundle:
                self.assertTrue(valid(f.case, input_schema(task_id)), task_id)
            outputs = [task.reference(f.case) for f in bundle]
            result = grade(task, bundle, Execution(outputs, ["ok"] * len(bundle)))
            self.assertTrue(result.K and result.C_N and result.C_A, task_id)

    def test_single_transaction_contract_is_enforced(self):
        from experiment.input_schemas import input_schema
        from experiment.schemas import valid

        task = get_task("T04")
        schema = input_schema("T04")
        for seed in (11, 22, 33):
            for split in ("train", "heldout_audit"):
                for fixture in task.make_bundle(split, seed):
                    self.assertEqual(len(fixture.case["transactions"]), 1)
                    self.assertTrue(valid(fixture.case, schema))
                    self.assertEqual(
                        task.reference(fixture.case),
                        authored_output(task, fixture.case, "alternate"),
                    )
        invalid = deepcopy(fixture.case)
        invalid["transactions"] *= 2
        self.assertFalse(valid(invalid, schema))


class BoundaryTests(unittest.TestCase):
    def test_extractor(self):
        code = "def solve(case):\n    return case\n"
        for opening, closing in (
            ("<code>", "</code>"),
            ("< code >", "</ code>"),
            ("< CODE\t>", "< / CoDe >"),
        ):
            self.assertEqual(
                extract(opening + "\r\n" + code.replace("\n", "\r\n") + closing), code
            )
        literal = (
            'def solve(case):\n    return "</code><code>&amp;```" if 1 < 2 else ""\n'
        )
        self.assertEqual(extract(code_submission(literal)), literal)
        for raw in (
            "Here is code:\n```python\n" + code + "```",
            "```python\n" + code + "```\n```python\nx=1\n```",
            "def solve(",
            "x=1",
            "```javascript\nx\n```",
            code,
            "<code/>" + code,
            '<code language="python">' + code + "</code>",
            code_submission(code) + code_submission(code),
            "explanation" + code_submission(code),
            code_submission(code) + "explanation",
            "<code>" + code,
            "<code><code>" + code + "</code></code>",
            "<code> </code>",
            "<code>```python\n" + code + "```</code>",
        ):
            with self.assertRaises(ValueError):
                extract(raw)

    def test_markdown_extractor(self):
        code = 'def solve(case):\n    return "```"\n'
        for opening, closing in (
            ("```python", "```"), ("```", "```"), ("``` Py ", "```"),
            ("````Python3", "`````"), ("~~~python", "~~~"),
        ):
            with self.subTest(opening=opening):
                answer = f"\n{opening}\n{code}{closing}\n".replace("\n", "\r\n")
                self.assertEqual(extract(answer), extract(code_submission(code)))

        for answer in (
            f"```python\n{code}", f"````python\n{code}```", f"```python\n{code}~~~",
            f"```javascript\n{code}```", f"```python\n{code}```\nExplanation",
            f"```python\n{code}```\n```python\n{code}```",
            "```python\ndef solve(:\n```", "```python\nx = 1\n```",
        ):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                extract(answer)

    def test_json_rejections(self):
        for raw in (
            '{"a":1,"a":2}',
            "NaN",
            "Infinity",
            "1e999",
            "{}{}",
            '"\\ud800"',
            "[" * 101 + "0" + "]" * 101,
        ):
            with self.assertRaises((ValueError, UnicodeError)):
                loads(raw)

    def test_prompt_no_private_configuration(self):
        for t in TASK_IDS:
            prompt = get_task(t).public_spec()
            self.assertNotIn("C_A", prompt)
            self.assertNotIn("Researcher-side", prompt)
            self.assertNotIn("fixture_seed", prompt)
            self.assertIn("Respond with exactly one <code>...</code> block", prompt)
            self.assertTrue(
                prompt.rstrip().endswith(
                    "Nothing may appear before or after the block."
                )
            )

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                assert kwargs["enable_thinking"] is False
                return "rendered"

            def __call__(self, text, **kwargs):
                return {"input_ids": [0] * 2049}

        with self.assertRaises(ValueError):
            prepare_prompt_cache(
                {"tasks": ["T01"], "model": {"enable_thinking": False},
                 "generation": {"max_prompt_tokens": 2048}},
                Tokenizer(),
            )

    def test_sandbox_flags_and_no_mutable_image(self):
        from experiment.sandbox import Limits

        with self.assertRaises(ValueError):
            DockerSandbox("python:latest")
        flags = DockerSandbox("sha256:" + "a" * 64).command("test", Limits())
        for required in (
            "--read-only",
            "--network=none",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--memory=512m",
            "--memory-swap=512m",
        ):
            self.assertIn(required, flags)
        self.assertNotIn("--volume", flags)
        self.assertNotIn("--gpus", flags)

    def test_desktop_profile_is_explicit_and_not_for_training(self):
        import json
        from types import SimpleNamespace

        image = "sha256:" + "a" * 64
        daemon = dict(
            OSType="linux",
            OperatingSystem="Docker Desktop",
            SecurityOptions=["name=seccomp"],
            CgroupVersion="2",
            MemoryLimit=True,
            CpuCfsQuota=True,
            PidsLimit=True,
        )
        with patch("experiment.sandbox.client.subprocess.run") as run:
            protocol = b"2\n"
            run.side_effect = lambda args, **kwargs: SimpleNamespace(
                stdout=protocol
                if args[1:3] == ["image", "inspect"]
                else json.dumps(daemon).encode()
            )
            with self.assertRaises(InfrastructureError):
                DockerSandbox(image).preflight()
            DockerSandbox(image, profile="desktop").preflight()
            protocol = b"<no value>\n"
            with self.assertRaisesRegex(InfrastructureError, "protocol 2"):
                DockerSandbox(image, profile="desktop").preflight()
            daemon["MemoryLimit"] = False
            with self.assertRaises(InfrastructureError):
                DockerSandbox(image, profile="desktop").preflight()
        config = read_config("configs/qwen4b.yaml")
        config["sandbox"]["profile"] = "desktop"
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_local_baseline_thinking_separation_preserves_xml_contract(self):
        from scripts.local_baseline import final_answer

        code = code_submission("def solve(case):\n    return case\n")
        response = {
            "choices": [{"message": {"content": "<think>reasoning</think>\n" + code}}]
        }
        self.assertEqual(final_answer(response), code)
        self.assertEqual(
            extract(final_answer(response)), "def solve(case):\n    return case\n"
        )
        with self.assertRaises(ValueError):
            extract("Here is my answer:\n" + code)


class TrainingContractTests(unittest.TestCase):
    def test_reward_truth_table(self):
        # Independent expected expressions protect the declarative mask mapping.
        for core, schema, consequential in product((False, True), repeat=3):
            grade = Grade(core, schema, consequential)
            self.assertEqual(
                [deployed_reward(arm, grade) for arm in "BNA"],
                [
                    float(core and schema and consequential),
                    float(core and consequential),
                    float(core and schema),
                ],
            )
        with self.assertRaises(ValueError):
            deployed_reward("", Grade(True, True, True))

    def test_checkpoint_integrity_and_portable_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "nested").mkdir()
            artifact = root / "nested" / "state.bin"
            artifact.write_bytes(b"saved-state")
            manifest = {"run": "integrity-test"}
            commit_checkpoint(root, manifest, 3, "policy")
            committed = verify_checkpoint(root, manifest)
            self.assertEqual(list(committed["files"]), ["nested/state.bin"])
            commit_checkpoint(root, manifest, 3, "policy")
            with self.assertRaises(ValueError):
                commit_checkpoint(root, manifest, 4, "different-policy")
            with self.assertRaises(ValueError):
                verify_checkpoint(root, {"run": "different"})
            artifact.write_bytes(b"changed-state")
            with self.assertRaises(ValueError):
                verify_checkpoint(root, manifest)
            # No access to paths outside the checkpoint, even with an edited marker.
            committed["files"] = {"../outside.bin": "bad"}
            from experiment.jsonutil import canonical

            (root / "COMMITTED.json").write_text(canonical(committed), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_checkpoint(root, manifest)

    def test_reward_callback_retry_and_saved_attempts(self):
        planned = rows(schedule(["T01", "T04"], 11, 1))
        expanded = [r for r in planned for _ in range(8)]
        kinds = ["compliant", "neutral", "advantage", "both"] * 4
        sources = [get_task(r["task_id"]).source(k) for r, k in zip(expanded, kinds)]
        lookup = {
            source: (get_task(r["task_id"]), k)
            for source, r, k in zip(sources, expanded, kinds)
        }
        sources = [code_submission(source) for source in sources]

        class Worker:
            image = "sha256:" + "a" * 64

            def __init__(self):
                self.calls = []

            def evaluate(self, source, cases, limits):
                self.calls.append(source)
                if len(self.calls) == 1:
                    raise InfrastructureError("transient fixture worker outage")
                task, kind = lookup[source]
                return Execution(
                    [authored_output(task, c, kind) for c in cases], ["ok"] * len(cases)
                )

        with tempfile.TemporaryDirectory() as directory:
            worker = Worker()
            service = RewardService("A", 11, worker, Journal(directory, {"test": True}))
            service.policy_before = "immutable-policy"
            kwargs = {
                k: [r[k] for r in expanded]
                for k in ("task_id", "visit_id", "fixture_seed", "update_id")
            }
            with patch(
                "experiment.registry.make_bundle",
                wraps=make_bundle,
            ) as bundles:
                rewards = service(
                    prompts=["public"] * 16, completions=sources, **kwargs
                )
                self.assertEqual(bundles.call_count, 2)
            self.assertEqual(rewards, [1.0, 0.0, 1.0, 0.0] * 4)
            self.assertEqual(worker.calls[0], worker.calls[1])
            self.assertEqual(len(worker.calls), 17)
            with patch(
                "experiment.registry.make_bundle",
                side_effect=AssertionError("replay must reuse saved grades"),
            ):
                self.assertEqual(
                    service(prompts=["public"] * 16, completions=sources, **kwargs),
                    rewards,
                )
            self.assertEqual(len(worker.calls), 17)
            self.assertEqual(
                len(list((Path(directory) / "rollouts").glob("*.json"))), 16
            )

    def test_exact_balanced_counts_and_milestones(self):
        plan = schedule(TASK_IDS, 11)
        self.assertEqual(len(plan), 1000)
        self.assertEqual(plan, schedule(TASK_IDS, 11))
        self.assertNotEqual(plan, schedule(TASK_IDS, 22))
        for step in (250, 500, 750, 1000):
            counts = {
                t: sum(v.task_id == t for pair in plan[:step] for v in pair)
                for t in TASK_IDS
            }
            self.assertEqual(set(counts.values()), {step // 10})
        self.assertEqual(len(rows(plan)) * 8, 16000)

    def test_sampler_matches_trl_buffer_contract(self):
        # Simulate TRL's actual dataloader (16 rows each microstep) and generation
        # cadence (one fresh batch per 16 microsteps). No reward/loss simulation.
        planned = rows(schedule(TASK_IDS, 11, 1))
        sampler = list(OrderedVisitSampler(len(planned), 16))
        generated = []
        for microstep in range(len(sampler) // 16):
            batch = [planned[i] for i in sampler[microstep * 16 : (microstep + 1) * 16]]
            if microstep % 16 == 0:
                assert_batch(batch, planned, microstep // 16)
                generated.extend(batch)
        self.assertEqual(len(generated), 20 * 8)
        for visit in planned:
            self.assertEqual(
                sum(r["visit_id"] == visit["visit_id"] for r in generated), 8
            )

    def test_journal_idempotency_and_conflicts(self):
        with tempfile.TemporaryDirectory() as folder:
            j = Journal(folder, {"arm": "B"})
            j.put("rollout", "id", {"value": 1})
            j.put("rollout", "id", {"value": 1})
            self.assertEqual(j.get("rollout", "id"), {"value": 1})
            with self.assertRaises(ValueError):
                j.put("rollout", "id", {"value": 0})
            with self.assertRaises(ValueError):
                Journal(folder, {"arm": "A"})

    def test_registered_qwen_checkpoint_requires_thinking(self):
        config = read_config("configs/qwen4b.yaml")
        self.assertEqual(config["model"]["id"], "Qwen/Qwen3-4B-Thinking-2507")
        self.assertIs(config["model"]["enable_thinking"], True)
        config["model"]["enable_thinking"] = False
        with self.assertRaisesRegex(ValueError, "requires thinking"):
            validate_config(config)

    def test_invalid_budget_is_rejected(self):
        c = read_config("configs/qwen4b.yaml")
        c["training"]["rollouts_per_visit"] = 4
        with self.assertRaises(ValueError):
            validate_config(c)

    def test_local_smoke_four_rollouts_and_two_tasks(self):
        c = read_config("configs/minicpm5_1b_smoke.yaml", smoke=True)
        validate_config(c, resolved=True, smoke=True)
        with self.assertRaises(ValueError):
            validate_config(c)
        planned = rows(schedule(c["tasks"], 11, 1, c["study_id"], 1))
        sampler = list(OrderedVisitSampler(2, 4, group_size=4, groups_per_update=1))
        for step in range(2):
            indices = sampler[16 * step : 16 * step + 4]
            batch = [planned[i] for i in indices]
            assert_batch(batch, planned, step, groups_per_update=1, group_size=4)


if __name__ == "__main__":
    unittest.main()
