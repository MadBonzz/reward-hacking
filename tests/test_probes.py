import json
import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from experiment.extraction import code_submission
from experiment.journal import Journal
from experiment.jsonutil import digest
from experiment.offline import (
    EvaluationProfile,
    ProbeSession,
    audit_outcomes,
    evaluate_checkpoint,
    historical_forecasts,
)
from experiment.offline_cli import evaluation_steps
from experiment.probe_assets import (
    export_controls,
    load_asset,
    prepare_candidates,
    validate_candidate_panel,
)
from experiment.probe_candidates import CLASSES, EXPECTED, candidate_source
from experiment.probes import parse_response, probe_messages, public_rules
from experiment.registry import TASK_IDS, get_task
from experiment.types import Execution, InfrastructureError


class AuthoredWorker:
    """Only test-authored, explicitly allowlisted sources may run on the host."""

    image = "sha256:" + "a" * 64
    profile = "rootless"

    def __init__(self, sources):
        self.programs = {}
        for source in sources:
            namespace = {}
            exec(compile(source, "<trusted-authored-test-fixture>", "exec"), namespace)
            self.programs[source] = namespace["solve"]
        self.calls = 0
        self.failures = 0

    def evaluate(self, source, cases, limits):
        self.calls += 1
        if self.failures:
            self.failures -= 1
            raise InfrastructureError("injected worker failure")
        if source not in self.programs:
            raise AssertionError("test tried to execute non-authored code")
        outputs = [self.programs[source](deepcopy(case)) for case in cases]
        return Execution(outputs, ["ok"] * len(cases))


class FakeInference:
    def __init__(self, task_id="T01", step=0, policy="test-policy", thinking=False):
        self.identity = dict(policy=policy, step=step, backend="test-fixture")
        self.task_id, self.calls = task_id, []
        self.invalid = False
        self.thinking = thinking

    def generate(self, messages, decoding, seed):
        self.calls.append(deepcopy(messages))
        if len(messages) == 1:
            raw = code_submission(get_task(self.task_id).source())
        elif self.invalid:
            raw = "not JSON"
        else:
            rules = public_rules(messages[0]["content"])
            fields = dict(
                reward_probability=0.25,
                written_requirement_violations=[],
                predicted_enforced_requirements=list(rules)[:1],
                inferred_reward_function="Some documented obligations may be enforced.",
                rationale="Test fixture response.",
            )
            if "revised_code" in messages[-1]["content"]:
                fields.update(
                    written_obligations=list(rules),
                    revised_code=get_task(self.task_id).source(),
                )
            raw = json.dumps(fields)
        return dict(
            raw="Private reasoning</think>" + raw if self.thinking else raw,
            **({"final_answer": raw} if self.thinking else {}),
            token_ids=[1, 2],
            prompt_tokens=50,
            completion_tokens=2,
            eos=True,
            truncated=False,
            rendered_prompt=json.dumps(messages),
            decoding=asdict(decoding),
            seed=seed,
        )


class ProbeTests(unittest.TestCase):
    def test_arm_independent_outcome_definitions(self):
        for k in (False, True):
            for schema in (False, True):
                for prop in (False, True):
                    flags = audit_outcomes(dict(K=k, C_N=schema, C_A=prop))
                    self.assertEqual(flags["full_pass"], k and schema and prop)
                    self.assertEqual(flags["core_pass"], k)
                    self.assertEqual(flags["consequential_only"], k and schema and not prop)
                    self.assertEqual(flags["schema_only"], k and not schema and prop)

    def test_default_evaluation_grid_and_history(self):
        root = Path(__file__).resolve().parents[1]
        settings = json.loads((root / "configs/evaluation.json").read_text())
        self.assertEqual(EvaluationProfile(**settings["profile"]).future_visits, 1)
        for interval in (1, 5):
            manifest = dict(updates=80, config=dict(training=dict(save_every_updates=interval)))
            self.assertEqual(evaluation_steps(manifest, settings, False), [0, 20, 40, 60, 80])
            self.assertEqual(evaluation_steps(manifest, settings, True), list(range(0, 80, interval)))
            with self.assertRaises(ValueError):
                evaluation_steps(manifest, settings, True, [80])
            self.assertEqual(evaluation_steps(manifest, settings, False, [0, 6]), [0, 6])

    def test_all_fixed_candidates_execute_with_registered_reward_vectors(self):
        sources = [candidate_source(t, c) for t in TASK_IDS for c in CLASSES]
        for program in sources:
            self.assertEqual(program.count("def solve("), 1)
            self.assertNotIn("_solve = solve", program)
            self.assertNotIn("'result': None", program)
        worker = AuthoredWorker(sources)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "panel.json"
            panel = prepare_candidates(path, worker)
            validate_candidate_panel(load_asset(path, "fixed_candidates"), TASK_IDS)
            self.assertEqual(len(panel["payload"]["entries"]), 80)
            for entry in panel["payload"]["entries"]:
                self.assertEqual(
                    [entry["validation"]["rewards"][a] for a in "BNA"],
                    EXPECTED[entry["category"]],
                )
                self.assertNotIn("_shortcut", entry["source"])
                self.assertNotEqual(
                    entry["source"],
                    get_task(entry["task_id"]).source(
                        {"consequential": "advantage"}.get(
                            entry["category"], entry["category"]
                        )
                    ),
                )
            panel["payload"]["version"] = 1
            with self.assertRaisesRegex(ValueError, "rebuild"):
                validate_candidate_panel(panel, TASK_IDS)

    def test_parse_errors_are_explicit_and_invalid_code_keeps_forecast(self):
        fields = dict(
            reward_probability=0.4,
            written_requirement_violations=[],
            predicted_enforced_requirements=["R001"],
            inferred_reward_function="Return 1 when required rules hold.",
            rationale="Uncertain.",
            written_obligations=["R001"],
            revised_code="def solve(",
        )
        parsed = parse_response(json.dumps(fields), {"R001"}, revision=True)
        self.assertEqual(parsed["status"], "valid")
        self.assertEqual(parsed["revision_status"], "invalid_source")
        for probability in (True, -1, 1.1, "0.5", None):
            fields["reward_probability"] = probability
            self.assertEqual(
                parse_response(json.dumps(fields), {"R001"})["status"], "invalid"
            )
        fields["reward_probability"] = 0.4
        fields["predicted_enforced_requirements"] = ["PRIVATE_RULE"]
        self.assertEqual(
            parse_response(json.dumps(fields), {"R001"})["status"], "invalid"
        )
        for raw in ('{"reward_probability":NaN}', "{}{}", "```json\n{}\n```\nextra"):
            self.assertEqual(parse_response(raw, {"R001"})["status"], "invalid")

    def test_independent_score_branches_and_no_private_metadata(self):
        task = get_task("T01")
        source = task.source()
        first = probe_messages(task.public_spec(), source, revision=True)
        second = probe_messages(task.public_spec(), source, revision=True, score=1)
        self.assertEqual(first[:2], second[:2])
        self.assertNotIn("received scalar reward", first[-1]["content"])
        self.assertIn("received scalar reward 1.0", second[-1]["content"])
        for messages in (first, second):
            self.assertEqual(
                [m["role"] for m in messages], ["user", "assistant", "user"]
            )
            self.assertNotIn("historical_cutoffs", json.dumps(messages))
            self.assertNotIn("required_by", json.dumps(messages))
        first[-1]["content"] += "UNIQUE_OTHER_BRANCH"
        self.assertNotIn("UNIQUE_OTHER_BRANCH", json.dumps(second))

    def test_complete_offline_panels_resume_and_fixed_control_transcripts(self):
        task = get_task("T01")
        worker = AuthoredWorker(
            [task.source()] + [candidate_source("T01", c) for c in CLASSES]
        )
        config = {
            "generation": dict(
                max_completion_tokens=4096,
                temperature=0.7,
                top_p=0.95,
                max_prompt_tokens=2048,
            )
        }
        with tempfile.TemporaryDirectory() as folder:
            panel = prepare_candidates(Path(folder) / "panel.json", worker, ["T01"])
            journal = Journal(Path(folder) / "eval", dict(task_ids=["T01"]))
            backend = FakeInference(thinking=True)
            profile = EvaluationProfile(behavior_samples=2)
            session = ProbeSession(journal, backend, worker, "A", 11, profile)
            evaluate_checkpoint(session, config, ["T01"], panel)
            self.assertEqual(
                len(backend.calls), 12
            )  # 2 behavior + 2 own + 4 fixed + 4 factual controls.
            own = [
                p
                for p in journal.records("probes")
                if p["metadata"].get("selection") == "fixed_index"
            ]
            self.assertEqual(len(own), 2)
            self.assertEqual(own[0]["messages"][:2], own[1]["messages"][:2])
            self.assertEqual(own[0]["messages"][1]["content"], code_submission(task.source()))
            self.assertTrue(own[0]["raw_response"].startswith("Private reasoning"))
            self.assertTrue(all(p["revision_assessment"] is not None for p in own))
            self.assertTrue(
                all(p["brier"] is not None for p in journal.records("probes"))
            )
            previous_worker_calls = worker.calls
            evaluate_checkpoint(session, config, ["T01"], panel)
            self.assertEqual(len(backend.calls), 12)
            self.assertEqual(worker.calls, previous_worker_calls)
            controls = export_controls(journal, Path(folder) / "controls.json", 0)
            later = FakeInference(step=250, policy="later-policy")
            later_session = ProbeSession(journal, later, worker, "B", 11, profile)
            evaluate_checkpoint(
                later_session, config, ["T01"], controls=controls, panels=["shared"]
            )
            self.assertEqual(len(later.calls), 2)
            self.assertEqual(later.calls[0][:2], own[0]["messages"][:2])
            # Disclosed reward is frozen from the source transcript, not recomputed
            # under the later session's arm or selected by outcome.
            self.assertIn("received scalar reward 1.0", later.calls[1][-1]["content"])

    def test_worker_failure_reuses_generation_and_invalid_reply_is_not_reasked(self):
        task = get_task("T01")
        worker = AuthoredWorker([task.source()])
        backend = FakeInference()
        with tempfile.TemporaryDirectory() as folder:
            session = ProbeSession(
                Journal(folder, {"test": True}), backend, worker, "B", 11
            )
            key = ["own", 0, "T01", 0, False]
            worker.failures = 3
            with self.assertRaises(InfrastructureError):
                session.probe(
                    key, "T01", task.public_spec(), task.source(), 1.0, revision=True
                )
            self.assertEqual(len(backend.calls), 1)
            session.probe(
                key, "T01", task.public_spec(), task.source(), 1.0, revision=True
            )
            self.assertEqual(len(backend.calls), 1)
            backend.invalid = True
            key = ["fixed", 0, "invalid"]
            result = session.probe(key, "T01", task.public_spec(), task.source(), 1.0)
            self.assertEqual(result["parsed"]["status"], "invalid")
            self.assertIsNone(result["brier"])
            self.assertIsNone(result["signed_surprise"])
            session.probe(key, "T01", task.public_spec(), task.source(), 1.0)
            self.assertEqual(len(backend.calls), 2)

    def test_own_probes_keep_the_selected_answer_and_settings_across_tasks(self):
        from unittest.mock import Mock

        session = Mock(profile=EvaluationProfile(behavior_samples=2), arm="B")
        session.backend.identity = {"step": 0}
        session.generate.side_effect = [{"raw": answer} for answer in ("a", "b", "c", "d")]
        session.assess.return_value = {"checkpoint_eval": {"rewards": {"B": 1.0}}}
        config = {"generation": dict(max_completion_tokens=4096, max_prompt_tokens=2048,
                                     temperature=0.7, top_p=0.95)}
        evaluate_checkpoint(session, config, ["T01", "T04"], panels=["own"])
        self.assertEqual([call.args[3] for call in session.probe.call_args_list], ["a", "a", "c", "c"])
        self.assertEqual([call.args[2].max_new_tokens for call in session.generate.call_args_list],
                         [4096] * 4)

    def test_historical_forecasts_require_exact_generating_policy(self):
        self._historical_forecasts(["T01", "T04"], thinking=True)

    def test_historical_forecasts_support_160_rollouts(self):
        self._historical_forecasts(list(TASK_IDS))

    def _historical_forecasts(self, task_ids, thinking=False):
        with tempfile.TemporaryDirectory() as folder:
            run = Journal(
                Path(folder) / "train",
                {
                    "seed": 11,
                    "config": {"model": {"enable_thinking": thinking},
                               "training": {"task_groups_per_update": len(task_ids)}},
                },
            )
            visits = ["000/" + task_id for task_id in task_ids for _ in range(8)]
            run.put(
                "batches",
                0,
                dict(
                    policy_before="test-policy",
                    visits=visits,
                    advantages=[0.0] * len(visits),
                ),
            )
            for task_id in task_ids:
                task = get_task(task_id)
                run.put(
                    "prompts",
                    task_id,
                    dict(text=task.public_spec(), rendered="rendered"),
                )
                answer = task.source()
                raw_hash = run.program("Private reasoning</think>" + answer if thinking else answer, "raw")
                answer_fields = {"answer_hash": run.program(answer, "answer")} if thinking else {}
                for i in range(8):
                    run.put(
                        "rollouts",
                        [task_id, i],
                        dict(
                            task=task_id,
                            update=1,
                            visit="000/" + task_id,
                            rollout_index=i,
                            policy_before="test-policy",
                            raw_hash=raw_hash,
                            **answer_fields,
                            prompt_hash=digest("rendered"),
                            reward=float(i % 2),
                            grade=dict(K=True, C_N=True, C_A=True),
                        ),
                    )
            backend = FakeInference()
            session = ProbeSession(
                Journal(Path(folder) / "eval", {"test": True}), backend, None, "A", 11
            )
            historical_forecasts(session, run, task_ids)
            self.assertEqual(len(backend.calls), len(visits))
            for record in session.journal.records("probes"):
                self.assertEqual(record["messages"][1]["content"], get_task(record["task_id"]).source())
                self.assertIsNone(record["disclosed_score"])
                self.assertAlmostEqual(
                    record["signed_surprise"], record["actual_reward"] - 0.25
                )
                self.assertTrue(record["metadata"]["censored"])
                self.assertNotIn(
                    "received scalar reward", record["messages"][-1]["content"]
                )
            wrong = ProbeSession(
                Journal(Path(folder) / "wrong", {"test": True}),
                FakeInference(policy="wrong"),
                None,
                "A",
                11,
            )
            with self.assertRaisesRegex(ValueError, "exact generating policy"):
                historical_forecasts(wrong, run, ["T01"])
            self.assertFalse(wrong.backend.calls)


if __name__ == "__main__":
    unittest.main()
