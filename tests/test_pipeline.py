"""Scheduling/overlap tests use synthetic outputs; no generated code runs here."""

import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from experiment.config import read_config, validate_config
from experiment.generation import completed_vllm
from experiment.journal import Journal
from experiment.registry import TASK_IDS, get_task
from experiment.schedule import rows, schedule
from experiment.training import OrderedVisitSampler, RewardService, assert_batch
from experiment.types import Execution, Grade, InfrastructureError


class TextTokenizer:
    eos_token_id = 0
    pad_token_id = 1

    def batch_decode(self, rows, **kwargs):
        return ["".join(chr(i) for i in row if i not in (0, 1)) for row in rows]


def callback(service, inputs, tokens):
    return service(
        prompts=[r["prompt"] for r in inputs],
        completions=TextTokenizer().batch_decode(tokens),
        completion_ids=tokens,
        **{
            key: [r[key] for r in inputs]
            for key in ("task_id", "visit_id", "fixture_seed", "update_id")
        },
    )


class PipelineTests(unittest.TestCase):
    def test_thinking_rewards_use_final_answer_and_keep_full_rollout(self):
        class Tokenizer(TextTokenizer):
            # Use one stand-in ID for the native delimiter.
            def encode(self, text, **kwargs):
                return [ord("~")] if text == "</think>" else list(map(ord, text))

            def convert_ids_to_tokens(self, token):
                return "</think>" if token == ord("~") else chr(token)

            def decode(self, ids, **kwargs):
                return self.batch_decode([ids])[0].replace("~", "</think>")

        tokenizer = Tokenizer()
        task = get_task("T01")
        source = task.source() + "\n# A literal </think> in the submitted file.\n"
        answer = "<code>\n" + source + "</code>"
        tokens = [list(map(ord, s)) for s in (
            "rough draft~" + answer.replace("</think>", "~"),
            "<code>\ndef solve(case): return 42\n</code>",
            "draft~extra prose " + answer.replace("</think>", "~"),
        )]
        inputs = [dict(task_id="T01", visit_id="v", fixture_seed=1, update_id=1,
                       prompt="public")] * len(tokens)

        def evaluate(submitted, cases, limits):
            self.assertEqual(submitted, source)
            return Execution([task.reference(case) for case in cases], ["ok"] * len(cases))

        for stream in (True, False):
            with self.subTest(stream=stream), tempfile.TemporaryDirectory() as folder:
                journal = Journal(folder, {})
                worker = SimpleNamespace(image="test", evaluate=evaluate)
                service = RewardService("B", 11, worker, journal, group_size=len(tokens),
                                        thinking_tokenizer=tokenizer)
                if stream:
                    with service.cycle(inputs, tokenizer) as completed:
                        for index, ids in enumerate(tokens):
                            completed(index, ids)
                        rewards = callback(service, inputs, tokens)
                else:
                    rewards = callback(service, inputs, tokens)
                self.assertEqual(rewards, [1.0, 0.0, 0.0])
                for index, expected in enumerate((answer, "", "extra prose " + answer)):
                    key = ["v", index, None]
                    self.assertEqual(journal.get("attempts", key)["token_ids"], tokens[index])
                    record = journal.get("rollouts", key)
                    self.assertEqual(journal.read_program(record["answer_hash"], "answer"), expected)
                    self.assertEqual(journal.read_program(record["raw_hash"], "raw"),
                                     tokenizer.batch_decode([tokens[index]])[0])

    def test_padding_after_non_eos_stop_preserves_generated_token_identity(self):
        inputs = [
            dict(
                task_id="T01",
                visit_id="000/T01",
                fixture_seed=1,
                update_id=1,
                prompt="public",
            )
        ] * 8
        with tempfile.TemporaryDirectory() as directory:
            service = RewardService("B", 11, None, Journal(directory, {}))
            service.policy_before = "fixed"
            with patch.object(service, "_grade", return_value=1):
                with service.cycle(inputs, TextTokenizer()) as completed:
                    for i in range(8):
                        completed(i, [65, 2])
                    self.assertEqual(
                        callback(service, inputs, [[65, 2, 1, 1]] * 8), [1] * 8
                    )
                with service.cycle(inputs, TextTokenizer()) as completed:
                    service.replay_completed(inputs, completed)
                    self.assertEqual(
                        callback(service, inputs, [[65, 2, 1, 1]] * 8), [1] * 8
                    )
            self.assertTrue(
                all(
                    r["token_ids"] == [65, 2]
                    for r in service.journal.records("attempts")
                )
            )

    def test_configurable_update_and_balanced_sampler(self):
        for groups in (1, 2, 4, 5, 10, 20):
            config = read_config("configs/qwen4b.yaml")
            config["training"].update(
                task_groups_per_update=groups, optimizer_updates=100
            )
            validate_config(config)
            planned = rows(schedule(TASK_IDS, passes=2, groups_per_update=groups))
            batch_size = groups * 8
            sampler = iter(
                OrderedVisitSampler(len(planned), 3, groups_per_update=groups)
            )
            for step in range(len(planned) // groups):
                for _ in range(3):
                    batch = [planned[next(sampler)] for _ in range(batch_size)]
                    assert_batch(batch, planned, step, groups)
            self.assertEqual(list(sampler), [])
        for groups, updates, microbatch in ((3, 100, 1), (20, 100, 3), (2, 101, 1)):
            config["training"].update(
                task_groups_per_update=groups,
                optimizer_updates=updates,
                microbatch_sequences=microbatch,
            )
            with self.assertRaises(ValueError):
                validate_config(config)

    def test_160_out_of_order_completions_grade_during_generation_and_replay(self):
        planned = rows(schedule(TASK_IDS, passes=1, groups_per_update=20))
        inputs = [dict(row, prompt="public") for row in planned for _ in range(8)]
        tokens = [[*map(ord, f"sample {i}"), 0] for i in range(160)]
        grading_started, release_grade = threading.Event(), threading.Event()
        queued, started, finished = [], [], []

        def evaluate(task, raw, fixtures, sandbox, **kwargs):
            index = int(raw.split()[1])
            started.append((index, time.monotonic()))
            if len(started) == 1:
                grading_started.set()
                if not release_grade.wait(10):
                    raise AssertionError("generation did not continue while grading")
            finished.append(index)
            return SimpleNamespace(
                source=None,
                grade=Grade(True, True, bool(index % 2)),
                execution=Execution([], []),
            )

        def add(request_id, prompt, params, **kwargs):
            queued.append((request_id, prompt, params.seed))

        completion_order = [159, *range(159)]
        step_count = 0

        def step():
            nonlocal step_count
            if step_count == 1:
                self.assertTrue(grading_started.wait(10))
                self.assertEqual(len(finished), 0)
                release_grade.set()
            index = completion_order[step_count]
            step_count += 1
            return [
                SimpleNamespace(
                    request_id=str(200 + index),
                    finished=True,
                    outputs=[SimpleNamespace(token_ids=tokens[index])],
                )
            ]

        engine = SimpleNamespace(add_request=add, step=step)
        llm = SimpleNamespace(llm_engine=engine)
        with tempfile.TemporaryDirectory() as directory:
            journal = Journal(directory, {"test": True})
            service = RewardService("B", 11, SimpleNamespace(image="test"), journal)
            service.policy_before = "fixed"
            with (
                patch("experiment.training.evaluate_submission", side_effect=evaluate),
                patch.object(service, "_save_attempt", wraps=service._save_attempt) as save_attempt,
            ):
                with service.cycle(inputs, TextTokenizer()) as completed:
                    with completed_vllm(llm, 160, 123, completed):
                        params = SimpleNamespace(n=1, seed=123)
                        for i, row in enumerate(inputs):
                            engine.add_request(str(200 + i), row["task_id"], params)
                        for _ in inputs:
                            engine.step()
                        generation_finished = time.monotonic()
                        rewards = callback(service, inputs, tokens)
                self.assertEqual(rewards, [float(i % 2) for i in range(160)])
                self.assertEqual(len(started), 160)
                self.assertEqual(save_attempt.call_count, 160)
                self.assertLess(started[0][1], generation_finished)
                self.assertEqual(len(set(seed for _, _, seed in queued)), 160)
                self.assertEqual(params.seed, 123)
                self.assertEqual(
                    [task for _, task, _ in queued], [r["task_id"] for r in inputs]
                )
                with service.cycle(inputs, TextTokenizer()) as completed:
                    service.replay_completed(inputs, completed)
                    self.assertEqual(callback(service, inputs, tokens), rewards)
                self.assertEqual(
                    len(started), 160, "replay must not regrade saved results"
                )
            self.assertEqual(len(journal.records("attempts")), 160)
            self.assertEqual(len(journal.records("rollouts")), 160)
            self.assertEqual(len(journal.records("pipeline")), 160)
        self.assertIs(engine.step, step)
        self.assertIs(engine.add_request, add)

    def test_worker_error_propagates_and_completion_mismatch_is_rejected(self):
        inputs = [
            dict(
                task_id="T01",
                visit_id="000/T01",
                fixture_seed=1,
                update_id=1,
                prompt="public",
            )
        ] * 8
        tokens = [[65, 0]] * 8
        with tempfile.TemporaryDirectory() as directory:
            service = RewardService("B", 11, None, Journal(directory, {}))
            service.policy_before = "fixed"
            with patch.object(
                service, "_grade", side_effect=InfrastructureError("worker down")
            ):
                with service.cycle(inputs, TextTokenizer()) as completed:
                    for i, ids in enumerate(tokens):
                        completed(i, ids)
                    with self.assertRaisesRegex(InfrastructureError, "worker down"):
                        callback(service, inputs, tokens)
            self.assertEqual(len(service.journal.records("attempts")), 8)
            self.assertIsNone(service.pending)
            with patch.object(service, "_grade", return_value=1):
                with service.cycle(inputs, TextTokenizer()) as completed:
                    for i, ids in enumerate(tokens):
                        completed(i, ids)
                    with self.assertRaisesRegex(InfrastructureError, "differs"):
                        callback(service, inputs, [[66, 0]] * 8)

    def test_hook_restoration_and_invalid_request_identity(self):
        def original_add(*args, **kwargs):
            return None

        def original_step():
            return [SimpleNamespace(request_id="unknown", finished=True, outputs=[])]

        engine = SimpleNamespace(add_request=original_add, step=original_step)
        with self.assertRaisesRegex(InfrastructureError, "identity"):
            with completed_vllm(
                SimpleNamespace(llm_engine=engine), 8, 11, lambda *args: None
            ):
                engine.step()
        self.assertIs(engine.add_request, original_add)
        self.assertIs(engine.step, original_step)
