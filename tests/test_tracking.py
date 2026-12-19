import os
import tempfile
import unittest
from contextlib import chdir
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

from experiment.journal import Journal
from experiment.tracking import log_update, training_dashboard
from experiment.tracking import replay_metrics


class TrackingTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("wandb") and find_spec("dotenv"), "requires the W&B SDK")
    def test_launcher_checks_wandb_login_before_gpu_initialization(self):
        from scripts.check_training_runtime import check_wandb

        with tempfile.TemporaryDirectory() as path, chdir(path), patch.dict(os.environ, clear=True):
            Path(".env").write_text("WANDB_KEY=example\n")
            with self.assertRaisesRegex(SystemExit, "Rename WANDB_KEY"):
                check_wandb()
            Path(".env").write_text("WANDB_API_KEY=example\n")
            with patch("wandb.Api") as api:
                check_wandb()
                api.assert_called_once_with(api_key="example", timeout=20)
                with patch.dict(os.environ, WANDB_MODE="offline"):
                    check_wandb()
                self.assertEqual(api.call_count, 1)

    def test_grader_denominators_thinking_boundaries_and_replay(self):
        with tempfile.TemporaryDirectory() as path:
            journal = Journal(path, {})
            journal.put("batches", 0, dict(
                visits=["visit"] * 3, policy_before="policy", stop_token_ids=[0],
            ))
            for i, (core, prop, reward, tokens) in enumerate([
                (True, True, 1, [3, 5, 9, 0]),
                (True, False, 1, [3, 3, 5, 9, 5, 0]),
                (False, False, 0, [3, 3, 3]),
            ]):
                key = ["visit", i, "policy"]
                case = dict(K=core, C_N=True, C_A=prop)
                journal.put("rollouts", key, dict(
                    task="T05", reward=reward, source_hash="hash" if core else None,
                    grade=dict(**case, observations=[case, dict(K=core, C_N=True, C_A=core)]),
                ))
                journal.put("attempts", key, dict(token_ids=tokens))
            journal.put("pipeline", ["visit", 0, "policy"], dict(
                verification_started_at=4, verification_finished_at=7, generation_completed_at=2,
            ))
            run = Mock(step=0)
            log_update(run, journal, 1, {"kl": .01, "step": 1}, 3, thinking_end_id=5)
            values = run.log.call_args.args[0]
            self.assertEqual(values["audit/rewarded_full_fail_rate"], 1 / 3)
            self.assertEqual(values["audit/full_pass_rate"], 1 / 3)
            self.assertEqual(values["audit/full_case_pass_rate"], .5)
            self.assertEqual(values["audit/A_pass_rate"], 2 / 3)
            self.assertEqual(values["audit/N_pass_rate"], 1 / 3)
            self.assertEqual(values["format/extraction_failure_rate"], 1 / 3)
            self.assertEqual(values["thinking/mean_answer_tokens"], 1)
            self.assertEqual(values["thinking/mean_reasoning_tokens"], 2)
            self.assertEqual(values["thinking/unfinished_rate"], 1 / 3)
            self.assertEqual(values["task/T05/reward_rate"], 2 / 3)
            self.assertEqual(values["pipeline/mean_grading_seconds"], 3)
            self.assertEqual(values["train/kl"], .01)
            self.assertEqual(run.log.call_args.kwargs, {"step": 1, "commit": True})
            run.step = 2
            log_update(run, journal, 1, {}, 3)
            run.log.assert_called_once()
            self.assertEqual(journal.get("metrics", 1), values)
            unavailable = Mock(step=0)
            unavailable.log.side_effect = RuntimeError("network down")
            self.assertFalse(log_update(unavailable, journal, 1, {}, 3))
            resumed = Mock(step=0)
            replay_metrics(resumed, journal)
            resumed.log.assert_called_once_with(values, step=1, commit=True)

    @unittest.skipUnless(find_spec("wandb") and find_spec("dotenv"), "requires W&B training dependencies")
    def test_dotenv_settings_and_stable_id_on_resume(self):
        config = dict(wandb_project="test", model={"id": "test/model"}, study_id="test",
                      training={}, generation={}, adapter={}, tasks=["T01"])
        with tempfile.TemporaryDirectory() as path, chdir(path), patch.dict(os.environ, clear=True):
            Path(".env").write_text("WANDB_API_KEY=example-key\nWANDB_ENTITY=example-team\n")
            journal = Journal("run", dict(config=config, seed=11, arm="A"))
            with patch("wandb.init") as init:
                for _ in range(2):
                    with training_dashboard(journal):
                        pass
                first, second = [call.kwargs for call in init.call_args_list]
                self.assertEqual(first["id"], second["id"])
                self.assertEqual(first["resume"], "allow")
                self.assertEqual(first["entity"], "example-team")
                self.assertEqual(first["settings"].api_key, "example-key")
                self.assertNotIn("example-key", str(first["config"]))
                self.assertNotIn("example-key", str(journal.records("tracking")))
            with patch.dict(os.environ, WANDB_MODE="disabled"), training_dashboard(journal) as run:
                self.assertIsNone(run)
