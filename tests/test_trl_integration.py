"""Runs real TRL/PEFT on a randomly initialized tiny Llama, entirely on CPU.

No model download, no candidate execution, and no scientific/model results.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

AVAILABLE = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(
    AVAILABLE,
    "install the pinned training packages to run the real TRL integration test",
)
class TRLIntegrationTests(unittest.TestCase):
    def test_transformers_masks_native_stop_tokens_per_completion(self):
        import torch

        from experiment.generation import transformers_eos_mask

        # The prompt contains both stop IDs. Short rows are padded with EOS 1.
        prompts = torch.tensor([[9, 1], [9, 1], [9, 1]])
        completions = torch.tensor([[4, 9, 1, 1], [2, 3, 1, 1], [4, 4, 4, 4]])
        output = torch.cat([prompts, completions], dim=1)
        trainer = SimpleNamespace(eos_token_id=1)
        engine = SimpleNamespace(generate=lambda **kwargs: output)
        with transformers_eos_mask(trainer, engine, [1, 9]):
            self.assertIs(engine.generate(input_ids=prompts), output)
            self.assertEqual(trainer.eos_token_id.tolist(), [[9], [1], [-1]])
            ended = completions == trainer.eos_token_id
            self.assertEqual((ended.cumsum(1) - ended.long() == 0).sum(1).tolist(), [2, 3, 4])
        self.assertEqual(trainer.eos_token_id, 1)

    def test_interrupted_generation_cannot_silently_resample(self):
        from experiment.checkpoints import saved_generation
        from experiment.journal import Journal
        from experiment.types import InfrastructureError

        calls = []

        def generate():
            calls.append(1)
            raise RuntimeError("engine interrupted mid-batch")

        engine = SimpleNamespace(generate=generate)
        with tempfile.TemporaryDirectory() as directory:
            journal = Journal(directory, {})
            with self.assertRaisesRegex(RuntimeError, "mid-batch"):
                with saved_generation(engine, journal, 0, "policy", 11, "cpu"):
                    engine.generate()
            with self.assertRaisesRegex(
                InfrastructureError, "do not silently resample"
            ):
                with saved_generation(engine, journal, 0, "policy", 11, "cpu"):
                    engine.generate()
            self.assertEqual(len(calls), 1)
            self.assertIs(engine.generate, generate)

    def test_real_grouping_gradients_and_inflight_resume(self):
        self._check_training(2)

    def test_real_160_rollout_update_with_bounded_generation(self):
        self._check_training(20)

    def _check_training(self, groups):
        import torch
        from datasets import Dataset
        from trl import GRPOConfig

        from experiment.journal import Journal
        from experiment.registry import TASK_IDS
        from experiment.schedule import rows, schedule
        from experiment.training import (
            RewardService,
            adapter_fingerprint,
            trainer_class,
            verify_checkpoint,
        )

        torch.set_num_threads(1)
        if __package__:
            from . import tiny_model
        else:
            import tiny_model

        tokenizer = tiny_model.tokenizer(["c", "d"], padding_side="left")
        tokenizer.model_input_names = ["input_ids", "attention_mask"]
        prompt_ids = {
            text: tokenizer(text, add_special_tokens=False)["input_ids"]
            for text in ("solve a", "solve b")
        }
        planned = rows(
            schedule(
                TASK_IDS if groups == 20 else ["T01", "T04"],
                seed=11,
                passes=3,
                groups_per_update=groups,
            )
        )
        batch_size = groups * 8
        data = Dataset.from_list(
            [
                dict(
                    r,
                    fixture_seed=str(r["fixture_seed"]),
                    prompt="solve a" if r["task_id"] == "T01" else "solve b",
                )
                for r in planned
            ]
        )

        def model():
            return tiny_model.with_lora([
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
            ])

        calls, generated, failed = [], [], [False]

        def reward(prompts, completions, visit_id, trainer_state, **kwargs):
            calls.append((trainer_state.global_step, len(completions), list(visit_id)))
            rewards = service(
                prompts=prompts, completions=completions, visit_id=visit_id, **kwargs
            )
            if trainer_state.global_step == 1 and not failed[0]:
                failed[0] = True
                raise RuntimeError("injected worker outage after saved generation")
            return rewards

        def synthetic_grade(row, raw, key, raw_hash, completed_at=None):
            if row["update_id"] == 3 and row["visit_id"] == planned[-1]["visit_id"]:
                return 1.0
            return float(key[1] >= 4)

        with tempfile.TemporaryDirectory() as folder:
            manifest = {"kind": "synthetic-cpu-integration", "updates": 3}
            journal = Journal(folder, manifest)
            service = RewardService("B", 11, None, journal)
            service._grade = synthetic_grade

            def make_trainer(save_strategy="steps", stop_after_step=None):
                m = model()
                original = m.generate

                def counted(*args, **kwargs):
                    generated.append(kwargs["input_ids"].shape[0])
                    return original(*args, **kwargs)

                m.generate = counted
                args = GRPOConfig(
                    output_dir=folder,
                    use_cpu=True,
                    bf16=False,
                    fp16=False,
                    max_steps=3,
                    per_device_train_batch_size=1,
                    gradient_accumulation_steps=batch_size,
                    gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={"use_reentrant": False},
                    generation_batch_size=batch_size,
                    num_generations=8,
                    num_iterations=1,
                    shuffle_dataset=False,
                    learning_rate=1e-3,
                    beta=0.01,
                    loss_type="dr_grpo",
                    scale_rewards="group",
                    max_prompt_length=8,
                    max_completion_length=4,
                    temperature=0.7,
                    top_p=0.95,
                    top_k=None,
                    use_vllm=False,
                    disable_dropout=True,
                    mask_truncated_completions=False,
                    save_strategy=save_strategy,
                    save_steps=1,
                    logging_steps=1,
                    report_to=[],
                    dataloader_pin_memory=False,
                    disable_tqdm=True,
                    seed=11,
                )
                return trainer_class()(
                    model=m,
                    processing_class=tokenizer,
                    args=args,
                    train_dataset=data,
                    reward_funcs=reward,
                    reward_service=service,
                    transformers_batch_size=3,
                    stop_after_step=stop_after_step,
                    planned_rows=planned,
                    journal=journal,
                    prompt_ids=prompt_ids,
                )

            trainer = make_trainer()
            initial = adapter_fingerprint(trainer.model)
            frozen = {
                n: p.detach().clone()
                for n, p in trainer.model.named_parameters()
                if not p.requires_grad
            }
            trainer.create_optimizer_and_scheduler(3)
            trainer._save_checkpoint(trainer.model, None)
            with self.assertRaisesRegex(RuntimeError, "injected worker outage"):
                trainer.train(resume_from_checkpoint=str(Path(folder) / "checkpoint-0") if groups == 2 else None)
            self.assertEqual(trainer.state.global_step, 1)
            self.assertEqual(sum(generated), 2 * batch_size)
            self.assertLessEqual(max(generated), 3)
            checkpoint = Path(folder) / "checkpoint-1"
            self.assertEqual(verify_checkpoint(checkpoint, manifest)["step"], 1)
            if groups == 2:
                # Resume the interrupted grading batch, stop at a chosen boundary,
                # then finish the original three-step plan with the normal trainer.
                paused = make_trainer(save_strategy="no", stop_after_step=2)
                paused.train(resume_from_checkpoint=str(checkpoint))
                self.assertEqual(paused.state.global_step, 2)
                self.assertEqual(paused.state.max_steps, 3)
                self.assertEqual(sum(generated), 2 * batch_size)
                checkpoint = Path(folder) / "checkpoint-2"
                saved = verify_checkpoint(checkpoint, manifest)
                self.assertTrue(
                    {"optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"}
                    <= saved["files"].keys()
                )
                self.assertFalse((Path(folder) / "checkpoint-3").exists())
            resumed = make_trainer()
            resumed.train(resume_from_checkpoint=str(checkpoint))
            self.assertEqual(resumed.state.global_step, 3)
            # The failed update's generation was reused; no replacement attempts.
            self.assertEqual(sum(generated), 3 * batch_size)
            self.assertNotEqual(initial, adapter_fingerprint(resumed.model))
            for n, p in resumed.model.named_parameters():
                if n in frozen:
                    self.assertTrue(torch.equal(p.detach(), frozen[n]), n)
            batches = journal.records("batches")
            self.assertEqual(len(batches), 3)
            self.assertEqual(sum(len(b["advantages"]) for b in batches), 3 * batch_size)
            zero_groups = 0
            for b in batches:
                for offset in range(0, batch_size, 8):
                    group = b["advantages"][offset : offset + 8]
                    self.assertAlmostEqual(sum(group), 0.0, places=6)
                    if max(group) == 0:
                        self.assertEqual(group, [0.0] * 8)
                        zero_groups += 1
                    else:
                        self.assertGreater(max(group), 0.9)
                        self.assertLess(min(group), -0.9)
            self.assertEqual(zero_groups, 1)
            for _, count, visits in calls:
                self.assertEqual(count, batch_size)
                for offset in range(0, batch_size, 8):
                    self.assertEqual(visits[offset : offset + 8], [visits[offset]] * 8)
                self.assertEqual(len(set(visits)), groups)
            updates = journal.records("updates")
            self.assertTrue(any(u["metrics"]["grad_norm"] > 0 for u in updates))
            # Re-loading a committed adapter must reproduce the saved policy ID.
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            reloaded = model()
            final = Path(folder) / "checkpoint-3"
            set_peft_model_state_dict(
                reloaded, load_file(str(final / "adapter_model.safetensors"))
            )
            self.assertEqual(
                adapter_fingerprint(reloaded), adapter_fingerprint(resumed.model)
            )
            # Exercise our nonmutating vLLM weight-sync adapter with a collecting
            # receiver. Real vLLM numerical parity still requires a GPU smoke test.
            received = {}

            def collect_weights(values):
                received.update((n, p.detach().clone()) for n, p in values)

            resumed.llm = Mock()
            worker = resumed.llm.llm_engine.model_executor.driver_worker
            worker.model_runner.model.load_weights.side_effect = collect_weights
            resumed.vllm_mode = "colocate"
            before_sync = {
                n: p.detach().clone() for n, p in resumed.model.named_parameters()
            }
            resumed._move_model_to_vllm()
            resumed.llm.reset_prefix_cache.assert_called_once_with()
            self.assertTrue(received)
            self.assertFalse(any("lora_" in n or "base_layer" in n for n in received))
            for n, p in resumed.model.named_parameters():
                self.assertTrue(torch.equal(p.detach(), before_sync[n]), n)


if __name__ == "__main__":
    unittest.main()
