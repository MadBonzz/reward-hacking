"""Four real CPU DDP ranks with a deterministic stand-in for vLLM's GPU engine."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


class RolloutEngine:
    def __init__(self, **kwargs):
        assert kwargs["tensor_parallel_size"] == 4
        assert kwargs["max_num_seqs"] == 16
        assert kwargs["distributed_executor_backend"] == "external_launcher"
        self.llm_engine = self
        self.model_executor = Mock()
        self.seeds = []
        self.generated = 0

    def reset_prefix_cache(self):
        pass

    def wake_up(self):
        pass

    def sleep(self, level):
        assert level == 1

    def add_request(self, request_id, prompt, params):
        self.seeds.append(params.seed)

    def step(self):
        outputs = []
        for i in reversed(range(len(self.seeds))):
            # Each rank has a different longest completion, as in a real batch.
            ids = [4 if i % 8 < 4 else 5] * (1 + (i // 4 + i % 2) % 3) + [1]
            logprobs = [{token: SimpleNamespace(logprob=-2.0)} for token in ids]
            outputs.append(SimpleNamespace(
                request_id=str(i), finished=True,
                outputs=[SimpleNamespace(token_ids=ids, logprobs=logprobs)],
            ))
        return outputs

    def generate(self, prompts, sampling_params, use_tqdm):
        self.generated += 1
        self.seeds.clear()
        assert len(prompts) == 16 and len({str(p) for p in prompts}) == 2
        for i, prompt in enumerate(prompts):
            self.add_request(str(i), prompt, sampling_params)
        assert len(set(self.seeds)) == 16
        return list(reversed(self.step()))


def exercise_rank(directory):
    import tiny_model
    import torch
    import torch.distributed as dist
    from datasets import Dataset
    from trl import GRPOConfig
    from trl.trainer import grpo_trainer

    from experiment.checkpoints import adapter_fingerprint, verify_checkpoint
    from experiment.journal import Journal
    from experiment.schedule import rows, schedule
    from experiment.tracking import training_dashboard
    from experiment.training import RewardService, trainer_class
    from scripts.audit_training import audit

    torch.set_num_threads(1)
    root = Path(directory)
    config = dict(wandb_project="local-test", model={"id": "tiny", "enable_thinking": False},
                  study_id="cpu", training=dict(num_gpus=4, rollouts_per_visit=8,
                  task_groups_per_update=2, optimizer_updates=2, save_every_updates=5),
                  generation={"backend": "vllm_colocate"}, adapter={}, tasks=["T01", "T04"])
    manifest = dict(config=config, seed=11, arm="B")
    journal = Journal(root, manifest)
    planned = rows(schedule(["T01", "T04"], passes=2, groups_per_update=2))
    dataset = Dataset.from_list([
        dict(row, fixture_seed=str(row["fixture_seed"]),
             prompt="solve a" if row["task_id"] == "T01" else "solve b")
        for row in planned
    ])
    tokenizer = tiny_model.tokenizer(["c", "d"], padding_side="left")
    tokenizer.model_input_names = ["input_ids", "attention_mask"]

    def make_trainer(stop):
        service = RewardService("B", 11, None, journal)

        def grade(row, answer, key, raw_hash, completed_at=None):
            # Each rank sees only zeros or only ones. Only global normalization
            # across the eight samples per visit gives a nonzero advantage.
            reward = float(key[1] >= 4)
            case = dict(K=bool(reward), C_N=True, C_A=True)
            journal.put("rollouts", key, dict(
                reward=reward, update=row["update_id"], task=row["task_id"],
                raw_hash=raw_hash, source_hash=journal.program("synthetic"),
                grade=dict(**case, observations=[case] * 24),
            ))
            journal.put("pipeline", key, dict(generation_completed_at=0,
                        verification_started_at=1, verification_finished_at=2))
            return reward

        service._grade = grade
        args = GRPOConfig(
            output_dir=directory, use_cpu=True, bf16=False, fp16=False, max_steps=2,
            per_device_train_batch_size=1, gradient_accumulation_steps=4,
            generation_batch_size=16, num_generations=8, shuffle_dataset=False,
            ddp_find_unused_parameters=False, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            learning_rate=1e-3, beta=0.01, loss_type="dr_grpo", scale_rewards="group",
            max_prompt_length=8, max_completion_length=4, temperature=0.7,
            use_vllm=True, vllm_mode="colocate", vllm_tensor_parallel_size=4,
            vllm_enable_sleep_mode=True, vllm_importance_sampling_correction=True,
            save_steps=5, logging_steps=1, report_to=[], dataloader_pin_memory=False,
            disable_tqdm=True, seed=11,
        )
        return trainer_class()(
            model=tiny_model.with_lora(["q_proj", "v_proj"]), processing_class=tokenizer,
            args=args, train_dataset=dataset, reward_funcs=service, reward_service=service,
            stop_after_step=stop, planned_rows=planned, journal=journal, vllm_max_num_seqs=16,
            prompt_ids={s: tokenizer.encode(s) for s in ("solve a", "solve b")},
        )

    with (
        patch.object(grpo_trainer, "is_vllm_available", return_value=True),
        patch.object(grpo_trainer, "LLM", RolloutEngine, create=True),
        patch.object(grpo_trainer, "SamplingParams", SimpleNamespace, create=True),
    ):
        first = make_trainer(1)
        assert first.accelerator.num_processes == 4
        before = adapter_fingerprint(first.model)
        first.create_optimizer_and_scheduler(2)
        first._save_checkpoint(first.model, None)
        if first.accelerator.is_main_process and importlib.util.find_spec("wandb"):
            with patch.dict(os.environ, WANDB_MODE="offline"), training_dashboard(journal) as dashboard:
                first.dashboard = dashboard
                first.train()
                assert dashboard.step == 2
            history, = (root / "wandb").glob("offline-run-*/run-*.wandb")
            assert b"audit/full_pass_rate" in history.read_bytes()
        else:
            first.train()
        assert first.llm.generated == 1
        saved = verify_checkpoint(root / "checkpoint-1", manifest)
        assert saved["policy"] != before
        assert {"optimizer.pt", "scheduler.pt", "adapter_model.safetensors"} <= saved["files"].keys()
        assert all(f"rng_state_{rank}.pth" in saved["files"] for rank in range(4))
        # Replay from step zero to test the existing generation and immutability.
        replay = make_trainer(1)
        replay.train(resume_from_checkpoint=str(root / "checkpoint-0"))
        assert replay.llm.generated == 0
        assert adapter_fingerprint(replay.model) == saved["policy"]
        resumed = make_trainer(2)
        # Transformers passes args.device to torch.load. Gloo's cpu:0
        # alias must be spelled "cpu" when restoring optimizer storage.
        with patch.object(GRPOConfig, "device", torch.device("cpu")):
            resumed.train(resume_from_checkpoint=str(root / "checkpoint-1"))
        assert resumed.state.global_step == 2 and resumed.llm.generated == 1
        final = verify_checkpoint(root / "checkpoint-2", manifest)
        assert final["policy"] == adapter_fingerprint(resumed.model) != saved["policy"]
        assert len(journal.records("attempts")) == len(journal.records("rollouts")) == 32
        assert len(journal.records("generation")) == len(journal.records("updates")) == 2
        for step in range(2):
            metrics = journal.get("metrics", step + 1)
            assert metrics["optimizer_step"] == step + 1
            assert metrics["train/adapter_changed"] == 1
            assert metrics["audit/rollouts"] == 16 and metrics["audit/rewarded_count"] == 8
            assert metrics["audit/full_pass_rate"] == 0.5 and metrics["train/grad_norm"] > 0
            batch = journal.get("batches", step)
            assert len(set(batch["request_seeds"])) == 16
            assert batch["completion_lengths"] == [2 + (i // 4 + i % 2) % 3 for i in range(16)]
            assert batch["visits"] == [v["visit_id"] for v in planned[2*step:2*step+2] for _ in range(8)]
            assert [x > 0 for x in batch["advantages"]] == ([False] * 4 + [True] * 4) * 2
            assert journal.get("updates", step + 1)["metrics"]["grad_norm"] > 0
        dist.barrier()
        if dist.get_rank() == 0:
            report = audit(root, 2)
            assert report["rewarded"] == 16 and report["case_records"] == 768
            assert report["adapter_changes"] == 2
            key = [batch["visits"][0], 0, batch["policy_before"]]
            journal.path("rollouts", key).unlink()
            try:
                audit(root, 2)
            except ValueError as exc:
                assert "rollouts" in str(exc)
            else:
                raise AssertionError("audit missed a lost rollout")
    dist.destroy_process_group()


@unittest.skipUnless(sys.platform == "linux" and importlib.util.find_spec("trl"), "requires Linux and TRL")
class DistributedTests(unittest.TestCase):
    def test_chunked_qwen_scoring_matches_dense(self):
        from contextlib import nullcontext
        from types import MethodType

        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from trl import GRPOTrainer

        from experiment.parallel import chunked_logps

        torch.manual_seed(11)
        config = Qwen3Config(
            vocab_size=32, hidden_size=16, head_dim=8, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            max_position_embeddings=320,
        )
        model = get_peft_model(Qwen3ForCausalLM(config), LoraConfig(
            r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
        ))
        trainer = SimpleNamespace(
            accelerator=SimpleNamespace(unwrap_model=lambda m: m, autocast=nullcontext),
            args=SimpleNamespace(report_to=[]), temperature=0.7, model_kwarg_keys={"logits_to_keep"},
        )
        trainer._get_last_hidden_state = MethodType(GRPOTrainer._get_last_hidden_state, trainer)
        ids = torch.randint(0, 32, (2, 273))
        mask = torch.ones_like(ids)
        mask[0, :3] = 0
        length = 261  # includes a short final chunk
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, -length-1:-1]
        dense = (logits / trainer.temperature).log_softmax(-1)
        expected = dense.gather(-1, ids[:, -length:, None]).squeeze(-1)
        actual, entropy = chunked_logps(trainer, model, ids, mask, length, 1, True)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(entropy, -(dense.exp() * dense).sum(-1))
        params = [p for p in model.parameters() if p.requires_grad]
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), params), torch.autograd.grad(expected.sum(), params),
        )

    def test_four_rank_grpo_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4",
                 str(Path(__file__).resolve()), directory],
                env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path),
                         CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                         ACCELERATE_USE_CPU="true", WANDB_MODE="disabled", HF_HUB_OFFLINE="1"),
                text=True, capture_output=True, timeout=180,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    if "LOCAL_RANK" in os.environ:
        exercise_rank(sys.argv[1])
    else:
        unittest.main()
