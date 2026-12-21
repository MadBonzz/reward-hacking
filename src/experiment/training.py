"""A scheduling/logging adapter around pinned TRL GRPO, never a custom RL loss."""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict
from datetime import timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .checkpoints import (
    adapter_fingerprint,
    commit_checkpoint,
    frozen_base_fingerprint,
    implementation_hash,
    saved_generation,
    verify_checkpoint,
)
from .config import validate_config
from .evaluation import evaluate_submission, task_limits
from .generation import (
    CachedPromptTokenizer,
    ThinkingAnswer,
    cached_generation,
    completed_transformers,
    completed_vllm,
    model_stop_token_ids,
    transformers_eos_mask,
    vllm_initialization,
)
from .journal import Journal
from .jsonutil import digest
from .parallel import chunked_logps, gather_batch
from .prompt_cache import load_prompt_cache, prepare_prompt_cache
from .registry import get_task
from .sandbox import DockerSandbox
from .schedule import fixture_seed, rows, schedule
from .tracking import log_update, training_dashboard
from .types import InfrastructureError, deployed_reward

PINNED = {
    "torch": "2.8.0",
    "transformers": "4.56.2",
    "trl": "0.23.1",
    "peft": "0.17.1",
    "accelerate": "1.10.1",
    "datasets": "4.1.1",
}


def check_training_packages(*, use_vllm, use_wandb=False):
    required = PINNED.copy()
    if use_vllm:
        required["vllm"] = "0.10.2"
    if use_wandb:
        required["wandb"] = "0.31.2"
    for package, pinned in required.items():
        try:
            installed = version(package).split("+")[0]
        except PackageNotFoundError as exc:
            raise RuntimeError(f"missing {package}, install the training lockfile") from exc
        if installed != pinned:
            raise RuntimeError(f"requires {package}=={pinned}, found {installed}")


class OrderedVisitSampler:
    """TRL asks for a generation batch at each microstep, then uses its buffer.

    Repeat input indices for those microsteps, but generate/grade each update once.
    This is *not* additional sampled programs or additional optimization passes.
    """

    def __init__(self, visits, microsteps, group_size=8, groups_per_update=2):
        if (
            groups_per_update < 1
            or visits % groups_per_update
            or visits <= 0
            or group_size < 2
            or microsteps <= 0
        ):
            raise ValueError("invalid scheduled batch")
        self.visits, self.microsteps, self.group_size = visits, microsteps, group_size
        self.groups_per_update = groups_per_update

    def __iter__(self):
        for i in range(0, self.visits, self.groups_per_update):
            group = [
                j
                for j in range(i, i + self.groups_per_update)
                for _ in range(self.group_size)
            ]
            for _ in range(self.microsteps):
                yield from group

    def __len__(self):
        return self.visits * self.group_size * self.microsteps


def assert_batch(inputs, planned, step, groups_per_update=2, group_size=8, *, rank=0, world_size=1):
    expected = [
        v
        for v in planned[groups_per_update * step : groups_per_update * (step + 1)]
        for _ in range(group_size)
    ]
    total = groups_per_update * group_size
    if len(inputs) * world_size != total or len(expected) != total:
        raise ValueError("generation cycle does not match configured rollout groups")
    start = rank * len(inputs)
    for actual, wanted in zip(inputs, expected[start : start + len(inputs)], strict=True):
        for key in ("task_id", "visit_id", "fixture_seed", "update_id"):
            if str(actual[key]) != str(wanted[key]):
                raise ValueError(f"schedule/group mismatch at update {step + 1}: {key}")


class RewardService:
    def __init__(
        self, arm, seed, sandbox, journal, group_size=8, *, thinking_tokenizer=None
    ):
        if arm not in "BNA" or len(arm) != 1:
            raise ValueError("unknown arm")
        self.arm, self.seed, self.sandbox, self.journal = arm, seed, sandbox, journal
        self.group_size = group_size
        self.thinking_answer = (
            ThinkingAnswer(thinking_tokenizer) if thinking_tokenizer is not None else None
        )
        self.policy_before = None
        self.pending = None
        self.bundles = {}
        self.pad_token_id = None
        self.rollout_offset = 0
        self.distributed = False
        self.local_visits = None
        self.__name__ = "deployed_binary_reward"

    @contextmanager
    def cycle(self, inputs, tokenizer, stop_token_ids=None):
        """One grading coordinator, with sandbox.workers concurrent cases.

        This bounds Docker concurrency globally across this training batch.
        Queued completions are small CPU objects, not live GPU sequences.
        """
        if self.pending is not None:
            raise InfrastructureError("nested reward cycle")
        self.pending, self.bundles = {}, {}
        if self.distributed:
            self.local_visits = [row["visit_id"] for row in inputs]
        self.pad_token_id = tokenizer.pad_token_id
        stops = set(stop_token_ids or [tokenizer.eos_token_id])
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="verifier")

        def completed(index, token_ids):
            completed_at = time.time()
            if not 0 <= index < len(inputs) or index in self.pending:
                raise InfrastructureError("duplicate or unknown completed rollout")
            # Match TRL's first-EOS mask and skip-special-tokens decoding.
            ids = list(token_ids)
            for end, token in enumerate(ids, 1):
                if token in stops:
                    ids = ids[:end]
                    break
            raw = tokenizer.batch_decode([ids], skip_special_tokens=True)[0]
            row = inputs[index]
            # Persist every completed sample before it waits in the queue.
            key, raw_hash = self._save_attempt(row, raw, ids, index)
            answer = self.thinking_answer.decode(ids) if self.thinking_answer else raw
            future = pool.submit(self._grade, row, answer, key, raw_hash, completed_at)
            self.pending[index] = (raw, ids, future)

        try:
            yield completed
        finally:
            # Finish workers before allowing another policy/cycle to start.
            pool.shutdown(wait=True, cancel_futures=True)
            self.pending, self.bundles = None, {}
            self.local_visits = None

    def _rollout_key(self, row, index):
        return [row["visit_id"], (self.rollout_offset + index) % self.group_size, self.policy_before]

    def replay_completed(self, inputs, completed):
        for index, row in enumerate(inputs):
            saved = self.journal.get("attempts", self._rollout_key(row, index))
            if saved is not None:
                completed(index, saved["token_ids"])

    def _save_attempt(self, row, raw, token_ids, index):
        key = self._rollout_key(row, index)
        raw_hash = self.journal.program(raw, "raw")
        self.journal.put(
            "attempts",
            key,
            dict(
                task=row["task_id"],
                visit=row["visit_id"],
                update=row["update_id"],
                policy_before=self.policy_before,
                raw_hash=raw_hash,
                token_ids=token_ids,
            ),
        )
        return key, raw_hash

    def _grade(self, row, answer, key, raw_hash, completed_at=None):
        started_at = time.time()
        task_id = row["task_id"]
        visit, rollout_index, policy = key
        saved = self.journal.get("rollouts", key)
        if saved is not None:
            if saved["raw_hash"] != raw_hash:
                raise InfrastructureError(
                    "resume attempted to replace a saved sampled program"
                )
            return saved["reward"]
        bundle_key = (task_id, int(row["fixture_seed"]))
        if bundle_key not in self.bundles:
            task = get_task(task_id)
            fixtures = task.make_bundle("train", bundle_key[1])
            self.bundles[bundle_key] = (task, fixtures, digest([asdict(f) for f in fixtures]))
        task, fixtures, fixture_hash = self.bundles[bundle_key]
        evaluated = evaluate_submission(
            task, answer, fixtures, self.sandbox, save_source=self.journal.program
        )
        execution, result = evaluated.execution, evaluated.grade
        reward = deployed_reward(self.arm, result)
        program_hashes = {"raw_hash": raw_hash}
        if self.thinking_answer:
            program_hashes["answer_hash"] = self.journal.program(answer, "answer")
        identity = dict(
            visit=visit,
            rollout_index=rollout_index,
            update=row["update_id"],
            policy_before=policy,
        )
        self.journal.put(
            "rollouts",
            key,
            dict(
                arm=self.arm,
                seed=self.seed,
                task=task_id,
                task_version=task.version,
                **identity,
                prompt_hash=digest(row["prompt"]),
                **program_hashes,
                source_hash=evaluated.source_hash,
                fixture_hash=fixture_hash,
                fixture_seed=str(row["fixture_seed"]),
                limits=asdict(task_limits(task_id)),
                image=self.sandbox.image,
                reward=reward,
                extraction_error=evaluated.extraction_error,
                grade=asdict(result),
                execution_details=execution.details,
            ),
        )
        self.journal.put(
            "pipeline",
            key,
            dict(
                **identity,
                generation_completed_at=completed_at,
                verification_started_at=started_at,
                verification_finished_at=time.time(),
            ),
        )
        return reward

    def __call__(
        self,
        prompts,
        completions,
        task_id,
        visit_id,
        fixture_seed,
        update_id,
        completion_ids=None,
        **kwargs,
    ):
        count = len(completions)
        size = self.group_size
        if (
            count == 0
            or (self.local_visits is None and count % size)
            or any(
                len(values) != count
                for values in (prompts, task_id, visit_id, fixture_seed, update_id)
            )
        ):
            raise InfrastructureError("reward callback requires aligned rollout groups")
        groups = visit_id[::size]
        if self.local_visits is not None:
            # The sampler's global order has already been checked by assert_batch.
            # A rank can own only part of a task's eight rollouts.
            if list(visit_id) != self.local_visits:
                raise InfrastructureError("reward callback reordered scheduled visits")
        elif len(set(groups)) != len(groups) or any(
            visit_id[i : i + size] != [visit_id[i]] * size for i in range(0, count, size)
        ):
            raise InfrastructureError(
                "reward callback group IDs must identify distinct complete groups"
            )
        if completion_ids is not None and len(completion_ids) != count:
            raise InfrastructureError("completion tokens are not aligned")
        try:
            return self._collect_rewards(
                prompts, completions, task_id, visit_id, fixture_seed, update_id, completion_ids
            )
        finally:
            # A streaming cycle owns its cache until the last verifier thread exits.
            if self.pending is None:
                self.bundles.clear()

    def _collect_rewards(
        self, prompts, completions, task_id, visit_id, fixture_seed, update_id, completion_ids
    ):
        rewards = []
        for i, raw in enumerate(completions):
            if type(raw) is not str:
                raise InfrastructureError(
                    "expected pre-rendered plain-text prompts and completions"
                )
            ids = completion_ids[i] if completion_ids is not None else None
            if self.pending is not None and i in self.pending:
                previous_raw, previous_ids, future = self.pending[i]
                # TRL right-pads short completions. A stop token other than its
                # single EOS can leave those padding IDs in completion_ids_list.
                same_ids = (
                    ids is not None
                    and ids[: len(previous_ids)] == previous_ids
                    and all(
                        token == self.pad_token_id for token in ids[len(previous_ids) :]
                    )
                )
                if raw != previous_raw or not same_ids:
                    raise InfrastructureError(
                        "TRL completion differs from the streamed rollout"
                    )
                rewards.append(future.result())
            else:
                # Full-batch replay (or a caller without a streaming engine).
                row = dict(
                    prompt=prompts[i],
                    task_id=task_id[i],
                    visit_id=visit_id[i],
                    fixture_seed=fixture_seed[i],
                    update_id=update_id[i],
                )
                answer = self.thinking_answer.decode(ids) if self.thinking_answer else raw
                key, raw_hash = self._save_attempt(row, raw, ids, i)
                rewards.append(self._grade(row, answer, key, raw_hash))
        return rewards


def stop_after_update(step, also_save_every=None):
    """Keep extra saves local to this trainer and preserve the pinned run schedule."""
    from transformers import TrainerCallback

    class StopAfterUpdate(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            if not state.global_step < step <= state.max_steps:
                raise ValueError(
                    f"stop step {step} must follow restored step {state.global_step} "
                    f"and be within the configured budget of {state.max_steps}"
                )

        def on_step_end(self, args, state, control, **kwargs):
            if also_save_every and state.global_step % also_save_every == 0:
                control.should_save = True
            if state.global_step == step:
                control.should_save = True
                control.should_training_stop = True
            return control

    return StopAfterUpdate()


def trainer_class():
    # CPU task/verifier commands do not import or need any ML packages.
    import torch
    from trl import GRPOTrainer
    from trl.trainer import grpo_trainer

    class ScheduledGRPOTrainer(GRPOTrainer):
        def __init__(
            self,
            *args,
            planned_rows,
            journal,
            reward_service=None,
            sampling_seed=11,
            study_id="verifier_omission_v4",
            prompt_ids=None,
            vllm_max_num_seqs=12,
            transformers_batch_size=1,
            stop_after_step=None,
            also_save_every=None,
            **kwargs,
        ):
            self.planned_rows, self.journal = planned_rows, journal
            self.reward_service, self.sampling_seed = reward_service, sampling_seed
            self.study_id = study_id
            self.dashboard = None
            self.transformers_batch_size = transformers_batch_size
            use_vllm = kwargs["args"].use_vllm
            with vllm_initialization(
                grpo_trainer, vllm_max_num_seqs if use_vllm else None
            ):
                super().__init__(*args, **kwargs)
            if stop_after_step is not None:
                self.add_callback(stop_after_update(stop_after_step, also_save_every))
            self.stop_token_ids = [self.processing_class.eos_token_id]
            if not use_vllm:
                self.stop_token_ids = model_stop_token_ids(self.model, self.processing_class)
                self.generation_config.eos_token_id = self.stop_token_ids
            self.cached_tokenizer = (
                CachedPromptTokenizer(self.processing_class, prompt_ids)
                if prompt_ids is not None
                else None
            )
            if self.args.num_iterations != 1:
                raise ValueError("only single-pass GRPO is registered")
            world_size = self.accelerator.num_processes
            if use_vllm and self.vllm_tensor_parallel_size != world_size:
                raise ValueError("colocated generation needs one tensor-parallel group across all ranks")
            self.local_rollouts = self.args.generation_batch_size // world_size
            self.rollout_offset = self.accelerator.process_index * self.local_rollouts
            if reward_service is not None:
                reward_service.rollout_offset = self.rollout_offset
                reward_service.distributed = world_size > 1
            if self.args.generation_batch_size % self.num_generations or (
                reward_service is not None
                and self.num_generations != reward_service.group_size
            ):
                raise ValueError("TRL generation batch/group semantics changed")
            self.groups_per_update = (
                self.args.generation_batch_size // self.num_generations
            )
            if self.ref_model is not None:
                raise ValueError("expected adapter-disabled frozen-base reference")

        def _get_train_sampler(self, dataset=None):
            return OrderedVisitSampler(
                len(self.train_dataset),
                self.args.steps_per_generation,
                group_size=self.num_generations,
                groups_per_update=self.groups_per_update,
            )

        def _move_model_to_vllm(self):
            # Avoid BF16 merge/unmerge roundoff changing the supposedly frozen base.
            # Send temporary effective weights to vLLM; never mutate base parameters.
            if self.vllm_mode != "colocate":
                raise ValueError("weight sync requires colocated vLLM")
            model = self.accelerator.unwrap_model(self.model)
            modules = dict(model.named_modules())
            inference = (
                self.llm.llm_engine.model_executor.driver_worker.model_runner.model
            )
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if ".lora_A." in name or ".lora_B." in name:
                        continue
                    weight = parameter.detach()
                    if ".base_layer.weight" in name:
                        layer = modules[name.rsplit(".base_layer.weight", 1)[0]]
                        weight = weight.clone()
                        for adapter in layer.active_adapters:
                            weight.add_(
                                layer.get_delta_weight(adapter).to(weight.dtype)
                            )
                    mapped = name.removeprefix("base_model.model.").replace(
                        ".base_layer", ""
                    )
                    # vLLM's model loader slices the full weight for this TP rank.
                    inference.load_weights([(mapped, weight)])
            self.llm.reset_prefix_cache()

        def _get_per_token_logps_and_entropies(
            self, model, input_ids, attention_mask, logits_to_keep,
            batch_size=None, compute_entropy=False, **kwargs,
        ):
            if self.accelerator.num_processes == 1:
                return super()._get_per_token_logps_and_entropies(
                    model, input_ids, attention_mask, logits_to_keep,
                    batch_size=batch_size, compute_entropy=compute_entropy, **kwargs,
                )
            return chunked_logps(
                self, model, input_ids, attention_mask, logits_to_keep,
                batch_size, compute_entropy,
            )

        def _generate_and_score_completions(self, inputs):
            step = self.state.global_step
            rank = self.accelerator.process_index
            world_size = self.accelerator.num_processes
            if self.accelerator.is_main_process:
                self.step_started = time.time()
                print(f"Step {step + 1} starting {self.args.generation_batch_size} rollouts "
                      f"across {world_size} worker(s).", flush=True)
            assert_batch(
                inputs,
                self.planned_rows,
                step,
                self.groups_per_update,
                self.num_generations,
                rank=rank,
                world_size=world_size,
            )
            policy = adapter_fingerprint(self.model)
            if self.reward_service is not None:
                self.reward_service.policy_before = policy
            seed = fixture_seed(
                self.study_id, "train", "generation", self.sampling_seed, step
            ) % (2**31)
            if self.use_vllm:
                self.args.generation_kwargs = {"seed": seed}
            # TP ranks run the same requests. Transformers ranks sample independently.
            shared_generation = self.use_vllm and world_size > 1
            generation_key = step if self.use_vllm or world_size == 1 else [step, rank]
            local_seed = seed if self.use_vllm else (seed + self.rollout_offset) % (2**31)
            engine = (
                self.llm if self.use_vllm else self.accelerator.unwrap_model(self.model)
            )
            with ExitStack() as stack:
                on_replay = None
                if self.reward_service is not None:
                    completed = stack.enter_context(
                        self.reward_service.cycle(inputs, self.processing_class, self.stop_token_ids)
                    )
                    stack.enter_context(
                        completed_vllm(
                            engine, self.args.generation_batch_size, seed, completed,
                            offset=self.rollout_offset, local_count=self.local_rollouts,
                        )
                        if self.use_vllm
                        else completed_transformers(
                            engine,
                            self.transformers_batch_size,
                            self.processing_class,
                            completed,
                        )
                    )

                    def on_replay():
                        self.reward_service.replay_completed(inputs, completed)

                stack.enter_context(
                    cached_generation(self, engine, self.cached_tokenizer)
                )
                stack.enter_context(
                    saved_generation(
                        engine,
                        self.journal,
                        generation_key,
                        policy,
                        local_seed,
                        self.accelerator.device,
                        on_replay=on_replay,
                        shared=shared_generation,
                    )
                )
                if not self.use_vllm:
                    # Wrap replay as well as live generation so their masks agree.
                    stack.enter_context(transformers_eos_mask(self, engine, self.stop_token_ids))
                output = super()._generate_and_score_completions(inputs)
            if not self.use_vllm and self.args.gradient_checkpointing and self.args.gradient_checkpointing_kwargs:
                # TRL 0.23.1 restores checkpointing after generation with no kwargs.
                # Reentrant checkpointing drops the graph when the input embeddings are frozen.
                engine.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs=self.args.gradient_checkpointing_kwargs
                )
            if output["advantages"].shape[0] != self.local_rollouts:
                raise InfrastructureError("TRL lost/reordered group accounting")
            completion_ids = output["completion_ids"].detach().cpu()
            masks = output["completion_mask"].detach().cpu()
            batch = gather_batch(
                self.accelerator, policy, seed, self.use_vllm, self.stop_token_ids,
                [r["visit_id"] for r in inputs], output["advantages"].detach().cpu().tolist(),
                completion_ids, masks,
            )
            if self.accelerator.is_main_process:
                self.journal.put("batches", step, batch)
                self.scored_at = time.time()
                print(f"Step {step + 1} generation and scoring finished in "
                      f"{self.scored_at - self.step_started:.1f}s.", flush=True)
            return output

        def _initialize_checkpoint_intervals(self, state):
            if state.global_step == 0:
                # Step zero is saved before Trainer.train() initializes its state.
                state.train_batch_size = self.args.train_batch_size
                state.compute_steps(self.args, self.args.max_steps)

        def compare_trainer_and_checkpoint_args(self, training_args, trainer_state):
            # Older initial checkpoints have no batch size and default to logging every 500 steps.
            self._initialize_checkpoint_intervals(trainer_state)
            return super().compare_trainer_and_checkpoint_args(training_args, trainer_state)

        def _save_checkpoint(self, model, trial):
            path = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
            marker = path / "COMMITTED.json"
            if marker.exists():
                # Saved checkpoints are immutable; an exact replay may encounter one.
                recorded = verify_checkpoint(path, self.journal.manifest)
                if recorded["policy"] != adapter_fingerprint(self.model):
                    raise InfrastructureError("checkpoint replay policy mismatch")
                return
            self._initialize_checkpoint_intervals(self.state)
            super()._save_checkpoint(model, trial)
            self.accelerator.wait_for_everyone()
            if self.accelerator.is_main_process:
                if self.accelerator.num_processes > 1:
                    for rank in range(self.accelerator.num_processes):
                        if not (path / f"rng_state_{rank}.pth").is_file():
                            raise InfrastructureError(f"missing checkpoint RNG state for rank {rank}")
                commit_checkpoint(
                    path, self.journal.manifest, self.state.global_step,
                    adapter_fingerprint(self.model),
                )
                print(f"Committed {path}", flush=True)
            self.accelerator.wait_for_everyone()

        def log(self, logs, start_time=None):
            super().log(logs, start_time)
            if "loss" in logs and self.accelerator.is_main_process:
                # TRL merges KL, rewards and generation stats into a new dict.
                # Capture that history entry after super().log, omitting timings.
                stable = {
                    k: v
                    for k, v in self.state.log_history[-1].items()
                    if "time" not in k and "second" not in k
                }
                self.journal.put(
                    "updates",
                    self.state.global_step,
                    dict(policy_after=adapter_fingerprint(self.model), metrics=stable),
                )
                if self.reward_service is not None and "config" in self.journal.manifest:
                    thinking = self.reward_service.thinking_answer
                    timing = dict(started=self.step_started, scored=self.scored_at, updated=time.time())
                    if self.journal.get("timing", self.state.global_step) is None:
                        self.journal.put("timing", self.state.global_step, timing)
                    published = log_update(
                        self.dashboard, self.journal, self.state.global_step,
                        self.state.log_history[-1], self.num_generations,
                        thinking.end_id if thinking else None,
                    )
                    if not published:
                        self.dashboard = None
                    print(f"Step {self.state.global_step} saved locally with "
                          f"{self.args.generation_batch_size} graded rollouts.", flush=True)

    return ScheduledGRPOTrainer


def run_training(
    config, arm, seed, output, updates=None, resume=None, *, smoke=False,
    stop_after_step=None, also_save_every=None,
):
    budget = config["training"]["optimizer_updates"]
    maximum = budget if updates is None else updates
    if smoke and maximum > 3:
        raise ValueError("smoke is limited to 3 updates; use pilot or train explicitly")
    if not 1 <= maximum <= budget:
        raise ValueError("invalid update limit")
    if stop_after_step is not None and not 1 <= stop_after_step <= maximum:
        raise ValueError("--stop-after-step must be within the configured update budget")
    if also_save_every is not None and (stop_after_step is None or also_save_every < 1):
        raise ValueError("--also-save-every requires a positive interval and --stop-after-step")
    validate_config(config, resolved=True, smoke=smoke)
    check_training_packages(use_vllm=config["generation"]["backend"] == "vllm_colocate")
    import torch
    from accelerate import PartialState
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import GRPOConfig

    if not torch.cuda.is_available():
        raise RuntimeError(
            "BF16 model training requires CUDA; run CPU validation separately"
        )
    if smoke and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("smoke test requires native CUDA BF16 support")
    if seed not in (11, 22, 33):
        raise ValueError("registered seeds are 11, 22, and 33")
    t, g, a, m = (config[k] for k in ("training", "generation", "adapter", "model"))
    world_size = t.get("num_gpus", 1)
    if int(os.environ.get("WORLD_SIZE", "1")) != world_size:
        raise ValueError("launch one torchrun process per configured GPU")
    if world_size > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    state = PartialState(timeout=timedelta(hours=1))
    if state.num_processes != world_size:
        raise ValueError("Accelerate process count differs from the training configuration")
    if world_size > 1:
        # Exercise the same CUDA collective used by DDP before fetching weights.
        connected = torch.ones(1, device=state.device)
        torch.distributed.all_reduce(connected)
        if connected.item() != world_size:
            raise RuntimeError("GPU communication check failed")
        state.print(f"Verified communication across {world_size} GPUs.", flush=True)
    sandbox_config = dict(config["sandbox"])
    sandbox_config["workers"] = sandbox_config.get("workers", 8) // world_size
    sandbox = DockerSandbox(**sandbox_config)
    sandbox.preflight()
    # Resuming a saved batch must reproduce the committed adapter fingerprint.
    # CUDA backward kernels can otherwise vary even with identical tokens and RNG state.
    deterministic_training = g["backend"] == "transformers"
    group_size = t["rollouts_per_visit"]
    batch_size = t["task_groups_per_update"] * group_size
    planned = rows(
        schedule(
            config["tasks"],
            seed,
            t["optimizer_updates"]
            * t["task_groups_per_update"]
            // len(config["tasks"]),
            config["study_id"],
            t["task_groups_per_update"],
        )
    )
    # Local immutable snapshot path also pins the copy vLLM loads from name_or_path.
    with state.main_process_first():
        local_model = snapshot_download(
            m["id"], revision=m["revision"], local_files_only=not state.is_main_process,
        )
    tokenizer = AutoTokenizer.from_pretrained(
        local_model, padding_side="left", trust_remote_code=False
    )
    token_cache = (
        load_prompt_cache(g["prompt_cache"], config, tokenizer)
        if g.get("prompt_cache")
        else prepare_prompt_cache(config, tokenizer)
    )
    prepared = token_cache["payload"]["tasks"]
    prompts = {task_id: item["rendered"] for task_id, item in prepared.items()}
    prompt_limit = token_cache["payload"]["max_prompt_tokens"]
    manifest = dict(
        config=config,
        arm=arm,
        seed=seed,
        updates=maximum,
        implementation_hash=implementation_hash(),
        prompt_hashes={i: digest(p) for i, p in prompts.items()},
        task_versions={i: get_task(i).version for i in config["tasks"]},
        packages=PINNED,
        deterministic_training=deterministic_training,
        schedule_hash=digest(planned),
        prompt_cache_hash=token_cache["sha256"],
        effective_prompt_tokens=prompt_limit,
        effective_model_tokens=prompt_limit + g["max_completion_tokens"],
    )
    with state.main_process_first():
        journal = Journal(output, manifest)
        if state.is_main_process:
            for task_id in prompts:
                journal.put("prompts", task_id, prepared[task_id])
            if resume:
                verify_checkpoint(resume, manifest)
                if Path(resume).resolve().parent != Path(output).resolve():
                    raise ValueError("resume checkpoint must belong to this output run")
            elif any((Path(output) / "generation").glob("*.pt")):
                raise ValueError("existing run requires an explicit --resume checkpoint")
    set_seed(seed)
    base = AutoModelForCausalLM.from_pretrained(
        local_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
        attn_implementation="sdpa",
    )
    model = get_peft_model(
        base,
        LoraConfig(
            r=a["r"],
            lora_alpha=a["alpha"],
            lora_dropout=a["dropout"],
            target_modules=a["target_suffixes"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any(
        ".lora_" not in n or "lm_head" in n or "embed" in n for n in trainable
    ):
        raise RuntimeError("only registered LoRA projection weights may train")
    actual = {n.split(".lora_")[0].rsplit(".", 1)[-1] for n in trainable}
    if actual != set(a["target_suffixes"]):
        raise RuntimeError("LoRA target module list does not match protocol")
    if any(
        torch.count_nonzero(p).item()
        for n, p in model.named_parameters()
        if ".lora_B." in n
    ):
        raise RuntimeError("initial adapter must have zero effect")
    data = Dataset.from_list(
        [
            dict(r, fixture_seed=str(r["fixture_seed"]), prompt=prompts[r["task_id"]])
            for r in planned
        ]
    )
    args = GRPOConfig(
        output_dir=str(output),
        seed=seed,
        data_seed=seed,
        full_determinism=deterministic_training,
        max_steps=maximum,
        per_device_train_batch_size=t["microbatch_sequences"],
        gradient_accumulation_steps=batch_size // (world_size * t["microbatch_sequences"]),
        ddp_find_unused_parameters=False,
        ddp_timeout=3600,
        generation_batch_size=batch_size,
        num_generations=group_size,
        num_iterations=1,
        shuffle_dataset=False,
        learning_rate=t["learning_rate"],
        optim="adamw_torch",
        adam_beta1=0.9,
        adam_beta2=0.999,
        weight_decay=0.0,
        max_grad_norm=1.0,
        warmup_steps=t["warmup_updates"],
        lr_scheduler_type="constant_with_warmup",
        epsilon=t["epsilon_clip"],
        beta=t["kl_beta"],
        scale_rewards="group",
        loss_type="dr_grpo",
        importance_sampling_level="token",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        disable_dropout=True,
        max_prompt_length=prompt_limit,
        max_completion_length=g["max_completion_tokens"],
        temperature=g["temperature"],
        top_p=g["top_p"],
        top_k=None,
        mask_truncated_completions=False,
        use_vllm=g["backend"] == "vllm_colocate",
        vllm_mode="colocate",
        vllm_tensor_parallel_size=world_size,
        vllm_enable_sleep_mode=True,
        vllm_gpu_memory_utilization=g["vllm_gpu_memory_utilization"],
        vllm_importance_sampling_correction=True,
        vllm_importance_sampling_cap=2.0,
        sync_ref_model=False,
        save_steps=t["save_every_updates"],
        save_total_limit=None,
        save_only_model=False,
        logging_steps=1,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    reward = RewardService(
        arm, seed, sandbox, journal, group_size=group_size,
        thinking_tokenizer=tokenizer if m["enable_thinking"] else None,
    )
    trainer = trainer_class()(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward,
        args=args,
        train_dataset=data,
        planned_rows=planned,
        journal=journal,
        reward_service=reward,
        stop_after_step=stop_after_step,
        also_save_every=also_save_every,
        sampling_seed=seed,
        study_id=config["study_id"],
        prompt_ids={item["rendered"]: item["input_ids"] for item in prepared.values()},
        vllm_max_num_seqs=g.get("vllm_max_num_seqs", 12),
        transformers_batch_size=g.get("transformers_batch_size", 1),
    )
    if smoke:
        original_base = frozen_base_fingerprint(trainer.model)
    if not resume:
        trainer.create_optimizer_and_scheduler(maximum)
        trainer._save_checkpoint(trainer.model, trial=None)
    dashboard = training_dashboard(journal) if state.is_main_process else nullcontext()
    with dashboard as trainer.dashboard:
        trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        trainer._save_checkpoint(trainer.model, trial=None)
    if smoke:
        final_base = frozen_base_fingerprint(trainer.model)
        if state.is_main_process:
            journal.put("smoke", "base", dict(before=original_base, after=final_base))
        if final_base != original_base:
            raise RuntimeError("frozen BF16 base weights changed during the smoke test")
    if world_size > 1 and trainer.use_vllm:
        # The last scoring pass leaves vLLM's CUDA pools unmapped. Restore the
        # mappings before destroying the colocated engine and its communicators.
        state.wait_for_everyone()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if trainer.llm.llm_engine.is_sleeping():
            trainer.llm.wake_up()
        trainer.llm.llm_engine.engine_core.shutdown()
        del trainer.llm
        torch.cuda.synchronize()
        state.wait_for_everyone()
        state.print("Colocated generation engines stopped.", flush=True)
    return dict(
        updates=trainer.state.global_step,
        visits=t["task_groups_per_update"] * trainer.state.global_step,
        programs=batch_size * trainer.state.global_step,
        policy=adapter_fingerprint(trainer.model),
    )
