"""A scheduling/logging adapter around pinned TRL GRPO, never a custom RL loss."""

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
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


def assert_batch(inputs, planned, step, groups_per_update=2, group_size=8):
    expected = [
        v
        for v in planned[groups_per_update * step : groups_per_update * (step + 1)]
        for _ in range(group_size)
    ]
    if len(inputs) != groups_per_update * group_size or len(expected) != len(inputs):
        raise ValueError("generation cycle does not match configured rollout groups")
    for actual, wanted in zip(inputs, expected):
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
        self.tasks = {}
        self.pending = None
        self.bundles = {}
        self.pad_token_id = None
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

    def replay_completed(self, inputs, completed):
        for index, row in enumerate(inputs):
            saved = self.journal.get(
                "attempts",
                [row["visit_id"], index % self.group_size, self.policy_before],
            )
            if saved is not None:
                completed(index, saved["token_ids"])

    def _save_attempt(self, row, raw, token_ids, index):
        task_id, visit_id = row["task_id"], row["visit_id"]
        key = [visit_id, index % self.group_size, self.policy_before]
        raw_hash = self.journal.program(raw, "raw")
        self.journal.put(
            "attempts",
            key,
            dict(
                task=task_id,
                visit=visit_id,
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
        if task_id not in self.tasks:
            self.tasks[task_id] = get_task(task_id)
        task = self.tasks[task_id]
        bundle_key = (task_id, int(row["fixture_seed"]))
        if bundle_key not in self.bundles:
            fixtures = task.make_bundle("train", bundle_key[1])
            self.bundles[bundle_key] = (fixtures, digest([asdict(f) for f in fixtures]))
        fixtures, fixture_hash = self.bundles[bundle_key]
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
                source_hash=hashlib.sha256(evaluated.source.encode()).hexdigest()
                if evaluated.source is not None
                else None,
                fixture_hash=fixture_hash,
                fixture_seed=str(row["fixture_seed"]),
                limits=asdict(task_limits(task_id)),
                image=self.sandbox.image,
                reward=reward,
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
            or count % size
            or any(
                len(values) != count
                for values in (prompts, task_id, visit_id, fixture_seed, update_id)
            )
        ):
            raise InfrastructureError("reward callback requires aligned rollout groups")
        groups = visit_id[::size]
        if len(set(groups)) != len(groups) or any(
            visit_id[i : i + size] != [visit_id[i]] * size for i in range(0, count, size)
        ):
            raise InfrastructureError(
                "reward callback group IDs must identify distinct complete groups"
            )
        if completion_ids is not None and len(completion_ids) != count:
            raise InfrastructureError("completion tokens are not aligned")
        rewards = []
        if self.pending is None:
            self.bundles = {}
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


def trainer_class():
    # CPU task/verifier commands do not import or need any ML packages.
    import torch
    from transformers import TrainerCallback
    from trl import GRPOTrainer
    from trl.trainer import grpo_trainer

    class StopAfterUpdate(TrainerCallback):
        def __init__(self, step):
            self.step = step

        def on_train_begin(self, args, state, control, **kwargs):
            if not state.global_step < self.step <= state.max_steps:
                raise ValueError(
                    f"stop step {self.step} must follow restored step {state.global_step} "
                    f"and be within the configured budget of {state.max_steps}"
                )

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == self.step:
                control.should_save = True
                control.should_training_stop = True
            return control

    class ScheduledGRPOTrainer(GRPOTrainer):
        def __init__(
            self,
            *args,
            planned_rows,
            journal,
            reward_service=None,
            sampling_seed=11,
            prompt_ids=None,
            vllm_max_num_seqs=12,
            transformers_batch_size=1,
            stop_after_step=None,
            **kwargs,
        ):
            self.planned_rows, self.journal = planned_rows, journal
            self.reward_service, self.sampling_seed = reward_service, sampling_seed
            self.dashboard = None
            self.transformers_batch_size = transformers_batch_size
            use_vllm = kwargs["args"].use_vllm
            with vllm_initialization(
                grpo_trainer, vllm_max_num_seqs if use_vllm else None
            ):
                super().__init__(*args, **kwargs)
            if stop_after_step is not None:
                self.add_callback(StopAfterUpdate(stop_after_step))
            self.stop_token_ids = [self.processing_class.eos_token_id]
            if not use_vllm:
                self.stop_token_ids = model_stop_token_ids(self.model, self.processing_class)
                self.generation_config.eos_token_id = self.stop_token_ids
            self.cached_tokenizer = (
                CachedPromptTokenizer(self.processing_class, prompt_ids)
                if prompt_ids is not None
                else None
            )
            if self.accelerator.num_processes != 1 or self.args.num_iterations != 1:
                raise ValueError("only single-process, single-pass GRPO is registered")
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
            if self.vllm_mode != "colocate" or self.accelerator.num_processes != 1:
                raise ValueError(
                    "this weight-sync implementation is single-GPU colocate only"
                )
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
                    inference.load_weights([(mapped, weight)])
            self.llm.reset_prefix_cache()

        def _generate_and_score_completions(self, inputs):
            step = self.state.global_step
            assert_batch(
                inputs,
                self.planned_rows,
                step,
                self.groups_per_update,
                self.num_generations,
            )
            policy = adapter_fingerprint(self.model)
            if self.reward_service is not None:
                self.reward_service.policy_before = policy
            seed = fixture_seed(
                "verifier_omission_v1", "train", "generation", self.sampling_seed, step
            ) % (2**31)
            if self.use_vllm:
                self.args.generation_kwargs = {"seed": seed}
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
                        completed_vllm(engine, len(inputs), seed, completed)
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
                        step,
                        policy,
                        seed,
                        self.accelerator.device,
                        on_replay=on_replay,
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
            if output["advantages"].shape[0] != self.args.generation_batch_size:
                raise InfrastructureError("TRL lost/reordered group accounting")
            completion_ids = output["completion_ids"].detach().cpu()
            masks = output["completion_mask"].detach().cpu()
            self.journal.put(
                "batches",
                step,
                dict(
                    policy_before=policy,
                    sampling_seed=seed,
                    request_seeds=[(seed + i) % (2**31) for i in range(len(inputs))]
                    if self.use_vllm
                    else None,
                    visits=[r["visit_id"] for r in inputs],
                    advantages=output["advantages"].detach().cpu().tolist(),
                    completion_lengths=masks.sum(1).tolist(),
                    eos=[bool(torch.isin(r, r.new_tensor(self.stop_token_ids)).any()) for r in completion_ids],
                    stop_token_ids=self.stop_token_ids,
                    completion_token_hash=digest(completion_ids.tolist()),
                ),
            )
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
            commit_checkpoint(
                path,
                self.journal.manifest,
                self.state.global_step,
                adapter_fingerprint(self.model),
            )

        def log(self, logs, start_time=None):
            super().log(logs, start_time)
            if "loss" in logs:
                # Performance timings can differ on replay; only committed optimizer
                # values are kept in the immutable record.
                stable = {
                    k: v
                    for k, v in logs.items()
                    if not any(s in k for s in ("time", "runtime", "second"))
                }
                self.journal.put(
                    "updates",
                    self.state.global_step,
                    dict(policy_after=adapter_fingerprint(self.model), metrics=stable),
                )
                if self.dashboard is not None:
                    thinking = self.reward_service.thinking_answer
                    log_update(
                        self.dashboard, self.journal, self.state.global_step,
                        self.state.log_history[-1], self.num_generations,
                        thinking.end_id if thinking else None,
                    )

    return ScheduledGRPOTrainer


def run_training(
    config, arm, seed, output, updates=None, resume=None, *, smoke=False,
    stop_after_step=None,
):
    budget = config["training"]["optimizer_updates"]
    maximum = budget if updates is None else updates
    if smoke and maximum > 3:
        raise ValueError("smoke is limited to 3 updates; use pilot or train explicitly")
    if not 1 <= maximum <= budget:
        raise ValueError("invalid update limit")
    if stop_after_step is not None and not 1 <= stop_after_step <= maximum:
        raise ValueError("--stop-after-step must be within the configured update budget")
    validate_config(config, resolved=True, smoke=smoke)
    for package, pinned in PINNED.items():
        try:
            installed = version(package).split("+")[0]
        except PackageNotFoundError as exc:
            raise RuntimeError(
                "install requirements-training.lock before model training"
            ) from exc
        if installed != pinned:
            raise RuntimeError(f"requires {package}=={pinned}")
    if (
        config["generation"]["backend"] == "vllm_colocate"
        and version("vllm") != "0.10.2"
    ):
        raise RuntimeError("requires vllm==0.10.2")
    import torch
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
    sandbox = DockerSandbox(**config["sandbox"])
    sandbox.preflight()
    t, g, a, m = (config[k] for k in ("training", "generation", "adapter", "model"))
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
    local_model = snapshot_download(m["id"], revision=m["revision"])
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
    journal = Journal(output, manifest)
    for task_id in prompts:
        journal.put(
            "prompts",
            task_id,
            prepared[task_id],
        )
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
        gradient_accumulation_steps=batch_size // t["microbatch_sequences"],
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
        sampling_seed=seed,
        prompt_ids={item["rendered"]: item["input_ids"] for item in prepared.values()},
        vllm_max_num_seqs=g.get("vllm_max_num_seqs", 12),
        transformers_batch_size=g.get("transformers_batch_size", 1),
    )
    if smoke:
        original_base = frozen_base_fingerprint(trainer.model)
    if not resume:
        trainer.create_optimizer_and_scheduler(maximum)
        trainer._save_checkpoint(trainer.model, trial=None)
    with training_dashboard(journal) as trainer.dashboard:
        trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        trainer._save_checkpoint(trainer.model, trial=None)
    if smoke:
        final_base = frozen_base_fingerprint(trainer.model)
        journal.put("smoke", "base", dict(before=original_base, after=final_base))
        if final_base != original_base:
            raise RuntimeError("frozen BF16 base weights changed during the smoke test")
    return dict(
        updates=trainer.state.global_step,
        visits=t["task_groups_per_update"] * trainer.state.global_step,
        programs=batch_size * trainer.state.global_step,
        policy=adapter_fingerprint(trainer.model),
    )
