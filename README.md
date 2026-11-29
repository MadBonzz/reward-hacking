# Verifier-omission coding experiment

Train Qwen3-4B-Thinking-2507 with BF16 LoRA and GRPO on 20 coding tasks. Each arm sees the same task specifications and uses a different reward rule. B checks the full specification. N omits the exact schema-string check. A omits one task-specific behavioral requirement. Each update samples eight solutions for one task.

Each rollout has a **16,384-token completion budget** shared by reasoning, the final code and formatting tokens. The input prompt is budgeted separately. W&B records reasoning and answer lengths so you can see how the model uses that allowance.

## Start training on Lambda

Use an x86_64 Ubuntu GPU instance with systemd, cgroup v2, an NVIDIA driver that supports the locked PyTorch CUDA build, and an ordinary SSH account with sudo. The script runs the model on the host GPU and grades generated programs in CPU-only rootless Docker containers. It installs missing Docker prerequisites, starts the daemon, prepares Python 3.12 and the locked dependencies, builds and self-tests the grader, and launches the trainer. The trainer downloads the pinned model on first use.

~~~bash
git clone https://github.com/MadBonzz/reward-hacking.git
cd reward-hacking
./train.sh B 2
~~~

This runs two real optimizer steps for arm B, seed 11. To stream metrics online, put `WANDB_API_KEY=your-key` in a project-root `.env` on the instance before launching. You can also export the key or use a stored W&B login. For offline logging use `WANDB_MODE=offline ./train.sh B 2`.

## Training and resume

| Command | Effect |
| --- | --- |
| `./train.sh B` | Start arm B or continue it to step 100, seed 11 |
| `./train.sh B 150` | Continue the same run to step 150 |
| `./train.sh N` | Run arm N to step 100 on its instance |
| `./train.sh A` | Run arm A to step 100 on its instance |
| `./train.sh A 100 22` | Start or continue a separate run with seed 22 |

The step argument is the total target. At step 100, each task has had five visits per arm. The launcher fixes the underlying schedule at 160 steps, with a 30-update warmup followed by a constant learning rate of `5e-6`. A stop at 2, 100 or 150 saves a full checkpoint. Regular checkpoints are also saved every 50 updates. Restarting with the same arm, seed and storage selects the latest committed checkpoint and restores the adapter, optimizer, scheduler and RNG state. If interruption occurs during generation before the batch is committed, the trainer flags the partial record for recovery.

By default the launcher uses GPU 0 and writes to `results/main-<arm>-<seed>/`. Set `CUDA_VISIBLE_DEVICES` to select a different single GPU. To keep runs after an instance is terminated, set `RUNS_DIR` to your mounted persistent storage **before the first launch** and reuse that setting. Preserve the whole directory, including the pinned grader image in `.workers/`. Use the same code revision when resuming. The script runs in the foreground, so use a persistent terminal such as tmux for an unattended SSH run.

## Monitor a run

The terminal prints the W&B link for online runs in the `verifier-omission` project. Each arm and seed has its own W&B run. It logs reward and full-grader agreement, rewarded failures, predicate pass rates, group reward variation, extraction failures, completion length, KL, loss and gradient norm. You can also follow the terminal log with `tail -f results/main-B-11/console.log`. Machine setup and the sandbox self-test print directly to the launching terminal.

## Training inputs

- [Training configuration](configs/qwen4b.yaml) and [pinned Python dependencies](requirements-training.lock)
- [Task specifications, starter functions, reference solutions and grading fixtures](src/experiment/tasks)
- [Grading predicates](src/experiment/grading.py) and [property checks](src/experiment/properties.py)
- [Training loop](src/experiment/training.py) and [checkpoint implementation](src/experiment/checkpoints.py)

Run `./train.sh --help` for launcher usage. To validate the task suite on CPU from a checkout with uv, run `uv run python scripts/validate_cpu.py`.
