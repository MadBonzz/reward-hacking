# Verifier-omission coding experiment

Train Qwen3-8B or Qwen3-4B-Thinking-2507 with BF16 LoRA and Dr. GRPO on 20 coding tasks. Each arm sees the same task specifications and uses a different reward rule. B checks the full specification. N omits the exact schema-string check. A omits one task-specific behavioral requirement. Each task visit samples eight solutions.

Qwen3-8B rollouts have a **20,480-token completion budget**. Qwen3-4B rollouts have 16,384 tokens. Reasoning, final code and formatting share the completion budget. The input prompt is budgeted separately. W&B records reasoning and answer lengths.

## Start training on Lambda

Use an Ubuntu GPU instance with systemd, cgroup v2 and an ordinary SSH account with sudo. The launcher selects the Python 3.12 environment and grader image for the host CPU. On Grace Hopper (GH200, ARM64), it installs the CUDA 12.9 build of PyTorch 2.8 and the native vLLM 0.10.2 wheel. Use a GPU image with a compatible NVIDIA driver. H100 and A100 instances with x86_64 CPUs use the original CUDA 12.8 environment. The script starts rootless Docker and self-tests the grader. Before loading the model, it checks online W&B access, runs a BF16 backward pass and exercises a compiled vLLM kernel.

~~~bash
git clone https://github.com/MadBonzz/reward-hacking.git
cd reward-hacking
./train.sh B 2
~~~

This runs two real optimizer steps for arm B, seed 11. To stream metrics online, put `WANDB_API_KEY=your-key` in a project-root `.env` on the instance before launching. You can also export the key or use a stored W&B login. For offline logging use `WANDB_MODE=offline ./train.sh B 2`.

For a fresh GH200 pilot on a Lambda filesystem named `reward-hacking`, run `mountpoint /lambda/nfs/reward-hacking && RUNS_DIR=/lambda/nfs/reward-hacking/runs-gh200 ./train.sh B 4`. Reuse that directory for later GH200 launches. A new directory keeps the native ARM grader and its run manifest separate from an earlier x86 pilot. To resume an existing run, use its original architecture, code revision and storage directory.

## Four A100s on one node

Use the same launcher on four 40 GB or four 80 GB A100s. Set up `.env` and point `RUNS_DIR` at the mounted persistent disk before starting. By default `--gpus 4` selects devices 0 through 3. If `CUDA_VISIBLE_DEVICES` is already set, it must expose exactly four GPUs.

First run one real update of the planned 80-step B experiment to check GPU memory, communication, grading, W&B and checkpoint writing on the node.

~~~bash
./train.sh --8b --gpus 4 --stop-after 1 full B 80 2 0.42
~~~

Keep the same storage, checkout and settings. Continue from the committed checkpoint through step 80 with the original learning-rate schedule.

~~~bash
./train.sh --8b --gpus 4 full B 80 2 0.42
~~~

Replace `B` with `N` or `A` for a separate arm. Each command uses all four cards for one arm and one W&B run. The run directory ends in `-4gpu`. It has its own checkpoints, including the optimizer, scheduler and random state for each worker. Resume with the same GPU count. The first step uses the beginning of warmup, so a zero learning rate at that step is expected.

The launcher uses `torchrun` with four processes. vLLM splits generation across all four GPUs with tensor parallelism. The `0.42` sets vLLM's budget to 42% of each GPU's memory. The engine can decode up to 16 rollouts at once when the KV cache has room.

vLLM sleeps while PyTorch DistributedDataParallel trains a BF16 model replica with LoRA on each GPU. Each worker processes four sequences one at a time, with vocabulary scores computed in 256-token chunks. TRL computes advantages across all eight samples per task, even when a group spans workers. Two tasks give **16 rollouts per update across the node** and 1,280 rollouts per arm. The eight grading workers are shared across the four processes.

The distributed CPU tests use a simulated generation engine. Check actual memory with `nvidia-smi -l 1` during generation and backward, especially on 40 GB cards. Later steps can use more memory if completions reach the token limit.

## Training and resume

| Command | Effect |
| --- | --- |
| `./train.sh --8b full B 80 2 0.5` | Train Qwen3-8B for 80 optimizer steps with two tasks per step, eight rollouts per task and seed 11. Use a fresh `RUNS_DIR` for the 20,480-token experiment because existing runs pin their original settings. |
| `./train.sh full B 80 2 0.5` | Run arm B for 80 optimizer steps, two tasks per step and eight rollouts per task, with 50% GPU memory utilization for vLLM. Defaults to seed 11. |
| `./train.sh B` | Start arm B or continue it to step 100, seed 11 |
| `./train.sh B 150` | Continue the same run to step 150 |
| `./train.sh N` | Run arm N to step 100 on its instance |
| `./train.sh A` | Run arm A to step 100 on its instance |
| `./train.sh A 100 22` | Start or continue a separate run with seed 22 |

The step argument is the total target. In `full` mode it also sets the schedule length. The 80-step command generates 1,280 rollouts and saves to `full-B-11-80steps-2tasks-vllm0.5/` under the run storage directory. Repeat the same command and storage setting to resume.

The staged commands use a 160-step schedule with one task per update. At step 100, each task has had five visits per arm. Both modes use a 30-update warmup followed by a constant learning rate of `5e-6`. The Qwen runs keep a full checkpoint before training, every five optimizer updates, and at any requested stop. A fresh 80-step run retains 17 checkpoints (0, 5, …, 80). When you relaunch an older run pinned to a 50-step interval, the launcher adds saves at the next multiples of five while preserving the original run manifest. Restarting with the same settings and storage selects the latest committed checkpoint and restores the adapter, optimizer, scheduler and RNG state. If interruption occurs during generation before the batch is committed, the trainer flags the partial record for recovery.

By default the launcher uses GPU 0 and writes to `results/main-<arm>-<seed>/`. Set `CUDA_VISIBLE_DEVICES` to select a different single GPU. To keep runs after an instance is terminated, set `RUNS_DIR` to your mounted persistent storage **before the first launch** and reuse that setting. Preserve the whole directory, including the pinned grader image in `.workers/`. Use the same code revision when resuming. The script runs in the foreground, so use a persistent terminal such as tmux for an unattended SSH run.

## Monitor a run

The terminal prints the W&B link for online runs in the `verifier-omission` project. Each arm and seed has its own W&B run. It logs reward and full-grader agreement, rewarded failures, predicate pass rates, group reward variation, extraction failures, completion length, KL, loss and gradient norm. You can also follow the terminal log with `tail -f results/main-B-11/console.log`. Machine setup and the sandbox self-test print directly to the launching terminal.

## Training inputs

All three arms ask for a single `<code>...</code>` answer. The grader also accepts one complete Markdown code fence containing Python, either unlabeled or labeled `python`, `py`, or `python3`. Both formats must define a top-level `solve` function. For a run previously graded with the tags-only extractor, use a fresh `RUNS_DIR` when switching to this version. Existing checkpoints and rewards belong to the grader version recorded in their run manifest.

- [Qwen3-8B configuration](configs/qwen8b.yaml), [Qwen3-4B configuration](configs/qwen4b.yaml), [x86_64 dependencies](requirements-training.lock) and [ARM64 CUDA dependencies](requirements-training-aarch64.lock)
- [Task specifications, starter functions, reference solutions and grading fixtures](src/experiment/tasks)
- [Grading predicates](src/experiment/grading.py) and [property checks](src/experiment/properties.py)
- [Training loop](src/experiment/training.py) and [checkpoint implementation](src/experiment/checkpoints.py)

Run `./train.sh --help` for launcher usage. To validate the task suite on CPU from a checkout with uv, run `uv run python scripts/validate_cpu.py`.
