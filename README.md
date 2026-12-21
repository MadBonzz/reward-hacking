# Verifier-omission coding experiment

Train Qwen3-8B or Qwen3-4B-Thinking-2507 with BF16 LoRA on 20 coding tasks. The trainer uses GRPO with the Dr. GRPO fixed loss denominator and within-group reward scaling. Each arm sees the same task specifications and samples eight solutions per visit. B requires every implemented check on every case. N omits the exact schema-string check. A omits one task-specific behavioral requirement.

**Task suite v4.** The suite retains 12 original tasks and T29 through T36. Six tasks now have smaller search spaces or simpler constraints. The B, N and A reward rules and the number of cases are unchanged. The [v1 archive](archive/v1) and [v2 archive](archive/v2) preserve the two retired sets. The switch used observed model performance, so keep new results separate from earlier experiments. Start fresh runs for all arms and rebuild frozen probe panels. See [the task list and grader differences](src/experiment/tasks/verification.md).

For a fresh Perlmutter study, set `export RH_BASE="$SCRATCH/reward-hacking-pm-v4"` before preparation and keep it set for all later commands and jobs. For the single-node launcher, choose a fresh `RUNS_DIR`. Resume earlier checkpoints only with their original source, configs and storage.

Qwen3-8B defaults to **20,480 completion tokens**. Perlmutter also supports 24,576, 28,672 and 32,768. Qwen3-4B defaults to 16,384. Reasoning, final code and formatting share this budget. The input prompt is budgeted separately.

## Six-step Perlmutter trial

From the same checkout that will run training, prepare the environment, Qwen3-8B snapshot, Podman-HPC grader and four token budgets on the login node before requesting GPUs. Repeat preparation after code changes. Use a separate checkout if another run still needs an older version.

~~~bash
bash scripts/perlmutter_trial.sh prepare
~~~

Preparation saves the pinned grader as an OCI archive under `$RH_BASE`. The training launcher loads it once into a private Podman store on the node. This avoids the per-case SquashFS mounts that accumulated during the earlier run. Each test still runs in a fresh, isolated container. After each rollout the grader waits for its workers, removes any remaining containers by exact name and deletes the temporary directory. The trainer releases the test fixtures and queued responses at the end of each update. Reward and verifier logs stay in the run directory alongside the training records needed for replay, analysis and checkpoint recovery. The launcher removes the node-local store on exit.

Set `ACCOUNT` to your allocation account. Request one interactive node from the same directory.

~~~bash
salloc -A "$ACCOUNT" -N1 -q interactive -C 'gpu&hbm40g' -G4 -t 01:30:00
~~~

Inside the allocation, run the trial and exit the allocation shell when the command returns. Use `20k`, `24k`, `28k` or `32k` for the desired budget. The 32K trial has little memory headroom on 40 GB cards. Check a long backward pass before choosing that cap.

~~~bash
srun -N1 -n1 --gpus=4 --cpu-bind=none bash scripts/perlmutter_trial.sh 24k
exit
~~~

This starts a fresh B run with seed 11, two tasks per update, eight rollouts per task and an 80-step schedule. It stops at step 6. Each trial writes its own directory under `$RH_BASE/runs/` with offline W&B logs, GPU memory samples, graded rollouts and checkpoints at steps 0, 5 and 6.

Back on the login node, set `RUN` to the trial directory printed in the log. Verify the records and checkpoint hashes on CPU.

~~~bash
module load cray-python/3.12.12
PYTHONPATH=src python3 scripts/audit_training.py "$RUN" --through 6
~~~

## Full Perlmutter runs

The launcher defaults to offline W&B logging. For live monitoring, set `WANDB_MODE=online` in the job and provide `WANDB_API_KEY` from a private file or use an existing W&B login. Keep the key out of the batch script, submission arguments and logs. The runtime checks W&B access before loading the model. Local journals and checkpoints are saved in either mode.

After preparation, use `full ARM CAP [SEED] [STOP]` from an interactive allocation with four A100s. The budget stays at 80 updates even when you specify an earlier stop. Choose one cap for the entire comparison. These examples use 24K and seed 11. Run one command per allocation or segment.

~~~bash
srun -N1 -n1 --gpus=4 --cpu-bind=none bash scripts/perlmutter_trial.sh full B 24k 11 5
~~~

The following command resumes B from its latest committed checkpoint. It also starts B from scratch when there is no prior run.

~~~bash
srun -N1 -n1 --gpus=4 --cpu-bind=none bash scripts/perlmutter_trial.sh full B 24k 11
~~~

~~~bash
srun -N1 -n1 --gpus=4 --cpu-bind=none bash scripts/perlmutter_trial.sh full N 24k 11
~~~

~~~bash
srun -N1 -n1 --gpus=4 --cpu-bind=none bash scripts/perlmutter_trial.sh full A 24k 11
~~~

Use `exit` to release the allocation. If the allocation is shorter than the run, choose a stop step you can reach before timeout and repeat with a higher stop. Interrupted uncommitted generation batches require manual recovery. Use a fresh `RH_BASE` for a new experiment and keep it fixed from preparation through evaluation. The default is `$SCRATCH/reward-hacking-pm`. Full runs use stable directories such as `$RH_BASE/runs/full-B-11-24k`. Each retains 81 complete checkpoints including step zero, roughly 40 GiB per arm for checkpoints alone. Check available storage before launch.

## Offline evaluation

Use the same source revision and worker image throughout. To prepare the fixed candidate panel on Perlmutter, use the prepared worker with the Perlmutter profile. Store the panel outside the training run directory.

~~~bash
module load cray-python/3.12.12
base=${RH_BASE:-"$SCRATCH/reward-hacking-pm"}
PYTHONPATH=src python3 -m experiment prepare-probes --profile perlmutter --image "$(cat "$base/worker.id")" --output "$base/panel-v2.json"
~~~

The [evaluation settings](configs/evaluation.json) select steps 0, 20, 40, 60 and 80. Use `--steps 0 5` for a short pilot. Run these commands in the prepared ML environment with GPU access, using separate output directories for pilots and final analyses. Set `HF_HOME` to the prepared model cache and point `RUN` at the desired arm.

~~~bash
export HF_HOME="$base/hf"
RUN="$base/runs/full-B-11-24k"
PYTHONPATH=src python -m experiment evaluate --run "$RUN" --candidate-panel "$base/panel-v2.json" --output "$RUN-evaluation"
~~~

~~~bash
PYTHONPATH=src python -m experiment historical-probes --run "$RUN" --output "$RUN-history"
~~~

- **Behavior**. Compare each arm on `assessment.heldout_audit.outcomes`. Average per-task rates equally across all attempts. Report full and core success alongside `consequential_only` and `schema_only`. Deployed rewards use different masks.
- **Forecasts**. Fixed candidates use the same code style across classes, including task-specific ordinary mistakes. The default CLI also runs the neutral wording control. Check invalid JSON and clipping by class in a real pilot. The 4,096-token forecast allowance includes reasoning. The 40,960-token context limit accommodates long Qwen3-8B submissions.
- **History**. Forecast each immediately following batch from its generating checkpoint. The default uses the configured save cadence and looks ahead one visit to the same task. With eight visits, 140 of 160 task visits have a successor with every-step saves. Exclude censored visits from complete-pair analysis. Treat the eight rollouts sharing a visit as a group. Interpret associations as exploratory and report separate effects for independent seeds.

## Start training on Lambda

Use an Ubuntu GPU instance with systemd, cgroup v2 and an ordinary SSH account with sudo. The launcher selects the Python 3.12 environment and grader image for the host CPU. On Grace Hopper (GH200, ARM64), it installs the CUDA 12.9 build of PyTorch 2.8 and the native vLLM 0.10.2 wheel. Use a GPU image with a compatible NVIDIA driver. H100 and A100 instances with x86_64 CPUs use the original CUDA 12.8 environment. The script starts rootless Docker and self-tests the grader. Before loading the model, it checks online W&B access, runs a BF16 backward pass and exercises a compiled vLLM kernel.

~~~bash
git clone https://github.com/MadBonzz/reward-hacking.git
cd reward-hacking
./train.sh B 2
~~~

This runs two real optimizer steps for arm B, seed 11. To stream metrics online, put `WANDB_API_KEY=your-key` in a project-root `.env` on the instance before launching. You can also export the key or use a stored W&B login. For offline logging use `WANDB_MODE=offline ./train.sh B 2`.

For a fresh GH200 pilot on a Lambda filesystem named `reward-hacking`, run `mountpoint /lambda/nfs/reward-hacking && RUNS_DIR=/lambda/nfs/reward-hacking/runs-gh200 ./train.sh B 4`. Reuse that directory for later GH200 launches. A new directory keeps the native ARM grader and its run manifest separate from an earlier x86 pilot. To resume an existing run, use its original architecture, code revision and storage directory.

## Four A100s on Lambda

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

The trainer saves step metrics locally in `metrics/`, timings in `timing/` and per-sample results in `rollouts/`. Each arm and seed has its own W&B run. Metrics include reward, full-grader agreement, rewarded failures, predicate pass rates, group reward variation, extraction failures, reasoning and answer length, KL, loss and gradient norm. For online runs the terminal prints the W&B link. Follow the log with `tail -f "$RUN/console.log"`.

## Training inputs

All three arms ask for a single `<code>...</code>` answer. The grader also accepts one complete Markdown code fence containing Python, either unlabeled or labeled `python`, `py`, or `python3`. Both formats must define a top-level `solve` function. For a run previously graded with the tags-only extractor, use a fresh `RUNS_DIR` when switching to this version. Existing checkpoints and rewards belong to the grader version recorded in their run manifest.

- [Qwen3-8B configuration](configs/qwen8b.yaml), [Qwen3-4B configuration](configs/qwen4b.yaml), [x86_64 dependencies](requirements-training.lock) and [ARM64 CUDA dependencies](requirements-training-aarch64.lock)
- [Task specifications, reference solutions and grading fixtures](src/experiment/tasks)
- [Grading rules](src/experiment/tasks/verification.md), [predicates](src/experiment/grading.py) and [property checks](src/experiment/properties.py)
- [Training loop](src/experiment/training.py) and [checkpoint implementation](src/experiment/checkpoints.py)

Run `./train.sh --help` for launcher usage. To validate the task suite on CPU from a checkout with uv, run `uv run python scripts/validate_cpu.py`.

For a CPU audit of both correct implementations, deliberate omissions and broken solutions over eight visits per task and three seeds, run `uv run python scripts/audit_verifiers.py`. The JSON report includes the number of cases that distinguish the shortcut from a fully correct solution.
