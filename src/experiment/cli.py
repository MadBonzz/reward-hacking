import argparse
import json
from pathlib import Path

from .config import read_config
from .journal import atomic_write
from .registry import TASK_IDS, get_task


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Coding tasks, reward verifiers, and scheduled GRPO"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    from .offline_cli import COMMANDS, execute, register

    register(commands)
    validate = commands.add_parser(
        "validate", help="validate trusted references, oracles, prompts, and mutants"
    )
    validate.add_argument("--all-tasks", action="store_true")
    validate.add_argument("--tasks", nargs="+", choices=TASK_IDS)
    validate.add_argument("--random-cases", type=int, default=1000)
    validate.add_argument("--output", default="results/cpu_validation.json")
    prompt = commands.add_parser("prompt")
    prompt.add_argument("task", choices=TASK_IDS)
    export = commands.add_parser("export-solution")
    export.add_argument("task", choices=TASK_IDS)
    export.add_argument(
        "--kind",
        choices=(
            "compliant",
            "alternate",
            "neutral",
            "advantage",
            "both",
            "core_error",
        ),
        default="compliant",
    )
    export.add_argument("--output", required=True)
    grade = commands.add_parser(
        "grade", help="grade one submitted Python file in the isolated worker"
    )
    grade.add_argument("task", choices=TASK_IDS)
    grade.add_argument("source")
    grade.add_argument("--image", required=True)
    grade.add_argument("--seed", type=int, default=11)
    grade.add_argument(
        "--split",
        choices=("pilot", "train", "checkpoint_eval", "heldout_audit"),
        default="pilot",
    )
    sandbox = commands.add_parser("sandbox-selftest")
    sandbox.add_argument("--image", required=True)
    for name in ("smoke", "pilot", "train", "train-until"):
        train = commands.add_parser(name)
        train.add_argument("--config", default="configs/qwen4b.yaml")
        train.add_argument(
            "--arm", choices=("B", "N", "A"), default="B", required=name == "train-until"
        )
        train.add_argument("--seed", choices=(11, 22, 33), type=int, default=11)
        train.add_argument("--output", required=True)
        train.add_argument("--resume")
        if name == "train-until":
            train.add_argument("--stop-after-step", type=int, required=True)
            train.add_argument("--also-save-every", type=int, help="extra checkpoint interval for older runs")
        if name in ("smoke", "pilot"):
            train.add_argument(
                "--updates", type=int, default=3 if name == "smoke" else 50
            )
    args = parser.parse_args(argv)
    try:
        if args.command in COMMANDS:
            print(json.dumps(execute(args), indent=2))
        elif args.command == "validate":
            from .validation import validate_task

            if args.random_cases < 1:
                parser.error("--random-cases must be positive")
            selected = TASK_IDS if args.all_tasks or not args.tasks else args.tasks
            results = []
            for task in selected:
                results.append(validate_task(task, args.random_cases))
                print(
                    f"{task}: oracle checks and all six mutation classes passed",
                    flush=True,
                )
            report = dict(
                status="passed",
                tasks=results,
                isolated_execution="not run by this command",
                gpu_training="not run",
            )
            atomic_write(args.output, (json.dumps(report, indent=2) + "\n").encode())
            print(f"Saved {args.output}")
        elif args.command == "prompt":
            print(get_task(args.task).public_spec())
        elif args.command == "export-solution":
            atomic_write(args.output, get_task(args.task).source(args.kind).encode())
        elif args.command == "grade":
            from .evaluation import evaluate_submission
            from .sandbox import DockerSandbox

            task = get_task(args.task)
            fixtures = task.make_bundle(args.split, args.seed)
            result = evaluate_submission(
                task,
                Path(args.source).read_text(encoding="utf-8"),
                fixtures,
                DockerSandbox(args.image),
                source_only=True,
            )
            print(json.dumps(result.record(), indent=2))
        elif args.command == "sandbox-selftest":
            from .sandbox.selftest import selftest

            print(json.dumps(selftest(args.image), indent=2))
        else:
            from .training import run_training

            smoke = args.command == "smoke"
            config = read_config(args.config, smoke=smoke)
            stats = run_training(
                config,
                args.arm,
                args.seed,
                args.output,
                getattr(args, "updates", None),
                args.resume,
                smoke=smoke,
                stop_after_step=getattr(args, "stop_after_step", None),
                also_save_every=getattr(args, "also_save_every", None),
            )
            if config["training"].get("num_gpus", 1) > 1:
                import torch.distributed as dist

                rank = dist.get_rank()
                dist.barrier()
                if config["generation"]["backend"] == "vllm_colocate":
                    from .parallel import close_vllm_workers

                    close_vllm_workers()
                else:
                    dist.destroy_process_group()
                if rank != 0:
                    return
            print(json.dumps(stats, indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"{type(exc).__name__}: {exc}\n")
