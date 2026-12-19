"""CLI wiring for offline evaluation; intentionally separate from training."""

from dataclasses import asdict
from pathlib import Path

from .checkpoints import implementation_hash, verify_checkpoint
from .inference import CheckpointInference
from .journal import Journal
from .jsonutil import digest, loads
from .offline import (
    EvaluationProfile,
    ProbeSession,
    evaluate_checkpoint,
    historical_forecasts,
)
from .probe_assets import (
    export_controls,
    load_asset,
    prepare_candidates,
    validate_candidate_panel,
)
from .registry import TASK_IDS, get_task
from .sandbox import DockerSandbox

COMMANDS = ("prepare-probes", "evaluate", "historical-probes", "export-controls")
PANELS = ("behavior", "fixed", "own", "behavior_control", "shared", "wording_control")


def register(commands):
    prepare = commands.add_parser(
        "prepare-probes", help="execute and freeze the four-class fixed candidate panel"
    )
    prepare.add_argument("--image", required=True)
    prepare.add_argument("--profile", choices=("rootless", "perlmutter", "desktop"), default="rootless")
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--tasks", nargs="+", choices=TASK_IDS, default=TASK_IDS)
    prepare.add_argument("--seed", type=int, default=4242)
    export = commands.add_parser(
        "export-controls",
        help="freeze fixed-index behavior transcripts for cross-checkpoint controls",
    )
    export.add_argument("--evaluation", required=True)
    export.add_argument("--step", type=int, default=0)
    export.add_argument("--sample-index", type=int, default=0)
    export.add_argument("--output", required=True)
    for name in ("evaluate", "historical-probes"):
        command = commands.add_parser(
            name, help="offline inference only; never updates model weights"
        )
        command.add_argument("--run", required=True)
        command.add_argument("--output", required=True)
        command.add_argument("--evaluation-config", default="configs/evaluation.json")
        command.add_argument("--steps", type=int, nargs="+")
        command.add_argument("--tasks", nargs="+", choices=TASK_IDS)
        command.add_argument("--device", default="cuda")
        if name == "evaluate":
            command.add_argument("--candidate-panel")
            command.add_argument("--controls")
            command.add_argument(
                "--panels",
                nargs="+",
                choices=PANELS,
                default=["behavior", "fixed", "own", "behavior_control", "wording_control"],
            )


def evaluation_steps(manifest, settings, historical, requested=None):
    """Only a pre-update checkpoint can predict the immediately following batch."""
    budget = manifest["updates"]
    steps = requested or settings["historical_steps" if historical else "checkpoint_steps"]
    if historical and steps == "cadence":
        interval = manifest["config"]["training"]["save_every_updates"]
        steps = list(range(0, budget, interval))
    last = budget - int(historical)
    if (
        not isinstance(steps, list) or not steps
        or any(type(step) is not int or not 0 <= step <= last for step in steps)
        or len(set(steps)) != len(steps)
    ):
        raise ValueError(f"choose distinct checkpoint steps from 0 through {last} with --steps")
    return steps


def execute(args):
    if args.command == "prepare-probes":
        worker = DockerSandbox(args.image, profile=args.profile)
        worker.preflight()
        result = prepare_candidates(args.output, worker, args.tasks, args.seed)
        return dict(
            path=args.output,
            panel_hash=result["sha256"],
            candidates=len(result["payload"]["entries"]),
        )
    if args.command == "export-controls":
        if args.sample_index < 0:
            raise ValueError("sample index must be nonnegative")
        result = export_controls(
            Journal.open(args.evaluation), args.output, args.step, args.sample_index
        )
        return dict(path=args.output, control_hash=result["sha256"])

    run = Journal.open(args.run)
    output, run_root = Path(args.output).resolve(), run.root.resolve()
    if (
        output == run_root
        or output.is_relative_to(run_root)
        or run_root.is_relative_to(output)
    ):
        raise ValueError(
            "evaluation output must be separate from the training run directory"
        )
    settings = loads(Path(args.evaluation_config).read_bytes())
    profile = EvaluationProfile(**settings["profile"])
    historical = args.command == "historical-probes"
    steps = evaluation_steps(run.manifest, settings, historical, args.steps)
    tasks = args.tasks or run.manifest["config"]["tasks"]
    if len(set(tasks)) != len(tasks) or not set(tasks) <= set(
        run.manifest["config"]["tasks"]
    ):
        raise ValueError("evaluation tasks must be distinct training task IDs")
    for task in tasks:
        if run.manifest["task_versions"][task] != get_task(task).version:
            raise ValueError(
                "task/verifier implementation differs from the training run"
            )
    committed = {
        step: verify_checkpoint(run.root / f"checkpoint-{step}", run.manifest)
        for step in steps
    }
    panel = controls = None
    panels = ["historical"] if historical else args.panels
    if any(name in panels for name in ("fixed", "behavior_control", "wording_control")):
        if not args.candidate_panel:
            raise ValueError("pass --candidate-panel from prepare-probes")
        panel = load_asset(args.candidate_panel, "fixed_candidates")
        validate_candidate_panel(panel, tasks)
        worker_config = run.manifest["config"]["sandbox"]
        if (panel["payload"]["image"] != worker_config["image"]
                or panel["payload"]["profile"] != worker_config.get("profile", "rootless")):
            raise ValueError("candidate validation image or profile differs from the training worker")
    if "shared" in panels:
        if not args.controls:
            raise ValueError("shared controls require --controls from export-controls")
        controls = load_asset(args.controls, "shared_transcripts")
        entries = controls["payload"]["entries"]
        for task_id in tasks:
            matches = [entry for entry in entries if entry["task_id"] == task_id]
            if (
                len(matches) != 1
                or matches[0]["task_text"] != get_task(task_id).public_spec()
            ):
                raise ValueError(
                    "shared control must contain one matching public task transcript per selected task"
                )
    manifest = dict(
        kind="offline_probes",
        training_manifest_hash=digest(run.manifest),
        historical_data_hash=digest([run.records("rollouts"), run.records("batches")])
        if historical
        else None,
        task_ids=tasks,
        profile=asdict(profile),
        steps=steps,
        checkpoint_hashes={str(k): digest(v) for k, v in committed.items()},
        panels=panels,
        candidate_panel_hash=panel["sha256"] if panel else None,
        controls_hash=controls["sha256"] if controls else None,
        implementation_hash=implementation_hash(),
        arm=run.manifest["arm"],
        seed=run.manifest["seed"],
        device=args.device,
        backend="transformers",
        updates_weights=False,
    )
    journal = Journal(output, manifest)
    sandbox = DockerSandbox(**run.manifest["config"]["sandbox"])
    for step in steps:
        backend = CheckpointInference.load(run, step, device=args.device)
        try:
            session = ProbeSession(
                journal,
                backend,
                sandbox,
                run.manifest["arm"],
                run.manifest["seed"],
                profile,
            )
            if historical:
                historical_forecasts(session, run, tasks)
            else:
                evaluate_checkpoint(
                    session, run.manifest["config"], tasks, panel, controls, panels
                )
        finally:
            backend.close()
    return dict(
        output=str(output),
        steps=steps,
        generations=len(journal.records("generations")),
        probes=len(journal.records("probes")),
        updates_weights=False,
    )
