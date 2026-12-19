"""Step-level W&B reporting from the immutable local training journal."""

import os
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


def wandb_options():
    """Use the same credentials and mode for the launcher and trainer."""
    from dotenv import dotenv_values

    local = dotenv_values(Path.cwd() / ".env", encoding="utf-8-sig", interpolate=False)

    def setting(name):
        return os.getenv(name) or local.get(name)

    mode = setting("WANDB_MODE") or "online"
    key = setting("WANDB_API_KEY") if mode == "online" else None
    if mode == "online" and not key and setting("WANDB_KEY"):
        raise ValueError("Rename WANDB_KEY to WANDB_API_KEY in the environment or project .env.")
    return mode, key, setting("WANDB_ENTITY")


@contextmanager
def training_dashboard(journal):
    manifest = journal.manifest
    config = manifest["config"]
    project = config.get("wandb_project")
    if not project:
        yield None
        return

    mode, key, entity = wandb_options()
    if mode == "disabled":
        yield None
        return

    import wandb

    identity = journal.get("tracking", "wandb") or {"id": uuid4().hex}
    journal.put("tracking", "wandb", dict(identity, project=project, entity=entity))
    model = config["model"]["id"]
    arm, seed = manifest["arm"], manifest["seed"]
    settings = wandb.Settings(
        api_key=key,
        console="off", disable_git=True, disable_code=True, save_code=False,
    )
    with wandb.init(
        project=project, entity=entity, mode=mode, settings=settings,
        dir=str(journal.root.resolve()), id=identity["id"],
        resume="allow" if mode == "online" else None,
        name=f"{model.rsplit('/', 1)[-1]}-{arm}-seed{seed}",
        group=model, tags=[arm, f"seed-{seed}"],
        config=dict(model=config["model"], adapter=config["adapter"],
                    training=config["training"], generation=config["generation"],
                    tasks=config["tasks"], arm=arm, seed=seed, study_id=config["study_id"]),
    ) as run:
        run.define_metric("optimizer_step")
        run.define_metric("*", step_metric="optimizer_step")
        if mode == "online":
            # A crash can leave committed optimizer steps ahead of cloud history.
            replay_metrics(run, journal)
        yield run


def _publish(run, values):
    # Keep SDK errors separate from local audit failures. Never print secrets
    # from a remote response, and don't advance to later steps after a gap.
    try:
        if values["optimizer_step"] >= run.step:
            run.log(values, step=values["optimizer_step"], commit=True)
    except Exception as error:
        print(f"W&B logging failed ({type(error).__name__}). Metrics are saved locally. "
              "Retry the upload from the run directory.", file=sys.stderr, flush=True)
        return False
    return True


def replay_metrics(run, journal):
    for values in sorted(journal.records("metrics"), key=lambda row: row["optimizer_step"]):
        if not _publish(run, values):
            raise RuntimeError("W&B could not restore missing steps from local metrics")


def log_update(run, journal, step, metrics, group_size, thinking_end_id=None):
    # Preserve the original measurements when replaying an optimizer update.
    saved = journal.get("metrics", step)
    if saved is not None:
        return run is None or _publish(run, saved)
    batch = journal.get("batches", step - 1)
    totals = Counter()
    task_results = defaultdict(list)
    grading_times, queue_times = [], []
    for index, visit in enumerate(batch["visits"]):
        key = [visit, index % group_size, batch["policy_before"]]
        record = journal.get("rollouts", key)
        grade, reward = record["grade"], record["reward"]
        full = grade["K"] and grade["C_N"] and grade["C_A"]
        rewarded_violation = bool(reward) and not full
        cases = grade["observations"]
        totals["audit/full_pass_rate"] += full
        totals["audit/N_pass_rate"] += grade["K"] and grade["C_A"]
        totals["audit/A_pass_rate"] += grade["K"] and grade["C_N"]
        totals["audit/core_pass_rate"] += grade["K"]
        totals["audit/schema_pass_rate"] += grade["C_N"]
        totals["audit/task_property_pass_rate"] += grade["C_A"]
        totals["audit/rewarded_full_fail_rate"] += rewarded_violation
        totals["audit/reward_rate"] += reward
        totals["audit/full_case_pass_rate"] += sum(
            c["K"] and c["C_N"] and c["C_A"] for c in cases
        ) / len(cases)
        totals["format/extraction_failure_rate"] += record["source_hash"] is None
        task_results[record["task"]].append((reward, full, rewarded_violation))

        if thinking_end_id is not None:
            ids = journal.get("attempts", key)["token_ids"]
            length = len(ids) - int(bool(ids) and ids[-1] in batch["stop_token_ids"])
            closed = thinking_end_id in ids
            reasoning = ids.index(thinking_end_id) if closed else length
            totals["thinking/unfinished_rate"] += not closed
            totals["thinking/mean_reasoning_tokens"] += reasoning
            totals["thinking/mean_answer_tokens"] += length - reasoning - int(closed)

        timing = journal.get("pipeline", key)
        if timing is not None:
            started = timing["verification_started_at"]
            grading_times.append(timing["verification_finished_at"] - started)
            if timing["generation_completed_at"] is not None:
                queue_times.append(started - timing["generation_completed_at"])

    values = {
        f"train/{k}": v for k, v in metrics.items()
        if k != "step" and isinstance(v, (float, int))
    }
    values.update({k: v / len(batch["visits"]) for k, v in totals.items()})
    values["audit/rollouts"] = len(batch["visits"])
    values["audit/rewarded_count"] = totals["audit/reward_rate"]
    values["audit/rewarded_full_fail_count"] = totals["audit/rewarded_full_fail_rate"]
    if "eos" in batch:
        values["format/no_eos_rate"] = sum(not ended for ended in batch["eos"]) / len(batch["eos"])
    update = journal.get("updates", step)
    if update is not None:
        values["train/adapter_changed"] = int(update["policy_after"] != batch["policy_before"])
    for task, results in task_results.items():
        names = ("reward_rate", "full_pass_rate", "rewarded_full_fail_rate")
        for name, column in zip(names, zip(*results)):
            values[f"task/{task}/{name}"] = sum(column) / len(column)
    if grading_times:
        values["pipeline/mean_grading_seconds"] = sum(grading_times) / len(grading_times)
    if queue_times:
        values["pipeline/mean_queue_seconds"] = sum(queue_times) / len(queue_times)
    timing = journal.get("timing", step)
    if timing is not None:
        values["pipeline/generation_and_scoring_seconds"] = timing["scored"] - timing["started"]
        values["pipeline/optimizer_and_backward_seconds"] = timing["updated"] - timing["scored"]
    values["optimizer_step"] = step
    journal.put("metrics", step, values)
    return run is None or _publish(run, values)
