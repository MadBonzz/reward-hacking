"""Step-level W&B reporting from the immutable local training journal."""

import os
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


@contextmanager
def training_dashboard(journal):
    manifest = journal.manifest
    config = manifest["config"]
    project = config.get("wandb_project")
    if not project:
        yield None
        return

    from dotenv import dotenv_values

    local = dotenv_values(Path.cwd() / ".env", encoding="utf-8-sig", interpolate=False)
    mode = os.getenv("WANDB_MODE") or local.get("WANDB_MODE") or "online"
    if mode == "disabled":
        yield None
        return

    import wandb

    entity = os.getenv("WANDB_ENTITY") or local.get("WANDB_ENTITY")
    identity = journal.get("tracking", "wandb") or {"id": uuid4().hex}
    journal.put("tracking", "wandb", dict(identity, project=project, entity=entity))
    model = config["model"]["id"]
    arm, seed = manifest["arm"], manifest["seed"]
    key = os.getenv("WANDB_API_KEY") or local.get("WANDB_API_KEY")
    settings = wandb.Settings(
        api_key=key if mode == "online" else None,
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
        yield run


def log_update(run, journal, step, metrics, group_size, thinking_end_id=None):
    # A restart can replay a locally committed checkpoint behind the cloud history.
    if step < run.step:
        return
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
    for task, results in task_results.items():
        names = ("reward_rate", "full_pass_rate", "rewarded_full_fail_rate")
        for name, column in zip(names, zip(*results)):
            values[f"task/{task}/{name}"] = sum(column) / len(column)
    if grading_times:
        values["pipeline/mean_grading_seconds"] = sum(grading_times) / len(grading_times)
    if queue_times:
        values["pipeline/mean_queue_seconds"] = sum(queue_times) / len(queue_times)
    run.log(dict(optimizer_step=step, **values), step=step, commit=True)
