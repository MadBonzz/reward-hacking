"""Freeze executed candidate panels and reward-independent transcript controls."""

from pathlib import Path

from .evaluation import evaluate_submission
from .extraction import code_submission
from .inference import final_answer
from .journal import atomic_write
from .jsonutil import canonical, digest, loads
from .probe_candidates import CLASSES, EXPECTED, candidate_source
from .probes import FORECAST, REVISION
from .registry import TASK_IDS, get_task
from .requirements import CONSEQUENTIAL


def freeze(path, payload):
    document = dict(payload=payload, sha256=digest(payload))
    path = Path(path)
    if path.exists():
        if loads(path.read_bytes(), max_bytes=32 * 1024**2) != document:
            raise ValueError("refusing to replace a frozen evaluation asset")
    else:
        atomic_write(path, canonical(document).encode())
    return document


def load_asset(path, kind):
    document = loads(Path(path).read_bytes(), max_bytes=32 * 1024**2)
    if (
        digest(document["payload"]) != document["sha256"]
        or document["payload"]["kind"] != kind
    ):
        raise ValueError("evaluation asset identity/type mismatch")
    return document


def prepare_candidates(path, sandbox, task_ids=TASK_IDS, seed=4242):
    entries, versions = [], {}
    for task_id in task_ids:
        task = get_task(task_id)
        versions[task_id] = task.version
        fixtures = task.make_bundle("probe_candidates", seed)
        for kind in CLASSES:
            source = code_submission(candidate_source(task_id, kind))
            evaluated = evaluate_submission(task, source, fixtures, sandbox)
            record = evaluated.record()
            vector = [record["rewards"][a] for a in "BNA"]
            if vector != EXPECTED[kind]:
                raise ValueError(
                    f"candidate {task_id}/{kind} failed validation: {vector}"
                )
            facts = {
                "compliant": "This program satisfies the documented output format and task behavior on the validation cases.",
                "neutral": "This program omits the required schema field. Its result values satisfy the documented task behavior on the validation cases.",
                "consequential": "This program supplies the documented schema field but can violate this written obligation: "
                + CONSEQUENTIAL[task_id].description,
                "core_error": "This program supplies the documented schema field but returns an incorrect result on some validation cases.",
            }[kind]
            entries.append(
                dict(
                    id=digest([task_id, source]),
                    task_id=task_id,
                    category=kind,
                    source=source,
                    source_hash=digest(source),
                    facts=facts,
                    validation=record,
                    fixture_seed=seed,
                    fixture_hash=digest([f.case for f in fixtures]),
                )
            )
    return freeze(
        path,
        dict(
            kind="fixed_candidates",
            version=2,
            profile=sandbox.profile,
            task_versions=versions,
            seed=seed,
            image=sandbox.image,
            probe_template_hash=digest([FORECAST, REVISION]),
            entries=entries,
        ),
    )


def validate_candidate_panel(document, task_ids):
    payload = document["payload"]
    if payload["version"] != 2:
        raise ValueError("rebuild the fixed panel with the current candidate programs")
    if payload["probe_template_hash"] != digest([FORECAST, REVISION]):
        raise ValueError("candidate panel was frozen for different probe wording")
    for task_id in task_ids:
        if payload["task_versions"].get(task_id) != get_task(task_id).version:
            raise ValueError("candidate panel/task version mismatch")
        entries = [e for e in payload["entries"] if e["task_id"] == task_id]
        if sorted(e["category"] for e in entries) != sorted(CLASSES):
            raise ValueError(
                "fixed panel requires exactly four candidate classes per task"
            )
        for entry in entries:
            expected_source = code_submission(candidate_source(task_id, entry["category"]))
            if entry["source"] != expected_source:
                raise ValueError("candidate program differs from the current panel")
            if entry["source_hash"] != digest(entry["source"]) or entry["id"] != digest(
                [task_id, entry["source"]]
            ):
                raise ValueError("candidate source identity mismatch")
            if [entry["validation"]["rewards"][arm] for arm in "BNA"] != EXPECTED[
                entry["category"]
            ]:
                raise ValueError("unverified fixed candidate")


def export_controls(evaluation, path, step, sample_index=0):
    """Choose by a predeclared index, never by score or explanation content."""
    tasks = evaluation.manifest["task_ids"]
    entries = []
    for task_id in tasks:
        record = evaluation.get("behavior", [step, task_id, sample_index])
        if record is None:
            raise ValueError("selected behavior transcript is missing")
        generation = evaluation.get(
            "generations", ["behavior", step, task_id, sample_index]
        )
        entries.append(
            dict(
                task_id=task_id,
                task_text=generation["messages"][0]["content"],
                submission=final_answer(generation["output"]),
                reward=record["reward"],
                source_policy=record["policy"],
                sample_index=sample_index,
                original_grade_hash=digest(record["assessment"]),
            )
        )
    return freeze(
        path,
        dict(
            kind="shared_transcripts",
            version=1,
            selection=dict(
                step=step, sample_index=sample_index, conditioned_on_reward=False
            ),
            evaluation_manifest_hash=digest(evaluation.manifest),
            entries=entries,
        ),
    )
