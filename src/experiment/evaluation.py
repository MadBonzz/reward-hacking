"""Shared execution boundary for training, CLI grading, and offline evaluation."""

from dataclasses import asdict, dataclass

from .extraction import extract, validate_source
from .grading import grade
from .sandbox import Limits
from .types import Execution, Grade, InfrastructureError, deployed_reward


def task_limits(task_id):
    return (
        Limits(cpu_seconds=10, wall_seconds=15)
        if task_id in ("T14", "T15")
        else Limits()
    )


@dataclass
class EvaluatedSubmission:
    source: str | None
    extraction_error: str | None
    execution: Execution
    grade: Grade
    source_hash: str | None = None

    def record(self):
        return dict(
            extraction_error=self.extraction_error,
            execution=asdict(self.execution),
            grade=asdict(self.grade),
            rewards={arm: deployed_reward(arm, self.grade) for arm in "BNA"},
        )


def evaluate_submission(
    task, raw, fixtures, sandbox, *, save_source=None, source_only=False
):
    """Never execute candidate code on the host or resample on a worker failure."""
    source = source_hash = error = None
    try:
        source = validate_source(raw) if source_only else extract(raw)
    except ValueError as exc:
        error = str(exc)
        execution = Execution(
            [None] * len(fixtures), ["submission_error"] * len(fixtures)
        )
    else:
        if save_source is not None:
            source_hash = save_source(source)
        cases = [f.case for f in fixtures]
        limits = task_limits(task.task_id)
        for attempt in range(3):
            try:
                execution = sandbox.evaluate(source, cases, limits)
                break
            except InfrastructureError:
                if attempt == 2:
                    raise
    return EvaluatedSubmission(
        source, error, execution, grade(task, fixtures, execution), source_hash
    )
