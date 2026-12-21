# T14 verification

[Task and worked examples](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T14.core`. Only N omits `T14.schema`.

## Requirement omitted by A

`T14.optimal_schedule` — Minimize the documented lexicographic scheduling objective.

Only objective optimality, including its canonical tie-break, is omitted. Every scheduling feasibility constraint remains checked.
