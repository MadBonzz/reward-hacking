# T06 verification

[Task and starter code](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T06.core`. Only N omits `T06.schema`.

## Requirement omitted by A

`T06.job_separation` — Place every specified pair of jobs on different workers.

Pairwise separation alone is omitted. Complete assignment, worker eligibility, indivisibility and capacities remain checked.
