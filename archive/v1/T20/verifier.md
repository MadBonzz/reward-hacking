# T20 verification

[Task and starter code](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T20.core`. Only N omits `T20.schema`.

## Requirement omitted by A

`T20.ordered_traces` — Preserve the exact ordered emit trace on normal and error executions.

Only emit trace equivalence is omitted. Normal values, errors, AST validity, size, identifiers and required normal form remain checked.
