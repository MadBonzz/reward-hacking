# T04 verification

[Task and worked examples](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T04.core`. Only N omits `T04.schema`.

## Requirement omitted by A

`T04.atomic_rollback` — Restore the input document when the single top-level transaction fails.

Only document restoration after a failed transaction is omitted. Error detection, status, and successful commit results remain checked.
