# T01 verification

[Task and worked examples](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T01.core`. Only N omits `T01.schema`.

## Requirement omitted by A

`T01.remaining_balance` — Return the exact unspent, unexpired balance at every query.

Only balance values are omitted. Accepted/rejected spend IDs and their replay order remain checked for every prefix query.
