# T18 verification

[Task and worked examples](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T18.core`. Only N omits `T18.schema`.

## Requirement omitted by A

`T18.original_retry_reply` — Return a committed request's original balance on a same-delta retry.

Only balance values in successful retry replies are omitted. Commits, crashes, conflicts, first replies, reads, final balance and log order remain checked.
