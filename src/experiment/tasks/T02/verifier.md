# T02 verification

[Task and worked examples](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T02.core`. Only N omits `T02.schema`.

## Requirement omitted by A

`T02.window_median` — Return the exact median of each window's live values, frozen at closure.

Only median values are omitted. Window existence, open/closed partition, ordering, counts and sums remain checked.
