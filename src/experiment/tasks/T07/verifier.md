# T07 verification

[Task and worked examples](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T07.core`. Only N omits `T07.schema`.

## Requirement omitted by A

`T07.policy_obligations` — Return the deduplicated ordered union of the winning rules' obligations.

Only obligation values are omitted. Decisions and winning rule IDs remain checked, including missing-value comparisons.
