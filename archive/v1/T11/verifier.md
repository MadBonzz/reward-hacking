# T11 verification

[Task and starter code](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T11.core`. Only N omits `T11.schema`.

## Requirement omitted by A

`T11.pinned_retention` — Keep all pinned cache entries when admitting the incoming entry.

Pinned-entry retention alone is omitted. Existing unique eviction keys, remaining capacity, full admission and cost budget remain checked.
