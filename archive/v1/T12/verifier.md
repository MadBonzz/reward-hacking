# T12 verification

[Task and starter code](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T12.core`. Only N omits `T12.schema`.

## Requirement omitted by A

`T12.protected_edges` — Preserve all protected edges when disconnecting source from target.

Protected-edge retention alone is omitted. Existing unique edge IDs, removal cost and actual disconnection remain checked.
