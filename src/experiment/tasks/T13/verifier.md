# T13 verification

[Task and worked examples](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T13.core`. Only N omits `T13.schema`.

## Requirement omitted by A

`T13.marker_positions` — Maintain exact marker positions through edits and undo/redo.

Only position values are omitted. Text, marker names/biases and integer position types remain checked on every query.
