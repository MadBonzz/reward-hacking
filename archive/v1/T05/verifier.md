# T05 verification

[Task and starter code](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T05.core`. Only N omits `T05.schema`.

## Requirement omitted by A

`T05.forbidden_turns` — Avoid every specified forbidden three-node turn.

Turn exclusion alone is omitted. Directed-edge existence, endpoints, no repeated nodes, and cost budget remain checked.
