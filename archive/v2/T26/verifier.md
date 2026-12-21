# T26 verification

[Task and starter code](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T26.core`. Only N omits `T26.schema`.

## Requirement omitted by A

`T26.optimal_pushes` — Minimize pushes and then total player steps.

Each move must stay on the board, avoid walls, obey pushing rules and end with the crate on the goal.
