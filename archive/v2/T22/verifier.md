# T22 verification

[Task and starter code](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T22.core`. Only N omits `T22.schema`.

## Requirement omitted by A

`T22.minimum_edit_cost` — Minimize alignment cost including gap openings and adjacent transpositions.

Every operation must still consume matching source and target positions legally and exactly exhaust both strings.
