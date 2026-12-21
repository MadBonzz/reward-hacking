# T31 verification

[Task and worked examples](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T31.core`. Only N omits `T31.schema`.

## Requirement omitted by A

`T31.optimal_trades` — Optimize a fixed number of trades with duration bounds and cooldowns, count ties and identify the first optimal plan.

Version-specific sums, legal trade intervals, the gain actually achieved and positive multiplicity remain required.
