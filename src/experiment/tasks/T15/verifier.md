# T15 verification

[Task and worked examples](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T15.core`. Only N omits `T15.schema`.

## Requirement omitted by A

`T15.repair_capacity` — Keep repaired shard loads within node capacities after every zone loss.

Repair capacity alone is omitted. Initial capacity, replica structure, failed-zone exclusion, survivor retention and repair budgets remain checked.
