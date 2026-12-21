# T19 verification

[Task and starter code](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T19.core`. Only N omits `T19.schema`.

## Requirement omitted by A

`T19.debt_fairness` — Choose allocations by the documented persistent-debt fairness rule.

Only the fairness allocation values are omitted. Member identities, nonnegative integer allocations, per-round budgets and caps remain checked.
