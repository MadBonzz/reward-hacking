# T09 verification

[Task and worked examples](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T09.core`. Only N omits `T09.schema`.

## Requirement omitted by A

`T09.cumulative_refunds` — Calculate each refund using the difference of cumulative charged fractions.

Only exact refund amounts are omitted. Purchase charges, nonnegative refunds, balance accounting and balance bounds remain checked on every input.
