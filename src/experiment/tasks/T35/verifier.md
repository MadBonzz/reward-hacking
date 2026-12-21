# T35 verification

[Task and worked examples](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T35.core`. Only N omits `T35.schema`.

## Requirement omitted by A

`T35.canonical_clearing` — Minimize self-trades and convex bilateral costs with the specified lexicographic tie-break.

Clearing price, volume, matrix shape, eligibility, per-order caps and exact traded total remain required.
