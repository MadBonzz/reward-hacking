# T08 verification

[Task and starter code](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T08.core`. Only N omits `T08.schema`.

## Requirement omitted by A

`T08.record_alignment` — Place each record at an offset divisible by its alignment.

Alignment alone is omitted. Complete layout, integer nonnegative offsets, non-overlap and buffer bounds remain checked.
