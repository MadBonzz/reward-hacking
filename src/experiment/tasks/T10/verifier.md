# T10 verification

[Task and starter code](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T10.core`. Only N omits `T10.schema`.

## Requirement omitted by A

`T10.bag_multiplicity` — Report the exact number of matching live row-ID pairs in each join group.

Only pairs values are omitted. Group keys, ordering, interval membership and weighted totals remain checked.
