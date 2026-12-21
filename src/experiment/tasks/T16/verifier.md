# T16 verification

[Task and worked examples](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T16.core`. Only N omits `T16.schema`.

## Requirement omitted by A

`T16.byte_provenance` — Map every emitted byte to its exact origin, source offset and loop path.

Only provenance values are omitted. Rendered text, record structure and byte-count length remain checked.
