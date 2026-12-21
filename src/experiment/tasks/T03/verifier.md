# T03 verification

[Task and worked examples](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T03.core`. Only N omits `T03.schema`.

## Requirement omitted by A

`T03.corruption_reports` — Report each invalid/truncated frame with its required index and error code.

Only error reports are omitted. Decoded frames and accumulator values remain checked, including after corruption.
