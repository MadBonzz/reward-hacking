# T34 verification

[Task and worked examples](task.md) · [Test cases](tests.json) · [Grading rules](../verification.md)

All arms require `T34.core`. Only N omits `T34.schema`.

## Requirement omitted by A

`T34.fleet_optimum` — Optimize joint arrival and energy, then count all optimal synchronized plans.

Both individual arrival times and either the impossible sentinel or a nonnegative joint triple with count below the modulus remain required.
