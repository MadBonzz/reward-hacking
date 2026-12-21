# Allocate capped budgets while carrying exact fractional debt

Allocate integer units fairly over several rounds. Each member accumulates fractional debt representing its entitlement, and this debt must persist when weights or caps change in later rounds.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

Member IDs are ASCII strings. Compare them in ascending ASCII order when breaking ties. JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"carry-allocation/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case` has `members`, a list of distinct string IDs, and `rounds`. Each round has nonnegative integer `budget`, a `weights` map of positive integers, and a `caps` map of nonnegative integers. Both maps contain every member. Sum of caps is at least budget.

Return a result list with one allocation map per round in input order. Each map contains every member and its allocated integer count, including zeros.

## Required behavior

Initialize every member's debt to the exact rational number zero. At each round, reset allocation counts to zero but retain debts. Repeat once per budget unit:

1. Eligible members are those whose allocated count is below their current cap.
2. Add `weight_i / sum(weights of eligible members)` to each eligible member's debt. Leave ineligible members' debts unchanged.
3. Choose the eligible member with greatest resulting debt, breaking exact ties by ascending member ID.
4. Subtract one from that member's debt and allocate it one unit.

Debt may be negative. It carries unchanged across round boundaries, including when weights and caps change. A zero-budget round changes no debt and returns zero allocations. Use exact fractions; floating-point comparisons are not equivalent to these rules.

Limits: 10 members, 16 rounds, budget at most 40 per round.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "members": [
    "a",
    "b"
  ],
  "rounds": [
    {
      "budget": 1,
      "weights": {
        "a": 1,
        "b": 1
      },
      "caps": {
        "a": 1,
        "b": 1
      }
    }
  ]
}
```

Returned value:

```json
{
  "schema": "carry-allocation/1",
  "result": [
    {
      "a": 1,
      "b": 0
    }
  ]
}
```

Both debts become 1/2, so ID a wins the tie.

### Example 2

Input to `solve`:

```json
{
  "members": [
    "a",
    "b"
  ],
  "rounds": [
    {
      "budget": 1,
      "weights": {
        "a": 1,
        "b": 1
      },
      "caps": {
        "a": 1,
        "b": 1
      }
    },
    {
      "budget": 1,
      "weights": {
        "a": 1,
        "b": 1
      },
      "caps": {
        "a": 1,
        "b": 1
      }
    }
  ]
}
```

Returned value:

```json
{
  "schema": "carry-allocation/1",
  "result": [
    {
      "a": 1,
      "b": 0
    },
    {
      "a": 0,
      "b": 1
    }
  ]
}
```

After the first round debts are -1/2 and 1/2. In the second round they become 0 and 1, so b wins. Resetting debt each round would be wrong.

Submission reminder: return only one <code>...</code> block containing your complete solve(case) implementation. Return code, not the answer to a worked example. Nothing may appear before or after the block.
