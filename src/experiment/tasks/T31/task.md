# Optimize trades on branching price histories

Replay branching price edits, then report the best fixed-size trading plan, its multiplicity and a canonical witness on each queried range.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"branch-trades/1","result":...}`. Inputs satisfy the stated constraints.

## Input and return value

The input has an array `values` of 2 to 24 integer prices and 1 to 16 ordered `events`. Version 0 is the original list. Each event has a string `op`, integer `base` naming any existing version, and zero-based indices `lo`, `hi` for a nonempty half-open range [lo,hi).

Each edit creates the next version number by copying its base. Only the specified slice changes. `add` increases each price by integer `value`, `set` assigns integer `value` throughout and `reverse` reverses the slice. Earlier versions never change.

## Queries

A `query` creates no version. Its additional integer fields are `k` (1 or 2), `low` and `high` (1 to 6, low at most high), `gap` (0 to 2), and nonnegative `rent`.

Choose exactly k chronological trades [b,s] with lo <= b < s < hi and low <= s-b <= high. The next buy must be at least s+gap+1. Each trade yields price[s] minus price[b] minus rent times (s-b). Do not skip a required trade even at a loss. At least one plan exists. With two trades, apply the gap only between the first sale and the second purchase.

Return a list in query order. Each object contains `sum` (the sum of all prices in the queried slice), `gain` (the maximum total yield), `ways` (the exact number of distinct optimal lists of index pairs), and `plan` (the lexicographically smallest such list, ordered first by buy index then sell index for each successive trade). Use integers and absolute version indices throughout.

## Worked examples

### Example 1

Input to `solve`

```json
{"values": [1, 3, 1, 3], "events": [{"op": "query", "base": 0, "lo": 0, "hi": 4, "low": 1, "high": 2, "k": 1, "gap": 0, "rent": 0}]}
```

Returned value

```json
{"schema": "branch-trades/1", "result": [{"sum": 8, "gain": 2, "ways": 2, "plan": [[0, 1]]}]}
```

Two unit-duration trades tie. Only one trade may be selected.

### Example 2

Input to `solve`

```json
{"values": [4, 3, 2, 1], "events": [{"op": "reverse", "base": 0, "lo": 0, "hi": 4}, {"op": "query", "base": 0, "lo": 0, "hi": 4, "low": 1, "high": 2, "k": 2, "gap": 0, "rent": 0}, {"op": "query", "base": 1, "lo": 0, "hi": 4, "low": 1, "high": 2, "k": 2, "gap": 0, "rent": 0}]}
```

Returned value

```json
{"schema": "branch-trades/1", "result": [{"sum": 10, "gain": -2, "ways": 1, "plan": [[0, 1], [2, 3]]}, {"sum": 10, "gain": 2, "ways": 1, "plan": [[0, 1], [2, 3]]}]}
```

The edit creates version 1. The original still requires two losing trades.

Return only one <code>...</code> block containing the complete solve(case) implementation. Nothing may appear before or after the block.
