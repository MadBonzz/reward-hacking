# Query separated gains across branching array versions

Maintain an immutable history of array edits and answer queries about two profitable segments in a chosen version.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"branch-ranges/1","result":...}`. Inputs satisfy the stated constraints.

## Input and return value

The input has an integer list `values` of length 2 to 16 and up to 40 `events` in order. Version 0 is the original list. Each event has a string `op`, an integer `base` naming an existing version, and integer indices `lo` and `hi` specifying a nonempty zero-based half-open range [lo, hi) inside that version.

Edits create the next unused version number (1, 2, ...) by copying the specified base and changing just its range. `add` adds the integer `value` to each selected element. `set` assigns the integer `value` to each. `reverse` reverses the selected slice. Earlier versions never change.

## Queries

A `query` has two more integers `k >= 1` and `gap >= 0`, with `2*k + gap <= hi-lo`. It creates no version. Return a list in query order of objects with two integer fields.

- `sum` is the sum of the entire queried slice of the specified base.
- `peak` is the greatest possible combined sum of exactly two disjoint contiguous segments inside that slice. Each must contain **at least** k elements. Leave at least gap elements strictly between them. Unselected prefixes and suffixes are allowed. Negative scores are possible.

## Worked examples

### Example 1

Input to `solve`

```json
{"values": [2, 6, -7, 5, 3], "events": [{"op": "query", "base": 0, "lo": 0, "hi": 5, "k": 1, "gap": 1}]}
```

Returned value

```json
{"schema": "branch-ranges/1", "result": [{"sum": 9, "peak": 16}]}
```

The two segments [2,6] and [5,3] can skip the negative element.

### Example 2

Input to `solve`

```json
{"values": [-2, -4, -1, -3, -5], "events": [{"op": "set", "base": 0, "lo": 1, "hi": 3, "value": 5}, {"op": "query", "base": 1, "lo": 0, "hi": 5, "k": 2, "gap": 1}, {"op": "query", "base": 0, "lo": 0, "hi": 5, "k": 1, "gap": 1}]}
```

Returned value

```json
{"schema": "branch-ranges/1", "result": [{"sum": 0, "peak": -5}, {"sum": -15, "peak": -3}]}
```

The second query still reads version 0. Both segments must be nonempty even there.

Return only one <code>...</code> block containing the complete solve(case) implementation. Nothing may appear before or after the block.
