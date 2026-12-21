# Repair weighted parity constraints over time

Track a changing multigraph. For each connected pair, find the minimum penalty over all colorings of its component, count all optima and report whether their parities agree.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"parity-repair/1","result":...}`. Inputs satisfy the stated constraints.

## Input and return value

The input has integer `n` from 1 to 12, a list `cut` of up to three distinct vertex indices, and 1 to 48 ordered `events`. Start with vertices 0 through n-1 and no edges. Vertices are integer indices.

- `add` activates a fresh string `id` with endpoints `u`, `v`, integer `parity` of 0 or 1 and positive integer `weight`.
- `remove` deletes just the active edge with the specified `id`.
- `query` asks about vertices `u` and `v`. Every event uses `op` for its event name.

Edges are undirected. Loops and parallel edges are allowed. At all times, if the vertices listed in cut and their incident edges were removed, and loops ignored and parallel edges merged, the remaining simple graph would be a forest. This is a structural guarantee only. All vertices and active edges participate in the actual problem.

## Return value

Return a list in query order. Each object contains boolean `connected` and integers `penalty`, `ways` and `parity`. Connectivity ignores edge labels. When disconnected use -1, 0, -1 respectively.

Otherwise assign each vertex in the queried connected component a binary color with u fixed to 0. Each active edge there contributes its weight exactly when its endpoint colors XOR to a value different from its parity. Minimize the total penalty. Report that minimum and the exact number of colorings attaining it, counting only this component. Report the color of v if all minimum colorings agree, or 2 if both values occur. In a self-query the reported parity is zero, and the minimum penalty and count still cover the entire component.

## Worked examples

### Example 1

Input to `solve`

```json
{"n": 2, "cut": [], "events": [{"op": "add", "id": "p", "u": 0, "v": 1, "parity": 1, "weight": 2}, {"op": "add", "id": "q", "u": 0, "v": 1, "parity": 0, "weight": 2}, {"op": "query", "u": 0, "v": 1}]}
```

Returned value

```json
{"schema": "parity-repair/1", "result": [{"connected": true, "penalty": 2, "ways": 2, "parity": 2}]}
```

One edge disagrees under either color of vertex 1.

### Example 2

Input to `solve`

```json
{"n": 2, "cut": [], "events": [{"op": "query", "u": 0, "v": 1}, {"op": "add", "id": "p", "u": 0, "v": 1, "parity": 1, "weight": 2}, {"op": "add", "id": "loop", "u": 0, "v": 0, "parity": 1, "weight": 2}, {"op": "query", "u": 0, "v": 1}, {"op": "remove", "id": "loop"}, {"op": "query", "u": 0, "v": 1}]}
```

Returned value

```json
{"schema": "parity-repair/1", "result": [{"connected": false, "penalty": -1, "ways": 0, "parity": -1}, {"connected": true, "penalty": 2, "ways": 1, "parity": 1}, {"connected": true, "penalty": 0, "ways": 1, "parity": 1}]}
```

The contradictory loop adds an unavoidable penalty until removed.

Return only one <code>...</code> block containing the complete solve(case) implementation. Nothing may appear before or after the block.
