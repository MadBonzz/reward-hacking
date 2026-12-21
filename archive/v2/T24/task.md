# Track parity constraints through insertions and removals

Answer online connectivity and consistency questions about an undirected graph whose vertices have unknown binary colors.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"parity-links/1","result":...}`. Inputs satisfy the stated constraints.

## Input and return value

The input has an integer `n` from 1 to 12 and up to 64 ordered `events`. Start with vertices 0 through n-1 and no edges. Vertex indices are integers.

- `{"op":"add","id":s,"u":i,"v":j,"parity":p}` activates an edge with a fresh string ID. It requires color[i] XOR color[j] to equal the integer p, either 0 or 1. Parallel edges and self-loops are allowed.
- `{"op":"remove","id":s}` removes just the active edge with that ID.
- `{"op":"query","u":i,"v":j}` requests an answer in the current graph.

## Query results

Return a list in query order. Each entry has a boolean `connected` and integer `parity`. Connectivity ignores the constraints. Each vertex connects to itself. Determine parity by the first applicable rule.

1. If disconnected, return -1 even if either component is inconsistent.
2. If no coloring satisfies all active edges anywhere in their connected component, return 2. A contradiction in a separate component has no effect.
3. Otherwise return the forced XOR of the two colors, 0 or 1.

Removing an edge can restore consistency.

## Worked examples

### Example 1

Input to `solve`

```json
{"n": 2, "events": [{"op": "query", "u": 1, "v": 0}, {"op": "add", "id": "e", "u": 0, "v": 1, "parity": 1}, {"op": "query", "u": 1, "v": 0}]}
```

Returned value

```json
{"schema": "parity-links/1", "result": [{"connected": false, "parity": -1}, {"connected": true, "parity": 1}]}
```

Adding the edge forces different colors.

### Example 2

Input to `solve`

```json
{"n": 2, "events": [{"op": "add", "id": "e", "u": 0, "v": 1, "parity": 1}, {"op": "add", "id": "b", "u": 0, "v": 1, "parity": 0}, {"op": "query", "u": 1, "v": 0}, {"op": "remove", "id": "b"}, {"op": "query", "u": 1, "v": 0}]}
```

Returned value

```json
{"schema": "parity-links/1", "result": [{"connected": true, "parity": 2}, {"connected": true, "parity": 1}]}
```

Removing the conflicting edge restores consistency.

Return only one <code>...</code> block containing the complete solve(case) implementation. Nothing may appear before or after the block.
