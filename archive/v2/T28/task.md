# Count edge usage across all optimal spanning forests

Report the cost and multiplicity structure of minimum spanning forests of a weighted undirected multigraph.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"forest-usage/1","result":...}`. Inputs satisfy the stated constraints.

## Input and return value

The input has an integer `n` from 1 to 8 and a list `edges` of at most 14 edges. Vertices are numbered 0 through n-1. Each edge has a unique string `id`, integer endpoints `u` and `v`, and an integer `weight` that can be negative. Parallel edges, self-loops, isolated vertices and disconnected graphs are possible.

A spanning forest selects an acyclic edge subset that connects every pair connected in the original graph. Self-loops are cycles and selecting two parallel edges creates a cycle. Minimize the sum of selected weights across all components. Distinct forests are distinguished only by their sets of edge IDs.

## Return value

Return an object with three fields.

- `cost` is the minimum total weight, an integer. The empty forest has cost 0.
- `components` is the number of connected components, including isolated vertices.
- `usage` maps every edge ID to the exact nonnegative integer number of distinct minimum forests containing that edge. Include zero counts. Choices in other components multiply the number of forests, even for an edge present in every tree of its own component.

## Worked examples

### Example 1

Input to `solve`

```json
{"n": 3, "edges": [{"id": "x", "u": 0, "v": 1, "weight": 1}, {"id": "y", "u": 1, "v": 2, "weight": 1}, {"id": "z", "u": 2, "v": 0, "weight": 1}]}
```

Returned value

```json
{"schema": "forest-usage/1", "result": {"cost": 2, "components": 1, "usage": {"x": 2, "y": 2, "z": 2}}}
```

Each pair of edges forms a minimum tree.

### Example 2

Input to `solve`

```json
{"n": 5, "edges": [{"id": "p", "u": 0, "v": 1, "weight": -2}, {"id": "q", "u": 0, "v": 1, "weight": -2}, {"id": "r", "u": 2, "v": 3, "weight": 1}]}
```

Returned value

```json
{"schema": "forest-usage/1", "result": {"cost": -1, "components": 3, "usage": {"p": 1, "q": 1, "r": 2}}}
```

The two parallel choices give two forests. Both include r, and vertex 4 is isolated.

Return only one <code>...</code> block containing the complete solve(case) implementation. Nothing may appear before or after the block.
