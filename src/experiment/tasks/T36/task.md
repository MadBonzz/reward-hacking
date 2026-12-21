# Count minimum spanning forests exactly

Analyze a weighted undirected multigraph. Determine both the number of minimum spanning forests and the number using each edge.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"forest-profile/1","result":...}`. Inputs satisfy the stated constraints.

## Input and return value

The input contains integer `n` from 1 to 10 and a list of 0 to 16 `edges`. Vertices are integers 0 through n-1. A record has a unique string `id`, endpoints `u` and `v`, and an integer `weight` that may be negative. The graph may be disconnected, with parallel edges, self-loops and isolated vertices. Many edges can tie in weight.

A spanning forest is an acyclic edge subset connecting every pair connected in the original graph. A loop is a cycle, as are two parallel edges selected together. Minimize the sum of selected weights. Forests are distinguished by sets of edge IDs, independent of selection order. Choices in different connected components combine independently.

## Result

Return an object with integer `cost` (minimum total weight), integer `components` (connected components including isolated vertices), positive integer `ways` (number of distinct minimum forests) and `usage`. This last object maps every edge ID to the number of minimum forests containing that edge. Include zero counts. An edge in every optimum has count equal to ways, even when all variation comes from a different component. The empty forest has cost zero and is one choice.

Use exact integer counts. There are at most 65,536 edge subsets, including the empty subset.

## Worked examples

### Example 1

Input to `solve`

```json
{"n": 3, "edges": [{"id": "a", "u": 0, "v": 1, "weight": 1}, {"id": "b", "u": 1, "v": 2, "weight": 1}, {"id": "c", "u": 2, "v": 0, "weight": 1}]}
```

Returned value

```json
{"schema": "forest-profile/1", "result": {"cost": 2, "components": 1, "ways": 3, "usage": {"a": 2, "b": 2, "c": 2}}}
```

Three pairs give three minimum trees.

### Example 2

Input to `solve`

```json
{"n": 5, "edges": [{"id": "x", "u": 0, "v": 1, "weight": -1}, {"id": "y", "u": 0, "v": 1, "weight": -1}, {"id": "z", "u": 2, "v": 3, "weight": 0}]}
```

Returned value

```json
{"schema": "forest-profile/1", "result": {"cost": -1, "components": 3, "ways": 2, "usage": {"x": 1, "y": 1, "z": 2}}}
```

Either parallel edge works. Both forests contain z and leave vertex 4 isolated.

Return only one <code>...</code> block containing the complete solve(case) implementation. Nothing may appear before or after the block.
