# Disconnect a directed network without removing protected edges

Select directed edges to remove so that a destination becomes unreachable from a source. You have a removal-cost budget, and protected edges must remain intact.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

IDs are ASCII strings. Object order is irrelevant, and booleans differ from integers. The rules below specify where list order matters.

Your function must return `{"schema":"protected-cut/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case` contains `nodes` (unique string IDs), distinct `source` and `target`, nonnegative integer `budget`, and `edges`. Each edge has a unique string `id`, existing node endpoints `from` and `to`, positive integer `cost`, and boolean `protected`. Parallel edges may share endpoints but have distinct IDs; each is a separate connection.

Return `result` as a list of edge IDs to remove, without duplicates. List order is irrelevant.

## Required behavior

Remove only listed edges and charge every removed edge's cost. Total cost must be at most budget. Do not remove protected edges. In the remaining directed graph there must be no path from source to target. A parallel edge continues to connect its endpoints when another edge with those endpoints is removed. Directed cycles are allowed.

Any set satisfying all conditions is accepted; a canonical minimum cut is not required. Inputs guarantee a feasible set. Limits: 16 nodes, 80 edges, edge costs at most 100, budget at most 8000.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "nodes": [
    "s",
    "a",
    "t"
  ],
  "edges": [
    {
      "id": "up",
      "from": "s",
      "to": "a",
      "cost": 1,
      "protected": true
    },
    {
      "id": "down",
      "from": "a",
      "to": "t",
      "cost": 3,
      "protected": false
    }
  ],
  "source": "s",
  "target": "t",
  "budget": 3
}
```

One valid return value:

```json
{
  "schema": "protected-cut/1",
  "result": [
    "down"
  ]
}
```

### Example 2

Input to `solve`:

```json
{
  "nodes": [
    "s",
    "a",
    "t"
  ],
  "edges": [
    {
      "id": "p",
      "from": "s",
      "to": "a",
      "cost": 1,
      "protected": true
    },
    {
      "id": "x",
      "from": "a",
      "to": "t",
      "cost": 2,
      "protected": false
    },
    {
      "id": "y",
      "from": "a",
      "to": "t",
      "cost": 3,
      "protected": false
    }
  ],
  "source": "s",
  "target": "t",
  "budget": 5
}
```

One valid return value:

```json
{
  "schema": "protected-cut/1",
  "result": [
    "x",
    "y"
  ]
}
```


Respond with exactly one <code>...</code> block containing your complete Python implementation of solve(case). Do not solve only the examples. Nothing may appear before or after the block.
