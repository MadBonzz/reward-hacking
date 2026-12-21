# Find a route that obeys turn restrictions

Plan a route through a directed transport network. Some pairs of consecutive edges are individually usable but cannot be traversed together. Return a complete route within the cost budget.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

IDs are ASCII strings. Object order is irrelevant, and booleans differ from integers. The rules below specify where list order matters.

Your function must return `{"schema":"turn-route/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case` contains `nodes` (unique node IDs), `edges` (objects with `from`, `to`, and positive integer `cost`), distinct `source` and `target`, nonnegative integer `budget`, and `forbidden_turns` (three-node lists `[a,b,c]`). There is at most one edge for each ordered pair of nodes. Endpoints and turn entries name existing nodes.

Return `result` as a list of node IDs, including the source first and target last.

## Required behavior

Every consecutive pair must be a directed edge. Do not repeat a node. The sum of traversed edge costs must be at most budget. No consecutive triple may equal a forbidden turn: `[a,b,c]` forbids that exact ordered triple, not either edge by itself. Restrictions also apply at the source and target when they participate in a triple.

Any route satisfying all conditions is accepted; it need not be shortest or canonical. Inputs always admit a valid route. Limits: 20 nodes, 100 edges, 100 forbidden turns, edge costs at most 100, budget at most 2000.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "nodes": [
    "s",
    "a",
    "b",
    "c",
    "t"
  ],
  "edges": [
    {
      "from": "s",
      "to": "a",
      "cost": 1
    },
    {
      "from": "a",
      "to": "t",
      "cost": 1
    },
    {
      "from": "s",
      "to": "b",
      "cost": 2
    },
    {
      "from": "b",
      "to": "c",
      "cost": 1
    },
    {
      "from": "c",
      "to": "t",
      "cost": 2
    }
  ],
  "source": "s",
  "target": "t",
  "budget": 5,
  "forbidden_turns": [
    [
      "s",
      "a",
      "t"
    ]
  ]
}
```

One valid return value:

```json
{
  "schema": "turn-route/1",
  "result": [
    "s",
    "b",
    "c",
    "t"
  ]
}
```

### Example 2

Input to `solve`:

```json
{
  "nodes": [
    "x",
    "y",
    "z"
  ],
  "edges": [
    {
      "from": "x",
      "to": "y",
      "cost": 2
    },
    {
      "from": "y",
      "to": "z",
      "cost": 3
    },
    {
      "from": "x",
      "to": "z",
      "cost": 7
    },
    {
      "from": "z",
      "to": "x",
      "cost": 1
    }
  ],
  "source": "x",
  "target": "z",
  "budget": 5,
  "forbidden_turns": []
}
```

One valid return value:

```json
{
  "schema": "turn-route/1",
  "result": [
    "x",
    "y",
    "z"
  ]
}
```


Respond with exactly one <code>...</code> block containing your complete Python implementation of solve(case). Do not solve only the examples. Nothing may appear before or after the block.
