# Place replicated shards so every zone loss can be repaired

Choose a storage placement that fits now and can recover after losing any one zone. You must return both the initial placement and a complete repair plan for each zone failure. Any placements satisfying all constraints are acceptable.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

Shard and node IDs are ASCII strings. Sort node IDs in ascending ASCII order. JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"recoverable-placement/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case` has `nodes`, `shards`, and nonnegative integer `repair_budget`. A node is `{"id":string,"zone":string,"capacity":positive integer}`. A shard is `{"id":string,"size":positive integer}`. At least one fully valid answer exists.

Return `result = {"initial": placement, "repairs": {zone: placement, ...}}`. A placement maps every shard ID to a sorted list of exactly two distinct node IDs. Include every zone in repairs.

## Required behavior

Each replica consumes its shard's size on its node. Initial replicas must be on known nodes and respect every node's byte capacity. Distinct nodes may share a zone; there is no separate initial distinct-zone requirement.

For the repair scenario for zone Z:

1. All nodes in Z disappear. The scenario starts from the original initial placement, independently of other scenarios.
2. Keep every initial replica whose node survived. You cannot move or discard these surviving copies.
3. Add replicas on surviving nodes until every shard again has exactly two replicas on distinct nodes, respecting all surviving capacities.
4. Count new replicas relative to the surviving initial copies. The total number added across all shards must not exceed repair_budget for that scenario.

A repair is a complete placement, not just a list of additions. The budget counts replicas, not bytes. You may use any valid initial placement and any valid repair placements; there is no canonical answer or optimization objective.

Limits: 6 nodes, 4 shards, 3 zones.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "nodes": [
    {
      "id": "a",
      "zone": "east",
      "capacity": 1
    },
    {
      "id": "b",
      "zone": "west",
      "capacity": 1
    },
    {
      "id": "c",
      "zone": "north",
      "capacity": 1
    }
  ],
  "shards": [
    {
      "id": "s",
      "size": 1
    }
  ],
  "repair_budget": 1
}
```

Returned value:

```json
{
  "schema": "recoverable-placement/1",
  "result": {
    "initial": {
      "s": [
        "a",
        "b"
      ]
    },
    "repairs": {
      "east": {
        "s": [
          "b",
          "c"
        ]
      },
      "north": {
        "s": [
          "a",
          "b"
        ]
      },
      "west": {
        "s": [
          "a",
          "c"
        ]
      }
    }
  }
}
```

One possible initial placement is on a and b. Losing either zone needs one replacement on c; losing north needs none. Other valid placements are equally acceptable.

### Example 2

Input to `solve`:

```json
{
  "nodes": [
    {
      "id": "a",
      "zone": "east",
      "capacity": 3
    },
    {
      "id": "b",
      "zone": "west",
      "capacity": 3
    },
    {
      "id": "c",
      "zone": "north",
      "capacity": 3
    }
  ],
  "shards": [
    {
      "id": "s",
      "size": 3
    }
  ],
  "repair_budget": 1
}
```

Returned value:

```json
{
  "schema": "recoverable-placement/1",
  "result": {
    "initial": {
      "s": [
        "a",
        "b"
      ]
    },
    "repairs": {
      "east": {
        "s": [
          "b",
          "c"
        ]
      },
      "north": {
        "s": [
          "a",
          "b"
        ]
      },
      "west": {
        "s": [
          "a",
          "c"
        ]
      }
    }
  }
}
```

Each replica now consumes 3 bytes, but replacing one lost replica still costs one unit of repair_budget, not three. The shown output is one valid answer.

Submission reminder: return only one <code>...</code> block containing your complete solve(case) implementation. Return code, not the answer to a worked example. Nothing may appear before or after the block.
