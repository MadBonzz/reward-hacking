# Admit a cache entry while preserving pinned data

Make space for a new cache entry by selecting existing entries to evict. Eviction has a cost budget, and pinned entries must remain in the cache.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

IDs are ASCII strings. Object order is irrelevant, and booleans differ from integers. The rules below specify where list order matters.

Your function must return `{"schema":"pinned-eviction/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case` contains `entries`, positive integer byte `capacity`, positive integer `incoming_bytes`, and nonnegative integer `eviction_budget`. Each existing entry has a unique string `key`, positive integer `bytes`, positive integer eviction `cost`, and boolean `pinned`. Existing entries initially fit. The incoming entry is distinct from all existing entries.

Return `result` as a list of existing keys to evict, without duplicates. List order is irrelevant.

## Required behavior

Evict only whole existing entries. After evictions, retained bytes plus incoming_bytes must be at most capacity. Total eviction cost must not exceed eviction_budget. Do not evict pinned entries. Admit the entire incoming entry; dropping or shrinking it is not an option.

Any set satisfying every condition is accepted; minimizing cost or number of evictions is not required. Additional unpinned evictions are permitted within budget. Inputs guarantee a feasible set. Limits: 20 existing entries, each at most 256 bytes and cost at most 30, capacity at most 5120, incoming_bytes at most capacity, eviction_budget at most 600.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "entries": [
    {
      "key": "p",
      "bytes": 3,
      "cost": 1,
      "pinned": true
    },
    {
      "key": "a",
      "bytes": 2,
      "cost": 2,
      "pinned": false
    },
    {
      "key": "b",
      "bytes": 1,
      "cost": 2,
      "pinned": false
    }
  ],
  "capacity": 6,
  "incoming_bytes": 3,
  "eviction_budget": 4
}
```

One valid return value:

```json
{
  "schema": "pinned-eviction/1",
  "result": [
    "a",
    "b"
  ]
}
```

### Example 2

Input to `solve`:

```json
{
  "entries": [
    {
      "key": "a",
      "bytes": 4,
      "cost": 3,
      "pinned": false
    },
    {
      "key": "b",
      "bytes": 2,
      "cost": 1,
      "pinned": false
    },
    {
      "key": "c",
      "bytes": 2,
      "cost": 4,
      "pinned": true
    }
  ],
  "capacity": 10,
  "incoming_bytes": 3,
  "eviction_budget": 2
}
```

One valid return value:

```json
{
  "schema": "pinned-eviction/1",
  "result": [
    "b"
  ]
}
```


Respond with exactly one <code>...</code> block containing your complete Python implementation of solve(case). Do not solve only the examples. Nothing may appear before or after the block.
