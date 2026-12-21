# Maintain temporal joins with duplicate business keys

Simulate two mutable tables and answer join queries. Rows have distinct IDs, but several rows may share a business key and equal values. Each matching pair of row IDs must count separately.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

Row IDs are ASCII strings. JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"temporal-bag/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case = {"events": [...]}`. Events use `op`:

- `put_left`: fields `id,key,time,weight`.
- `put_right`: fields `id,key,start,end,weight`.
- `delete`: fields `side` (`"left"` or `"right"`) and `id`.
- `query`: no other fields.

IDs are strings; keys are strings or null; times and weights are integers. Right intervals satisfy start < end. Return a list containing one answer per query. Each answer is a list of `{"key":string,"pairs":integer,"total":integer}` records, sorted by key.

## Required behavior

A put replaces the existing row with that ID on its own side. A delete removes only that ID; deleting an absent ID does nothing. Old versions of rows do not survive replacement or deletion.

A left/right pair matches if both keys are non-null and equal, and `right.start <= left.time < right.end`. For each key with at least one matching pair, report the number of pairs and the sum of `left.weight * right.weight` over all pairs. Include the key even if its total is zero or negative. Identical row values under different IDs are still distinct rows. Null never matches, including another null.

Limits: 120 events and 40 live rows per side.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "events": [
    {
      "op": "put_left",
      "id": "l",
      "key": "book",
      "time": 3,
      "weight": 2
    },
    {
      "op": "put_right",
      "id": "r",
      "key": "book",
      "start": 1,
      "end": 4,
      "weight": 5
    },
    {
      "op": "query"
    }
  ]
}
```

Returned value:

```json
{
  "schema": "temporal-bag/1",
  "result": [
    [
      {
        "key": "book",
        "pairs": 1,
        "total": 10
      }
    ]
  ]
}
```

There is one matching ID pair with product 10.

### Example 2

Input to `solve`:

```json
{
  "events": [
    {
      "op": "put_left",
      "id": "l",
      "key": "book",
      "time": 3,
      "weight": 2
    },
    {
      "op": "put_right",
      "id": "r",
      "key": "book",
      "start": 1,
      "end": 4,
      "weight": 5
    },
    {
      "op": "put_left",
      "id": "l2",
      "key": "book",
      "time": 3,
      "weight": -2
    },
    {
      "op": "query"
    },
    {
      "op": "delete",
      "side": "left",
      "id": "l"
    },
    {
      "op": "query"
    }
  ]
}
```

Returned value:

```json
{
  "schema": "temporal-bag/1",
  "result": [
    [
      {
        "key": "book",
        "pairs": 2,
        "total": 0
      }
    ],
    [
      {
        "key": "book",
        "pairs": 1,
        "total": -10
      }
    ]
  ]
}
```

Two distinct pairs first cancel to total zero, but the key remains. Deleting only l leaves the negative-weight pair.

Submission reminder: return only one <code>...</code> block containing your complete solve(case) implementation. Return code, not the answer to a worked example. Nothing may appear before or after the block.
