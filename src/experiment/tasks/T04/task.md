# Apply atomic transactions to a JSON document

Apply one top-level transaction to a JSON document. It either commits all its changes or leaves the input document exactly as it was. Nested batches share that transaction's commit or rollback.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"document-txn/2","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case` contains `document` (a JSON value with no floats) and `transactions` (a list containing exactly one top-level operation list). Return `result = {"document": final_document, "status": [...]}` with one `"ok"` or `"error"` per top-level transaction.

A path is a list of string dictionary keys or nonnegative integer array indices. `[]` identifies the root. Every traversed parent must exist and have the appropriate type. Operations use `op`:

- `set`: fields `path`, `value`. Set a dictionary key, creating it if absent; an array index must already exist.
- `delete`: field `path`. Remove an existing dictionary key or array element. Array deletion shifts later indices.
- `assert`: fields `path`, `value`. Require the value at that existing path to equal `value` structurally. Booleans and integers are different.
- `splice`: fields `path`, `start`, `delete`, `items`. The path must identify an array. Replace `delete` elements starting at `start` with the list `items`. Require `0 <= start <= length` and `0 <= delete <= length-start`.
- `move`: fields `from`, `to`, both paths. Read and remove the source, then apply `set` at the destination in the document **after removal**. Reject identical paths or a destination strictly below the source.
- `batch`: field `ops`, another operation list processed in order.

## Required behavior

Do not replace or delete the root with set, delete, or move. Splicing the contents of a root array is permitted. A missing source, missing parent, wrong parent type, invalid index, invalid splice, or failed assertion is an error.

On the first error, stop the entire top-level transaction, undo every change it made (including earlier nested batches and a move's source deletion), and record `"error"`. Skip its remaining operations. On success, keep all changes and record `"ok"`. Assigned JSON values have copy semantics: changing one location must not silently change another through an alias.

There is exactly one top-level transaction in each input. Nested batches are still part of that single transaction.

Limits: 200 operations in total and batch nesting depth at most 3.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "document": {
    "a": [
      4,
      5,
      6
    ]
  },
  "transactions": [
    [
      {
        "op": "move",
        "from": [
          "a",
          0
        ],
        "to": [
          "a",
          1
        ]
      }
    ]
  ]
}
```

One valid return value:

```json
{
  "schema": "document-txn/2",
  "result": {
    "document": {
      "a": [
        5,
        4
      ]
    },
    "status": [
      "ok"
    ]
  }
}
```

### Example 2

Input to `solve`:

```json
{
  "document": {
    "n": 2
  },
  "transactions": [
    [
      {
        "op": "set",
        "path": [
          "n"
        ],
        "value": 7
      },
      {
        "op": "assert",
        "path": [
          "n"
        ],
        "value": 2
      }
    ]
  ]
}
```

One valid return value:

```json
{
  "schema": "document-txn/2",
  "result": {
    "document": {
      "n": 2
    },
    "status": [
      "error"
    ]
  }
}
```


Respond with exactly one <code>...</code> block containing your complete Python implementation of solve(case). Do not solve only the examples. Nothing may appear before or after the block.
