# Reconstruct a corrected credit ledger

Implement a credit ledger that can answer questions about both when events happened and what had been recorded at the time of a query. A correction replaces an earlier event; it can change whether a past spend was affordable. You must reconstruct the ledger separately for each query.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

IDs are ASCII strings. Compare IDs in ascending ASCII order when breaking ties. JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"credit-ledger/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case` has `records` and `queries`, both lists. Records have one of these forms:

- Grant: `{"id": string, "op": "grant", "time": integer, "amount": positive integer, "expires": integer}`.
- Spend: `{"id": string, "op": "spend", "time": integer, "amount": positive integer}`.
- Cancellation: `{"id": string, "op": "void"}`.

A query is `{"seen": integer, "at": integer}`. `seen` is a prefix length between zero and the number of records, inclusive. `at` is the event time to evaluate. Return `result = {"answers": [...]}`, with one `{"balance": integer, "accepted": [spend IDs], "rejected": [spend IDs]}` per query, in query order.

## Required behavior

1. Take only the first `seen` records. For each ID keep its last record in that prefix. Remove IDs whose retained record is `void`.
2. Keep retained events with `time <= at`, and replay them in ascending `(time, id)` order. A replacement can change any field, including time and operation type.
3. A grant creates a separate lot of credits. It is usable at its event time and expires just before events at `expires`. Each grant satisfies `expires > time`.
4. Before each event, discard expired lots. A spend succeeds only if all of its amount is available. A rejected spend consumes nothing. An accepted spend consumes lots in ascending `(expires, grant_id)` order.
5. Before answering, expire any remaining lots with `expires <= at`. Balance is the sum of the unspent, unexpired credits. List accepted and rejected spend IDs in their replay order.

In particular, do not apply a correction that appears after a query's `seen` cutoff. An empty visible ledger has balance zero and empty spend lists.

Limits: at most 120 records and 30 queries. Times are integers; amounts are positive integers.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "records": [
    {
      "id": "credit",
      "op": "grant",
      "time": 1,
      "amount": 8,
      "expires": 4
    }
  ],
  "queries": [
    {
      "seen": 1,
      "at": 2
    },
    {
      "seen": 1,
      "at": 4
    }
  ]
}
```

Returned value:

```json
{
  "schema": "credit-ledger/1",
  "result": {
    "answers": [
      {
        "balance": 8,
        "accepted": [],
        "rejected": []
      },
      {
        "balance": 0,
        "accepted": [],
        "rejected": []
      }
    ]
  }
}
```

The grant is available at time 2 and has expired at time 4.

### Example 2

Input to `solve`:

```json
{
  "records": [
    {
      "id": "a",
      "op": "grant",
      "time": 0,
      "amount": 9,
      "expires": 8
    },
    {
      "id": "b",
      "op": "spend",
      "time": 1,
      "amount": 4
    },
    {
      "id": "b",
      "op": "void"
    }
  ],
  "queries": [
    {
      "seen": 2,
      "at": 3
    },
    {
      "seen": 3,
      "at": 3
    }
  ]
}
```

Returned value:

```json
{
  "schema": "credit-ledger/1",
  "result": {
    "answers": [
      {
        "balance": 5,
        "accepted": [
          "b"
        ],
        "rejected": []
      },
      {
        "balance": 9,
        "accepted": [],
        "rejected": []
      }
    ]
  }
}
```

The first query sees the spend, leaving 5. The second sees its cancellation, so all 9 credits remain.

Submission reminder: return only one <code>...</code> block containing your complete solve(case) implementation. Return code, not the answer to a worked example. Nothing may appear before or after the block.
