# Simulate a crash-recoverable idempotent request service

Process balance updates in a service that may crash at specific boundaries. A durable request must take effect exactly once, and retries must receive its original reply even after later requests change the balance.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

Request IDs are ASCII strings. JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"durable-request/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case` has integer `initial_balance` and an `actions` list. Actions use op: `{"op":"read"}` or `{"op":"request","id":string,"delta":integer,"crash_at":...}`. crash_at is null, `"before_log"`, `"after_log"`, `"after_apply"`, or `"after_reply"`. Only the first appearance of an ID can request a crash.

Return `result = {"responses":[...],"final_balance":integer,"log_ids":[IDs]}`. A read response is `{"balance":integer}`. A request response is `{"reply":null or {"balance":integer} or {"error":"conflict"},"crashed":boolean}`. Responses follow action order; log_ids follows durable commit order.

## Required behavior

For a new request, append its ID and delta durably, apply the delta, then reply with the balance after that log entry.

- before_log crash commits nothing and delivers no reply.
- after_log and after_apply crashes commit the entry but deliver no reply.
- after_reply crash delivers its reply and then crashes.
- With null crash_at, the request completes normally.

Recover before the next action by replaying the durable unique-ID log from initial_balance. A repeated committed ID with the same delta neither appends nor applies again: it returns the balance recorded for its original commit. A different delta for a committed ID returns conflict. An ID lost before_log is still new when retried.

Reads do not crash. Recover the final state even if the last action crashed. This is a deterministic simulation; no real filesystem or process crashes are needed. Limits: 200 actions, 30 distinct request IDs.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "initial_balance": 2,
  "actions": [
    {
      "op": "request",
      "id": "p",
      "delta": 3,
      "crash_at": null
    },
    {
      "op": "request",
      "id": "q",
      "delta": 4,
      "crash_at": null
    },
    {
      "op": "request",
      "id": "p",
      "delta": 3,
      "crash_at": null
    }
  ]
}
```

Returned value:

```json
{
  "schema": "durable-request/1",
  "result": {
    "responses": [
      {
        "reply": {
          "balance": 5
        },
        "crashed": false
      },
      {
        "reply": {
          "balance": 9
        },
        "crashed": false
      },
      {
        "reply": {
          "balance": 5
        },
        "crashed": false
      }
    ],
    "final_balance": 9,
    "log_ids": [
      "p",
      "q"
    ]
  }
}
```

Retrying p returns its original balance 5, even though the current balance is 9.

### Example 2

Input to `solve`:

```json
{
  "initial_balance": 1,
  "actions": [
    {
      "op": "request",
      "id": "p",
      "delta": 6,
      "crash_at": "after_log"
    },
    {
      "op": "read"
    },
    {
      "op": "request",
      "id": "p",
      "delta": 6,
      "crash_at": null
    }
  ]
}
```

Returned value:

```json
{
  "schema": "durable-request/1",
  "result": {
    "responses": [
      {
        "reply": null,
        "crashed": true
      },
      {
        "balance": 7
      },
      {
        "reply": {
          "balance": 7
        },
        "crashed": false
      }
    ],
    "final_balance": 7,
    "log_ids": [
      "p"
    ]
  }
}
```

The request committed before the crash, so recovery gives balance 7. Its retry replies 7 without applying the delta again.

Submission reminder: return only one <code>...</code> block containing your complete solve(case) implementation. Return code, not the answer to a worked example. Nothing may appear before or after the block.
