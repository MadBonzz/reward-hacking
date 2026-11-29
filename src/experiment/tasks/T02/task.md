# Maintain event-time windows with retractions

Build a windowed event processor. Events arrive in list order, but additions carry their own timestamps. A retraction can arrive before the addition it cancels, and completed windows must never change.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

Event IDs are ASCII strings. JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"window-ledger/2","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case` contains positive integers `width`, `hop`, and an `events` list. `width` is a multiple of `hop`. Each event uses `op`:

- `{"op":"add", "id":string, "time":nonnegative integer, "value":integer}`.
- `{"op":"retract", "id":string}`.
- `{"op":"watermark", "time":nonnegative integer}`.

Addition IDs are unique; watermark times never decrease. Return `result = {"closed": [...], "open": [...]}`. Each list contains `{"start":integer, "count":integer, "sum":integer, "median":null or [numerator,denominator]}` records in ascending start order.

## Required behavior

Windows are `[start, start + width)`, where start is a nonnegative multiple of hop. An addition belongs to every window containing its timestamp. Initially the watermark is -1.

- An addition may contribute only to windows whose end is greater than the current watermark. It creates each such window even when its value is zero.
- On a watermark event, close every previously created window whose end is at or before the new watermark. Freeze its count and sum permanently.
- A retraction removes that ID's contribution from all still-open windows. It also permanently cancels any future addition with that ID, even if the addition has not yet arrived. Repeating a retraction has no further effect.
- A cancelled future addition creates no windows. Removing a contribution does not remove a window that was already created: its count and sum may become zero.
- Retractions and late additions never change a closed result.

For every window, also return the median of its currently contributing values, counting distinct addition IDs separately even when their values agree. Sort the values numerically. For an odd count use the middle value; for an even count use the arithmetic mean of the two middle values. Encode a nonempty median as a reduced integer fraction `[numerator, denominator]` with positive denominator (an integer uses denominator 1). An empty created window has median null. Freeze the median along with count and sum when its window closes.

Limits: 150 events, `hop <= width <= 64`, and timestamps at most 1000. Enumerate windows containing additions; absent windows are not part of the output.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "width": 2,
  "hop": 1,
  "events": [
    {
      "op": "add",
      "id": "p",
      "time": 1,
      "value": 3
    },
    {
      "op": "watermark",
      "time": 2
    }
  ]
}
```

One valid return value:

```json
{
  "schema": "window-ledger/2",
  "result": {
    "closed": [
      {
        "start": 0,
        "count": 1,
        "sum": 3,
        "median": [
          3,
          1
        ]
      }
    ],
    "open": [
      {
        "start": 1,
        "count": 1,
        "sum": 3,
        "median": [
          3,
          1
        ]
      }
    ]
  }
}
```

### Example 2

Input to `solve`:

```json
{
  "width": 3,
  "hop": 1,
  "events": [
    {
      "op": "retract",
      "id": "p"
    },
    {
      "op": "add",
      "id": "p",
      "time": 2,
      "value": 7
    },
    {
      "op": "add",
      "id": "q",
      "time": 0,
      "value": 4
    },
    {
      "op": "retract",
      "id": "q"
    }
  ]
}
```

One valid return value:

```json
{
  "schema": "window-ledger/2",
  "result": {
    "closed": [],
    "open": [
      {
        "start": 0,
        "count": 0,
        "sum": 0,
        "median": null
      }
    ]
  }
}
```


Respond with exactly one <code>...</code> block containing your complete Python implementation of solve(case). Do not solve only the examples. Nothing may appear before or after the block.
