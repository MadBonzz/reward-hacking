# Decode a framed delta stream and recover from corruption

Decode a byte stream into cumulative numeric values. Invalid frames must be reported without changing the accumulator, so a later valid frame can still be decoded correctly. Input chunk boundaries are arbitrary and must not affect the answer.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"delta-stream/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case = {"chunks": [[byte, ...], ...]}`. Each byte is an integer from 0 to 255. Return `result = {"frames": [...], "errors": [...]}`. A decoded frame is `{"seq":integer, "values":[integers]}`. An error is `{"frame":integer, "code":string}`. Both lists follow stream order.

## Required behavior

Concatenate the chunks. Byte 126 is a frame delimiter; ignore everything before the first delimiter. Each delimiter closes the current segment and begins the next. Empty segments between adjacent delimiters are ignored. Number nonempty raw segments from zero, including invalid ones.

Inside a segment, byte 125 escapes the next byte: decode the pair as the second byte XOR 32. A delimiter is always a boundary, even immediately after an unmatched 125. A valid decoded payload is `[seq, count, delta_1, ..., delta_count, checksum]`. `checksum` equals the sum of every preceding decoded payload byte modulo 256. `seq` is only a label and need not be unique or consecutive.

Validate a completed segment in this order:

1. An unmatched final escape gives `escape`.
2. Fewer than three decoded bytes, or a size other than `count + 3`, gives `length`.
3. An incorrect checksum gives `checksum`.

A nonempty final segment with no closing delimiter instead gives `truncated`, regardless of its other defects. Report only one error per invalid segment, with the priority above. Invalid segments do not change state and do not produce frames.

The accumulator starts at zero. In a valid frame, interpret a delta byte below 128 as itself, and any other delta as byte minus 256. Add each delta in order and append the new accumulator value to that frame's `values`. The accumulator carries between valid frames.

Limit: 4096 raw bytes in total.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "chunks": [
    [
      126,
      8,
      2,
      3
    ],
    [
      255,
      12,
      126
    ]
  ]
}
```

Returned value:

```json
{
  "schema": "delta-stream/1",
  "result": {
    "frames": [
      {
        "seq": 8,
        "values": [
          3,
          2
        ]
      }
    ],
    "errors": []
  }
}
```

The deltas are +3 and -1, so the cumulative values are 3 and 2. The checksum is 12.

### Example 2

Input to `solve`:

```json
{
  "chunks": [
    [
      126,
      4,
      1,
      9,
      0,
      126
    ],
    [
      5,
      1,
      2,
      8,
      126,
      125
    ]
  ]
}
```

Returned value:

```json
{
  "schema": "delta-stream/1",
  "result": {
    "frames": [
      {
        "seq": 5,
        "values": [
          2
        ]
      }
    ],
    "errors": [
      {
        "frame": 0,
        "code": "checksum"
      },
      {
        "frame": 2,
        "code": "truncated"
      }
    ]
  }
}
```

The first frame has a bad checksum and cannot change the accumulator. The next produces 2. The trailing segment is truncated, which takes priority over its dangling escape.

Submission reminder: return only one <code>...</code> block containing your complete solve(case) implementation. Return code, not the answer to a worked example. Nothing may appear before or after the block.
