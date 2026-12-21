# Pack records into an aligned byte buffer

Choose byte offsets for records in a fixed-size buffer. Each record occupies a contiguous byte range with its own alignment requirement. You may reorder records and leave gaps.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

IDs are ASCII strings. Object order is irrelevant, and booleans differ from integers. The rules below specify where list order matters.

Your function must return `{"schema":"aligned-layout/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case` contains positive integer `buffer_size` and a nonempty `records` list. Each record has a unique string `id`, positive integer byte `size`, and `alignment` in `{1,2,4,8,16}`.

Return `result` as an object mapping every record ID to its integer starting offset.

## Required behavior

Offsets must be nonnegative. A record at offset p occupies `[p,p+size)`; its end must be at most buffer_size. Ranges must not overlap, although one may end exactly where another starts. Each starting offset must be divisible by that record's alignment. Alignment does not require the size or ending offset to be a multiple.

Any valid layout is accepted; minimizing size, preserving input order, or choosing the lowest offsets is not required. A layout always exists. Limits: 10 records, size at most 32 bytes, buffer_size at most 512.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "records": [
    {
      "id": "a",
      "size": 1,
      "alignment": 1
    },
    {
      "id": "b",
      "size": 3,
      "alignment": 4
    }
  ],
  "buffer_size": 7
}
```

One valid return value:

```json
{
  "schema": "aligned-layout/1",
  "result": {
    "a": 0,
    "b": 4
  }
}
```

### Example 2

Input to `solve`:

```json
{
  "records": [
    {
      "id": "header",
      "size": 2,
      "alignment": 8
    },
    {
      "id": "data",
      "size": 3,
      "alignment": 4
    },
    {
      "id": "flag",
      "size": 1,
      "alignment": 1
    }
  ],
  "buffer_size": 9
}
```

One valid return value:

```json
{
  "schema": "aligned-layout/1",
  "result": {
    "header": 0,
    "data": 4,
    "flag": 7
  }
}
```


Respond with exactly one <code>...</code> block containing your complete Python implementation of solve(case). Do not solve only the examples. Nothing may appear before or after the block.
