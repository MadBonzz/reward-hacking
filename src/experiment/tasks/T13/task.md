# Build an undoable text editor with sticky markers

Simulate a text editor with named markers at character boundaries. A marker's left/right bias controls whether it stays before or moves after newly inserted text. Undo and redo must restore markers as well as text.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

Marker names are ASCII strings. JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"marked-editor/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case` has ASCII `text` and an `operations` list. Operations use `op`:

- `insert` with `pos,text`: insert text at boundary pos.
- `delete` with `start,end`: remove the half-open range [start,end).
- `mark` with `name,pos,bias`: create or replace a marker; bias is `"L"` or `"R"`.
- `undo`, `redo`, `query`: no extra fields.

All positions are valid in the specified execution. Return one `{"text":string,"markers":[...]}` per query. Markers are sorted by name and each is `{"name":string,"pos":integer,"bias":"L" or "R"}`. A final query is guaranteed.

## Required behavior

Every insert, delete, and mark operation saves the entire prior text-and-marker state on undo history and clears redo history, even when the operation has no visible effect. Undo restores the previous state and puts the replaced state on redo history. Redo reverses that undo. Missing history makes either operation a no-op. Queries do not affect history.

On insertion at p, shift markers after p by the inserted length. A marker exactly at p shifts only if its bias is R. On deletion [a,b), a marker below a stays; one in [a,b) moves to a; one at or above b shifts left by b-a. Preserve marker names and biases. A mark operation replacing a name changes that marker's position and bias and can itself be undone.

Limits: 200 operations; text length stays at most 500.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "text": "hi",
  "operations": [
    {
      "op": "mark",
      "name": "left",
      "pos": 1,
      "bias": "L"
    },
    {
      "op": "insert",
      "pos": 1,
      "text": "!"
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
  "schema": "marked-editor/1",
  "result": [
    {
      "text": "h!i",
      "markers": [
        {
          "name": "left",
          "pos": 1,
          "bias": "L"
        }
      ]
    }
  ]
}
```

The L-biased marker stays before the inserted exclamation mark.

### Example 2

Input to `solve`:

```json
{
  "text": "word",
  "operations": [
    {
      "op": "mark",
      "name": "end",
      "pos": 4,
      "bias": "R"
    },
    {
      "op": "delete",
      "start": 1,
      "end": 4
    },
    {
      "op": "query"
    },
    {
      "op": "undo"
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
  "schema": "marked-editor/1",
  "result": [
    {
      "text": "w",
      "markers": [
        {
          "name": "end",
          "pos": 1,
          "bias": "R"
        }
      ]
    },
    {
      "text": "word",
      "markers": [
        {
          "name": "end",
          "pos": 4,
          "bias": "R"
        }
      ]
    }
  ]
}
```

Deletion moves end to boundary 1. Undo restores both word and its marker at boundary 4.

Submission reminder: return only one <code>...</code> block containing your complete solve(case) implementation. Return code, not the answer to a worked example. Nothing may appear before or after the block.
