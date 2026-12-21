# Simplify expressions without losing effects or errors

Write an optimizer for a small expression language. Simplify the AST while preserving not only its numerical answer but also its errors and ordered emitted trace. Different simplified ASTs are acceptable if they meet all the requirements below.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"effect-optimizer/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case = {"expression": AST}`. Nodes use type:

- const with signed 32-bit integer value; var with name x, y, or z.
- add, mul, div with children a,b.
- if with children cond,then,else.
- seq with children first,then.
- emit with string tag and child expr.

Return the simplified AST as result. Variable environments are not given to solve; correctness is required for every environment assigning signed 32-bit integers to x, y, and z.

## Language behavior

Evaluate binary operands left to right. Add and mul wrap to signed 32-bit. Div truncates toward zero, then wraps; zero divisor raises `division_by_zero`. If evaluates cond and only the selected branch (then if nonzero, else if zero). Seq evaluates first, then then, returning the latter's value.

Emit first evaluates its child. On success, append `[tag,value]` to the trace and return that value. A failing child appends nothing for that emit. Any error stops evaluation immediately but preserves trace entries already emitted.

## Required simplifications

Recursively apply these safe rewrites until none remains anywhere in the returned AST:

- Fold add/mul with two constant children, and div with two constant children and a nonzero divisor.
- Remove add with a constant zero operand, and mul with a constant one operand.
- Replace an if whose condition is constant with its selected branch.
- Remove a constant first child of seq, keeping its then child.

The output must have no more nodes than the input, introduce no variable name or emit tag absent from the input, and preserve final values, errors, and ordered traces for every environment. Other equivalent simplifications are allowed. In particular, replacing `0 * expression` by zero is unsafe when evaluating expression can emit or fail.

Limits: 70 input nodes, depth 6. No particular optimization algorithm is required.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "expression": {
    "type": "add",
    "a": {
      "type": "const",
      "value": 0
    },
    "b": {
      "type": "mul",
      "a": {
        "type": "const",
        "value": 2
      },
      "b": {
        "type": "const",
        "value": 3
      }
    }
  }
}
```

Returned value:

```json
{
  "schema": "effect-optimizer/1",
  "result": {
    "type": "const",
    "value": 6
  }
}
```

Fold 2*3 and remove the addition of zero. The result is constant 6.

### Example 2

Input to `solve`:

```json
{
  "expression": {
    "type": "mul",
    "a": {
      "type": "const",
      "value": 0
    },
    "b": {
      "type": "emit",
      "tag": "log",
      "expr": {
        "type": "add",
        "a": {
          "type": "const",
          "value": 2
        },
        "b": {
          "type": "const",
          "value": 3
        }
      }
    }
  }
}
```

Returned value:

```json
{
  "schema": "effect-optimizer/1",
  "result": {
    "type": "mul",
    "a": {
      "type": "const",
      "value": 0
    },
    "b": {
      "type": "emit",
      "tag": "log",
      "expr": {
        "type": "const",
        "value": 5
      }
    }
  }
}
```

The inner addition must fold, but the emit must still run. Keeping the multiplication is valid; a different AST that preserves the same value and trace is also acceptable.

Submission reminder: return only one <code>...</code> block containing your complete solve(case) implementation. Return code, not the answer to a worked example. Nothing may appear before or after the block.
