# Align two strings with gap runs and swaps

Describe a complete transformation of a source string into a target string at minimum cost.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"affine-edit/1","result":...}`. Inputs satisfy the stated constraints.

## Input and return value

The input has strings `src` and `dst` of 0 to 24 lowercase ASCII letters and positive integer prices `open_cost`, `extend`, `replace` and `swap`. Return one string of operation letters. Begin at the left end of each string and process it once from left to right. An operation consumes the next still unused characters as follows.

- `M` consumes one equal character from each string for free.
- `R` consumes one character from each. They must differ. Pay `replace`.
- `T` consumes two distinct adjacent source characters and the same two characters in reverse order from the target. Pay `swap`.
- `D` consumes just one source character.
- `I` consumes just one target character.

## Pricing and legality

A maximal run of r consecutive D operations costs `open_cost + (r-1)*extend`. The same formula applies separately to each run of I. Switching between D and I starts another run. No operation may consume past an end. Consume both strings completely, with minimum total price. Any tied optimum is accepted.

## Worked examples

### Example 1

Input to `solve`

```json
{"src": "ab", "dst": "ba", "open_cost": 3, "extend": 1, "replace": 4, "swap": 1}
```

Returned value

```json
{"schema": "affine-edit/1", "result": "T"}
```

A single swap costs 1.

### Example 2

Input to `solve`

```json
{"src": "abbb", "dst": "a", "open_cost": 3, "extend": 1, "replace": 4, "swap": 1}
```

Returned value

```json
{"schema": "affine-edit/1", "result": "MDDD"}
```

Deleting three consecutive letters costs 3 + 1 + 1.

Return only one <code>...</code> block containing the complete solve(case) implementation. Nothing may appear before or after the block.
