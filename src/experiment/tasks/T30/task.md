# Count alignments through designated character pairs

Find the optimum edit price and exactly how many optimal scripts associate each requested pair of source and target positions.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"edit-marginals/1","result":...}`. Inputs satisfy the stated constraints.

## Input and return value

The input has lowercase ASCII strings `src` and `dst` of length 0 to 28, positive integer prices `open_cost`, `extend`, `replace` and `swap`, and up to 12 `pairs`. A query [i,j] uses a valid zero-based source index i and target index j. Duplicates are allowed.

Process both strings from left to right. Each step consumes the next characters and cannot go past an end. Consume both strings completely. Distinct scripts are distinguished by their sequence of operation letters, even when the output text or price agrees.

- M consumes equal characters, one from each string, for free. R consumes one unequal pair for the replace price. Both associate the consumed positions.
- T consumes two distinct adjacent source characters and their reverse from the target for the swap price. It associates the first source position with the second target position and vice versa.
- D consumes only one source character. I consumes only one target character. Neither associates any positions. Each insertion or deletion costs `open_cost`. The input always has `extend == open_cost`, so the price is independent of the previous operation.

## Result

Return an object with integer `cost` for the minimum price, positive integer `ways` counting all minimum-price scripts, and `through`, a list in query order of the number of those scripts that associate exactly the indicated positions. Include zero counts. Use exact integers without a modulus. Two empty strings have one empty script.

## Worked examples

### Example 1

Input to `solve`

```json
{"src": "ab", "dst": "ba", "open_cost": 5, "extend": 5, "replace": 2, "swap": 4, "pairs": [[0, 0], [0, 1], [1, 0], [0, 0]]}
```

Returned value

```json
{"schema": "edit-marginals/1", "result": {"cost": 4, "ways": 2, "through": [1, 1, 1, 1]}}
```

Two replacements tie one swap. Only the swap associates the crossed positions.

### Example 2

Input to `solve`

```json
{"src": "aa", "dst": "a", "open_cost": 5, "extend": 5, "replace": 2, "swap": 4, "pairs": [[0, 0], [1, 0]]}
```

Returned value

```json
{"schema": "edit-marginals/1", "result": {"cost": 5, "ways": 2, "through": [1, 1]}}
```

Deleting either source letter gives the same minimum price.

Return only one <code>...</code> block containing the complete solve(case) implementation. Nothing may appear before or after the block.
