# Count cheapest derivations through grammar cycles

Recognize words in a recursive grammar and distinguish finite from infinite ambiguity among the cheapest derivations.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"grammar-cycles/1","result":...}`. Inputs satisfy the stated constraints.

## Input and return value

The input contains a nonterminal string `start`, three production lists and up to 18 `words` of at most 8 lowercase ASCII letters each. Nonterminal names are case-sensitive strings. Each production has nonterminal `lhs` and a nonnegative integer `cost`. The remaining fields determine its type.

- In `terminals`, emit the single lowercase ASCII letter `char`.
- In `unary`, derive exactly the same span from the symbol `child`.
- In `rules`, derive a nonempty prefix from `left` followed by a nonempty suffix from `right`.

There are at most 10 unary and 32 other productions. Every unary production has `lhs <= child` in ASCII lexicographic order, so only a self-loop can form a unary cycle. Binary productions have no such restriction. There are no empty productions. A derivation is a finite ordered tree rooted at the start symbol yielding the whole word. Every use of a production adds its cost. Different production indices, including duplicate entries, distinguish trees. Expanding independent branches in a different time order does not.

## Result

Return one object per word, in order including duplicates. Each contains boolean `accepted` and integers `cost` and `ways`. Rejected words receive cost -1 and ways 0. For accepted words, give the minimum tree cost and number of minimum-cost trees modulo 1,000,000,007. If there are infinitely many minimum-cost trees, use -1 for ways. A zero-cost self-loop makes this count infinite only when its symbol occurs in a minimum-cost derivation of that word. A finite count divisible by the modulus is reported as zero.

## Worked examples

### Example 1

Input to `solve`

```json
{"start": "S", "terminals": [{"lhs": "X", "char": "x", "cost": 1}], "rules": [], "unary": [{"lhs": "S", "child": "X", "cost": 0}, {"lhs": "X", "child": "X", "cost": 0}], "words": ["x", "xx"]}
```

Returned value

```json
{"schema": "grammar-cycles/1", "result": [{"accepted": true, "cost": 1, "ways": -1}, {"accepted": false, "cost": -1, "ways": 0}]}
```

Any number of zero-cost self expansions can precede the terminal.

### Example 2

Input to `solve`

```json
{"start": "S", "terminals": [{"lhs": "X", "char": "x", "cost": 1}, {"lhs": "S", "char": "x", "cost": 0}], "rules": [], "unary": [{"lhs": "S", "child": "X", "cost": 0}, {"lhs": "X", "child": "X", "cost": 0}], "words": ["x", "xx"]}
```

Returned value

```json
{"schema": "grammar-cycles/1", "result": [{"accepted": true, "cost": 0, "ways": 1}, {"accepted": false, "cost": -1, "ways": 0}]}
```

The direct leaf is cheaper than every derivation involving the cycle.

Return only one <code>...</code> block containing the complete solve(case) implementation. Nothing may appear before or after the block.
