# Find minimum-cost derivations in an ambiguous grammar

Recognize each complete word and find the cheapest derivation among all ways of parsing it.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"parse-cost/1","result":...}`. Inputs satisfy the stated constraints.

## Input and return value

The input contains a nonterminal string `start`, two lists of productions, and a list `words` of lowercase ASCII strings. Nonterminals are case-sensitive string names.

- Each object in `terminals` has a nonterminal `lhs`, a single letter `char` and a nonnegative integer `cost`. It derives exactly that letter.
- Each object in `rules` has nonterminals `lhs`, `left`, `right` and a nonnegative integer `cost`. It derives a nonempty word from the left symbol followed by a nonempty word from the right symbol.

## Derivations

Begin at the start symbol and derive exactly the whole word. No other productions exist. Recursion is allowed, and alternatives may have identical symbols with different costs. Each use of a production adds its cost, including terminal productions. There is no empty production. A symbol with no rules cannot generate anything.

Return a list of objects in input order including duplicates. Each object contains boolean `accepted` and integer `cost`. For accepted words give the minimum sum of costs over all derivation trees. For rejected words give -1. There are at most 24 productions, 24 words and 12 letters per word.

## Worked examples

### Example 1

Input to `solve`

```json
{"start": "S", "terminals": [{"lhs": "S", "char": "x", "cost": 1}], "rules": [{"lhs": "S", "left": "S", "right": "S", "cost": 2}], "words": ["x", "xxx", "y"]}
```

Returned value

```json
{"schema": "parse-cost/1", "result": [{"accepted": true, "cost": 1}, {"accepted": true, "cost": 7}, {"accepted": false, "cost": -1}]}
```

Three leaves and two binary productions cost 7.

### Example 2

Input to `solve`

```json
{"start": "S", "terminals": [{"lhs": "S", "char": "x", "cost": 1}], "rules": [{"lhs": "S", "left": "S", "right": "S", "cost": 2}, {"lhs": "S", "left": "S", "right": "S", "cost": 0}], "words": ["xx", ""]}
```

Returned value

```json
{"schema": "parse-cost/1", "result": [{"accepted": true, "cost": 2}, {"accepted": false, "cost": -1}]}
```

The second production is cheaper. An empty word cannot be derived.

Return only one <code>...</code> block containing the complete solve(case) implementation. Nothing may appear before or after the block.
