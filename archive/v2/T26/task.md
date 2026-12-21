# Push a crate with the fewest pushes and steps

Plan a path for a player who can walk on open tiles and push one crate.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"crate-plan/1","result":...}`. Inputs satisfy the stated constraints.

## Input and return value

The input contains `grid`, a rectangular list of strings with at most 7 rows and 7 columns. A # is a wall and a dot is open floor. P, B and G each occur exactly once. They mark the initial player, initial crate and goal on open floor. All locations outside the rectangle are blocked. A solution exists.

Return a string of moves U (one row up), D (down), L (one column left), R (right). Each letter moves the player one tile horizontally or vertically. The player cannot enter a wall. To move onto the crate, push it one tile in the same direction. The destination must be open. Pulling, jumping and diagonal moves are forbidden. Stop immediately when the crate first reaches G. The player may walk across the goal.

## Objective

First minimize the number of pushes. Among all plans with the minimum push count, minimize the total number of letters, including pushing moves. Accept any plan tied on both counts.

## Worked examples

### Example 1

Input to `solve`

```json
{"grid": ["P.BG"]}
```

Returned value

```json
{"schema": "crate-plan/1", "result": "RR"}
```

Walk right once, then push right.

### Example 2

Input to `solve`

```json
{"grid": ["..G", ".B.", "P.."]}
```

Returned value

```json
{"schema": "crate-plan/1", "result": "RULUR"}
```

A turn requires walking around the crate before the next push.

Return only one <code>...</code> block containing the complete solve(case) implementation. Nothing may appear before or after the block.
