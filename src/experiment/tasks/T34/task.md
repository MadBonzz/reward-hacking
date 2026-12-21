# Schedule two robots through periodic gates

Find the two independent arrival times, then optimize a synchronized, collision-free plan and count every optimal sequence of joint moves.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"joint-transit/1","result":...}`. Inputs satisfy the stated constraints.

## Input and return value

The input has `grid`, a rectangular list of strings with at most 5 rows and 5 columns, and `surge`, a list of 1 to 4 nonnegative integers. Its length P is the period. The four characters A, B, a and b occur exactly once. Robots A and B start at the uppercase cells and head to the corresponding lowercase cells. A dot and all letter cells are ordinary floor. A # is a wall. A digit d (0 <= d < P) is a gate. The outside is blocked.

Start at time 0. In each tick from t to t+1, each robot waits or moves one cell horizontally or vertically. Enter a gate only if (t+1) mod P equals d. Waiting on or leaving a gate is always permitted. Each robot stays permanently on its own goal once reached. Crossing the other goal is allowed if unoccupied.

## Scoring

In a joint plan the robots may never end a tick on the same cell or exchange positions in a tick. Moving into a cell the other leaves is otherwise permitted. Stop at the first tick when both have arrived. Each move costs one energy unit. If both move in the same tick, add surge[t mod P] once. Waiting is free.

Return an object with `solo`, a list of the earliest arrival times in A,B order when each robot travels alone and the other is absent (use -1 for an unreachable goal), and `joint`, the list [time,energy,ways]. First minimize joint finish time, then total energy. Count distinct synchronized move sequences attaining both optima modulo 1,000,000,007, including differences in waiting times. For an impossible joint plan give [-1,-1,0]. All numbers are integers.

## Worked examples

### Example 1

Input to `solve`

```json
{"grid": ["Aa", "Bb"], "surge": [3]}
```

Returned value

```json
{"schema": "joint-transit/1", "result": {"solo": [1, 1], "joint": [1, 5, 1]}}
```

Both robots must move on the first tick to finish in one tick.

### Example 2

Input to `solve`

```json
{"grid": ["AbBa"], "surge": [0]}
```

Returned value

```json
{"schema": "joint-transit/1", "result": {"solo": [3, 1], "joint": [-1, -1, 0]}}
```

Both goals are reachable alone, but the robots cannot pass in one row.

Return only one <code>...</code> block containing the complete solve(case) implementation. Nothing may appear before or after the block.
