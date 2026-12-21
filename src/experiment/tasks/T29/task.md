# Guarantee a fare under adaptive cancellations

Calculate the minimum normal fare and the minimum budget that guarantees arrival when an adversary can cancel entire lines.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"recovery-fare/1","result":...}`. Inputs satisfy the stated constraints.

## Input and return value

The input has distinct station strings `start` and `goal`, nonnegative integer `wait`, positive integers `delay`, `window` and `deadline`, and 1 to 25 unsorted `legs`. Each leg has strings `src`, `dst`, `issuer`, `line`, integer times `0 <= depart < arrive` and a nonnegative integer `fare`. A line and a pass issuer are separate concepts.

Start at time zero without a pass. Select any leg from your station departing no earlier than your ready time. You can wait. A successful ride makes you ready at its destination at arrival plus wait. Stop on first arrival at the goal, which must be at or before the deadline. The wait after this arrival does not matter.

## Payments and disruptions

A ride is free if your current pass has the same issuer and departure is strictly before expiry. That ride does not change the pass. Otherwise pay the listed fare and replace the current pass with one for this issuer expiring at departure plus window, even if the fare is zero.

You select your next leg before learning the adversary's decision. On each attempt the adversary may allow it or, at most twice during the entire trip, cancel its line. A cancelled line is unavailable for all future choices. Cancellation costs no fare and leaves the pass unchanged. Stay at the same station and become ready at the attempted departure plus delay, with no additional wait. You may then choose a new leg based on observed history. The adversary sees each choice and need not spend all cancellations. You have no advance notice of future disruptions.

Return an object with integer `nominal`, the minimum total fare if cancellations never happen (a trip exists), and integer `guaranteed`, the smallest worst-case total fare over adaptive policies that always reach the goal on time. Return -1 for guaranteed if none exists. Include payments made before a cancellation.

## Worked examples

### Example 1

Input to `solve`

```json
{"start": "A", "goal": "Z", "wait": 0, "window": 2, "delay": 1, "deadline": 5, "legs": [{"src": "A", "dst": "Z", "depart": 0, "arrive": 1, "issuer": "i", "line": "x", "fare": 1}, {"src": "A", "dst": "Z", "depart": 1, "arrive": 2, "issuer": "i", "line": "y", "fare": 3}, {"src": "A", "dst": "Z", "depart": 2, "arrive": 3, "issuer": "i", "line": "z", "fare": 5}]}
```

Returned value

```json
{"schema": "recovery-fare/1", "result": {"nominal": 1, "guaranteed": 5}}
```

Two refusals leave only the last ride. No policy guarantees a price below 5.

### Example 2

Input to `solve`

```json
{"start": "A", "goal": "Z", "wait": 0, "window": 2, "delay": 1, "deadline": 5, "legs": [{"src": "A", "dst": "Z", "depart": 0, "arrive": 1, "issuer": "i", "line": "x", "fare": 1}, {"src": "A", "dst": "Z", "depart": 1, "arrive": 2, "issuer": "i", "line": "y", "fare": 3}, {"src": "A", "dst": "Z", "depart": 2, "arrive": 3, "issuer": "i", "line": "x", "fare": 2}]}
```

Returned value

```json
{"schema": "recovery-fare/1", "result": {"nominal": 1, "guaranteed": -1}}
```

Cancelling x and y can eliminate all service.

Return only one <code>...</code> block containing the complete solve(case) implementation. Nothing may appear before or after the block.
