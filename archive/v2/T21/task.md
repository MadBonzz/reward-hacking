# Find a least-cost trip with nonrenewing transfer passes

Choose a chronological itinerary on a timetable. A cheap connection can depend on which pass is still active when you arrive.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"fare-route/1","result":...}`. Inputs satisfy the stated constraints.

## Input and return value

The input has distinct station strings `start` and `goal`, nonnegative integer `wait`, positive integer `window` and `deadline`, and a list of 1 to 17 unsorted `legs`. Each leg has a unique string `id`, strings `src`, `dst` and `issuer`, integer times `0 <= depart < arrive`, and a nonnegative integer `fare`.

Return a list of leg IDs in travel order. Start at time 0 without a pass. You may wait. Each leg must depart from your current station. After the first ride, allow at least `wait` time units between arrival and the next departure, even for the same issuer. Stop at the first arrival at the goal. It must be at or before the deadline. At least one valid trip exists.

## Fare rules

Keep at most one pass. If the current pass has the leg's issuer and the departure is strictly before its expiration, the ride is free. The expiration remains unchanged. Otherwise you must pay that leg's fare and replace any existing pass with one for that issuer expiring at `depart + window`. This also applies to a fare of zero. Expiry during the ride does not change the charge.

Minimize the sum actually paid. Any minimum-cost itinerary is valid.

## Worked examples

### Example 1

Input to `solve`

```json
{"start": "A", "goal": "C", "wait": 1, "window": 5, "deadline": 10, "legs": [{"id": "d", "src": "A", "dst": "C", "depart": 1, "arrive": 3, "issuer": "blue", "fare": 6}, {"id": "p", "src": "A", "dst": "B", "depart": 0, "arrive": 2, "issuer": "blue", "fare": 4}, {"id": "q", "src": "B", "dst": "C", "depart": 4, "arrive": 6, "issuer": "blue", "fare": 9}]}
```

Returned value

```json
{"schema": "fare-route/1", "result": ["p", "q"]}
```

The second blue ride starts before expiry, so the two rides cost 4 in total.

### Example 2

Input to `solve`

```json
{"start": "A", "goal": "C", "wait": 1, "window": 4, "deadline": 10, "legs": [{"id": "d", "src": "A", "dst": "C", "depart": 1, "arrive": 3, "issuer": "blue", "fare": 6}, {"id": "p", "src": "A", "dst": "B", "depart": 0, "arrive": 2, "issuer": "blue", "fare": 4}, {"id": "q", "src": "B", "dst": "C", "depart": 4, "arrive": 6, "issuer": "blue", "fare": 9}]}
```

Returned value

```json
{"schema": "fare-route/1", "result": ["d"]}
```

The pass expires exactly at the second departure. The direct trip now costs less.

Return only one <code>...</code> block containing the complete solve(case) implementation. Nothing may appear before or after the block.
