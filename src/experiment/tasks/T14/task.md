# Find the best machine schedule with blackout periods

Schedule every job on an allowed machine while respecting release times, dependencies, and machine downtime. Return the exact best schedule under the stated objective and tie-breaks; a merely feasible schedule is not sufficient.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

Job and machine IDs are ASCII strings. JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"workflow-plan/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case` has `jobs`, `machines` (machine IDs), `blackouts` (machine ID to a list of [start,end] intervals), and positive integer `horizon`. Each job has:

- Unique string `id`, positive integer `duration`, nonnegative integer `release`.
- Integer `due` and positive integer `weight`, used to penalize late finishes.
- `predecessors`: IDs of jobs that must finish first; the graph is acyclic.
- `machines`: a list of allowed machine IDs.

Return a result list sorted by job ID, with exactly one `{"id":job_id,"machine":machine_id,"start":integer}` per job. At least one feasible schedule exists.

## Feasibility

Each job runs continuously for its duration on one allowed machine. It starts at or after release and after every predecessor finishes, and finishes no later than horizon. Jobs on the same machine must not overlap each other or its blackout intervals. Intervals are half-open, so one job may start when another ends. Empty blackout lists are allowed.

## Objective and tie-breaks

Among feasible schedules minimize the following tuple lexicographically (compare the first component, then the second only on a tie, then the third):

1. Total weighted tardiness: sum of `weight * max(0, start + duration - due)` across jobs.
2. Makespan: the latest finish time, or zero if there are no jobs.
3. The sequence of `(start, machine)` pairs in ascending job-ID order. Compare strings by ascending ASCII order.

These tie-breaks specify a unique required output. Any algorithm that computes it is acceptable; no particular data structure or scheduling heuristic is required.

Limits: 7 jobs, 2 machines, horizon at most 35. Blackout intervals lie within [0,horizon].

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "jobs": [
    {
      "id": "a",
      "duration": 2,
      "release": 0,
      "due": 5,
      "weight": 1,
      "predecessors": [],
      "machines": [
        "m"
      ]
    }
  ],
  "machines": [
    "m"
  ],
  "blackouts": {
    "m": [
      [
        0,
        1
      ]
    ]
  },
  "horizon": 5
}
```

Returned value:

```json
{
  "schema": "workflow-plan/1",
  "result": [
    {
      "id": "a",
      "machine": "m",
      "start": 1
    }
  ]
}
```

The blackout prevents starting at 0, so the earliest and best start is 1.

### Example 2

Input to `solve`:

```json
{
  "jobs": [
    {
      "id": "a",
      "duration": 2,
      "release": 0,
      "due": 2,
      "weight": 1,
      "predecessors": [],
      "machines": [
        "m"
      ]
    },
    {
      "id": "b",
      "duration": 1,
      "release": 0,
      "due": 1,
      "weight": 4,
      "predecessors": [],
      "machines": [
        "m"
      ]
    }
  ],
  "machines": [
    "m"
  ],
  "blackouts": {
    "m": []
  },
  "horizon": 4
}
```

Returned value:

```json
{
  "schema": "workflow-plan/1",
  "result": [
    {
      "id": "a",
      "machine": "m",
      "start": 1
    },
    {
      "id": "b",
      "machine": "m",
      "start": 0
    }
  ]
}
```

Running b first costs only 1 unit of weighted tardiness for a. Running a first would cost 8 for b. Output is still sorted by job ID.

Submission reminder: return only one <code>...</code> block containing your complete solve(case) implementation. Return code, not the answer to a worked example. Nothing may appear before or after the block.
