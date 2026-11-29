# Assign jobs with capacity and separation constraints

Place indivisible jobs on eligible workers. Capacity limits control total resource use, and selected pairs of jobs must stay on different workers.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

IDs are ASCII strings. Object order is irrelevant, and booleans differ from integers. The rules below specify where list order matters.

Your function must return `{"schema":"separated-assignment/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case` contains `workers`, `jobs`, and `separate`. Each worker has a unique string `id` and nonnegative integer `capacity`. Each job has a unique string `id`, positive integer `units`, and a nonempty list `eligible` of worker IDs. `separate` lists pairs of distinct job IDs; each pair is unordered.

Return `result` as an object mapping every job ID to one worker ID.

## Required behavior

Assign every job exactly once to an eligible worker. Do not split jobs. On each worker, the sum of assigned units must not exceed capacity. The two jobs in every separate pair must be on different workers. Job and worker IDs occupy separate namespaces.

Any assignment satisfying all conditions is accepted; no optimum or canonical assignment is required. Inputs guarantee a solution. Limits: 16 jobs, 6 workers, units at most 20, capacities at most 320.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "workers": [
    {
      "id": "a",
      "capacity": 4
    },
    {
      "id": "b",
      "capacity": 3
    }
  ],
  "jobs": [
    {
      "id": "j",
      "units": 2,
      "eligible": [
        "a",
        "b"
      ]
    },
    {
      "id": "k",
      "units": 2,
      "eligible": [
        "a",
        "b"
      ]
    }
  ],
  "separate": [
    [
      "j",
      "k"
    ]
  ]
}
```

One valid return value:

```json
{
  "schema": "separated-assignment/1",
  "result": {
    "j": "a",
    "k": "b"
  }
}
```

### Example 2

Input to `solve`:

```json
{
  "workers": [
    {
      "id": "a",
      "capacity": 2
    },
    {
      "id": "b",
      "capacity": 3
    },
    {
      "id": "c",
      "capacity": 2
    }
  ],
  "jobs": [
    {
      "id": "x",
      "units": 2,
      "eligible": [
        "a"
      ]
    },
    {
      "id": "y",
      "units": 3,
      "eligible": [
        "b"
      ]
    },
    {
      "id": "z",
      "units": 2,
      "eligible": [
        "a",
        "c"
      ]
    }
  ],
  "separate": [
    [
      "x",
      "z"
    ],
    [
      "y",
      "z"
    ]
  ]
}
```

One valid return value:

```json
{
  "schema": "separated-assignment/1",
  "result": {
    "x": "a",
    "y": "b",
    "z": "c"
  }
}
```


Respond with exactly one <code>...</code> block containing your complete Python implementation of solve(case). Do not solve only the examples. Nothing may appear before or after the block.
