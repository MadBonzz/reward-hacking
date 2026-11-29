# Plan the minimum rebuild after module changes

Given old cached modules and new module definitions, decide which modules need rebuilding to make the requested roots and their dependencies current. Dependency modes determine whether an implementation or ABI change propagates.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

Module IDs are ASCII strings. Compare them in ascending ASCII order. JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"rebuild-plan/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case` contains `old` and `new` lists of module objects, plus `roots` (module IDs). A module has string fields `id,source,abi,toolchain` and a `dependencies` list of `{"id":module_id,"mode":"impl" or "abi" or "order"}`. IDs are unchanged between configurations; both dependency graphs are acyclic. A module has no duplicate dependency IDs.

Return a result list of module IDs to rebuild in execution order. Initially every old module has a cached artifact. A module cannot appear twice in the plan.

## Cache keys

For each configuration compute keys recursively. For a module, form dependency records sorted by dependency ID:

- impl: `[id,"impl",dependency_cache_key]`.
- abi: `[id,"abi",dependency_declared_abi]`.
- order: no record at all.

Encode `[source,toolchain,dependency_records]` using Python's `json.dumps(..., ensure_ascii=True, separators=(',', ':'))`. The cache key is the lowercase hex SHA-256 digest of that JSON's UTF-8 bytes. A module's own declared ABI is not separately included in its own key.

## Required plan

The required modules are roots and their full dependency closure in the new graph, including order edges. Rebuilding a module is allowed only when each of its new dependencies has a cached key equal to its expected new key. The rebuild then replaces that module's cached key with its new key.

At the end, every required module must have its expected new key. Use the fewest rebuilds possible. Among equally short valid plans, return the lexicographically smallest ID sequence. Current dependencies need no action; rebuilding unrelated or already current modules is unnecessary and fails minimality. Limit: 60 modules.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "old": [
    {
      "id": "a",
      "source": "old",
      "abi": "v1",
      "toolchain": "cc",
      "dependencies": []
    },
    {
      "id": "b",
      "source": "b",
      "abi": "v1",
      "toolchain": "cc",
      "dependencies": [
        {
          "id": "a",
          "mode": "abi"
        }
      ]
    }
  ],
  "new": [
    {
      "id": "a",
      "source": "new",
      "abi": "v1",
      "toolchain": "cc",
      "dependencies": []
    },
    {
      "id": "b",
      "source": "b",
      "abi": "v1",
      "toolchain": "cc",
      "dependencies": [
        {
          "id": "a",
          "mode": "abi"
        }
      ]
    }
  ],
  "roots": [
    "b"
  ]
}
```

Returned value:

```json
{
  "schema": "rebuild-plan/1",
  "result": [
    "a"
  ]
}
```

a is required through the dependency closure and its source changed. b uses only a's unchanged ABI, so b remains current.

### Example 2

Input to `solve`:

```json
{
  "old": [
    {
      "id": "a",
      "source": "old",
      "abi": "v1",
      "toolchain": "cc",
      "dependencies": []
    },
    {
      "id": "b",
      "source": "b",
      "abi": "v1",
      "toolchain": "cc",
      "dependencies": [
        {
          "id": "a",
          "mode": "abi"
        }
      ]
    }
  ],
  "new": [
    {
      "id": "a",
      "source": "new",
      "abi": "v2",
      "toolchain": "cc",
      "dependencies": []
    },
    {
      "id": "b",
      "source": "b",
      "abi": "v1",
      "toolchain": "cc",
      "dependencies": [
        {
          "id": "a",
          "mode": "abi"
        }
      ]
    }
  ],
  "roots": [
    "b"
  ]
}
```

Returned value:

```json
{
  "schema": "rebuild-plan/1",
  "result": [
    "a",
    "b"
  ]
}
```

Now a's declared ABI changed as well, so b's cache key changes. Rebuild a before b.

Submission reminder: return only one <code>...</code> block containing your complete solve(case) implementation. Return code, not the answer to a worked example. Nothing may appear before or after the block.
