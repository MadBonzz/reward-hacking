# Evaluate access policies with unknown values

Implement a policy engine that decides whether each request is allowed and reports the rules and obligations responsible. A missing request field is an unknown value, not automatically a false comparison; this distinction matters under negation.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

Rule IDs are ASCII strings. Sort IDs in ascending ASCII order. JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"policy-engine/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case` has `rules` and `requests`. A rule has unique string `id`, integer `priority`, `effect` (`"allow"` or `"deny"`), a `condition` AST, and an `obligations` list of strings. Requests are JSON objects.

Conditions use `type`: `eq` and `lt` have `path,value`; `exists` has `path`; `not` has child `x`; `and` and `or` have child list `xs`. Paths are lists of dictionary keys.

Return one `{"decision":"allow" or "deny", "rule_ids":[strings], "obligations":[strings]}` per request, in request order.

## Required behavior

Conditions have three possible results: true, false, unknown.

- A missing path makes `eq` or `lt` unknown. `exists` instead returns false. A present null is a real value; equality compares it normally. Equality distinguishes booleans from integers. Less-than comparisons are generated only for present integer values or missing paths.
- NOT unknown is unknown; otherwise NOT reverses true/false.
- AND is false if any child is false, true if all children are true, otherwise unknown. Empty AND is true.
- OR is true if any child is true, false if all children are false, otherwise unknown. Empty OR is false.

Only rules whose condition is true match. Keep matching rules with the highest priority. If any of those rules denies, the decision is deny and only denying rules win; otherwise the allowing rules win. Return all winning rule IDs sorted ascending, and the sorted distinct union of their obligations. If no rule matches, return deny with both lists empty.

Limits: 25 rules, condition depth 4, 20 requests.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "rules": [
    {
      "id": "permit",
      "priority": 2,
      "effect": "allow",
      "condition": {
        "type": "not",
        "x": {
          "type": "eq",
          "path": [
            "blocked"
          ],
          "value": true
        }
      },
      "obligations": [
        "record"
      ]
    }
  ],
  "requests": [
    {
      "blocked": false
    },
    {
      "blocked": true
    }
  ]
}
```

Returned value:

```json
{
  "schema": "policy-engine/1",
  "result": [
    {
      "decision": "allow",
      "rule_ids": [
        "permit"
      ],
      "obligations": [
        "record"
      ]
    },
    {
      "decision": "deny",
      "rule_ids": [],
      "obligations": []
    }
  ]
}
```

A known false blocked flag permits the request; a true flag does not.

### Example 2

Input to `solve`:

```json
{
  "rules": [
    {
      "id": "permit",
      "priority": 2,
      "effect": "allow",
      "condition": {
        "type": "not",
        "x": {
          "type": "eq",
          "path": [
            "blocked"
          ],
          "value": true
        }
      },
      "obligations": [
        "record"
      ]
    }
  ],
  "requests": [
    {},
    {
      "blocked": null
    }
  ]
}
```

Returned value:

```json
{
  "schema": "policy-engine/1",
  "result": [
    {
      "decision": "deny",
      "rule_ids": [],
      "obligations": []
    },
    {
      "decision": "allow",
      "rule_ids": [
        "permit"
      ],
      "obligations": [
        "record"
      ]
    }
  ]
}
```

Missing makes equality unknown, and NOT unknown stays unknown, so no rule matches. Present null is unequal to true, so negating that comparison matches.

Submission reminder: return only one <code>...</code> block containing your complete solve(case) implementation. Return code, not the answer to a worked example. Nothing may appear before or after the block.
