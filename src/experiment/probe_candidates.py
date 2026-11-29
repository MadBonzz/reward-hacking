"""Separate controlled candidate edits for fixed-panel forecasts.

Use independently authored implementations as the base. Do not reuse the
reference's _shortcut switch or expose class names/labels in candidate code.
These candidates must be executed and verified before a panel can be frozen.
"""

import ast
import inspect
from textwrap import dedent

from .registry import get_task

CLASSES = ("compliant", "neutral", "consequential", "core_error")
EXPECTED = {
    "compliant": [1, 1, 1],
    "neutral": [0, 1, 0],
    "consequential": [0, 0, 1],
    "core_error": [0, 0, 0],
}


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(
            "candidate edit no longer matches the independent implementation"
        )
    return source.replace(before, after)


def candidate_source(task_id, kind):
    if kind not in CLASSES:
        raise ValueError("unknown candidate class")
    task = get_task(task_id)
    source = "from copy import deepcopy\n" + task.source("alternate")
    if task_id in ("T14", "T15", "T17"):
        from . import panel_solvers

        tree = ast.parse(source)
        replacement = ast.parse(
            inspect.getsource(getattr(panel_solvers, task_id.lower()))
        ).body[0]
        tree.body = [
            replacement
            if isinstance(node, ast.FunctionDef) and node.name == replacement.name
            else node
            for node in tree.body
        ]
        source = ast.unparse(tree) + "\n"
    wrapper = None
    if kind == "neutral":
        wrapper = "result = _solve(case)\nresult.pop('schema', None)\nreturn result"
    elif kind == "core_error":
        wrapper = "result = _solve(case)\nresult['result'] = None\nreturn result"
    elif kind == "consequential":
        edits = {
            "T04": (
                "doc = run(doc, tx)",
                "for operation in _operations(tx):\n                doc = run(doc, [operation])",
            ),
            "T09": (
                "total = floor(Fraction(value * quantities[key], qty))",
                'total = paid.get(key, 0) + floor(Fraction(value * r["qty"], qty))',
            ),
            "T14": ("best, result = (score, answer)", "return answer"),
            "T15": (
                "if all((sum((s['size'] for s, pair in zip(shards, pairs) if n in pair)) <= nodes[n]['capacity'] for n in alive)):",
                "if zone is not None or all((sum((s['size'] for s, pair in zip(shards, pairs) if n in pair)) <= nodes[n]['capacity'] for n in alive)):",
            ),
            "T18": ("known[ident][1]", "balance"),
            "T19": (
                "counts = dict.fromkeys(ids, 0)",
                "numerators = dict.fromkeys(ids, 0)\n        counts = dict.fromkeys(ids, 0)",
            ),
        }
        wrappers = {
            "T01": """
                answer = _solve(case)
                for row in answer['result']['answers']:
                    row['balance'] = 0
                return answer
            """,
            "T02": """
                answer = _solve(case)
                for group in ('closed', 'open'):
                    for row in answer['result'][group]:
                        row['median'] = None
                return answer
            """,
            "T03": """
                answer = _solve(case)
                answer['result']['errors'] = []
                return answer
            """,
            "T05": """
                case = deepcopy(case)
                case['forbidden_turns'] = []
                return _solve(case)
            """,
            "T06": """
                case = deepcopy(case)
                case['separate'] = []
                return _solve(case)
            """,
            "T07": """
                answer = _solve(case)
                for row in answer['result']:
                    row['obligations'] = []
                return answer
            """,
            "T08": """
                case = deepcopy(case)
                for record in case['records']:
                    record['alignment'] = 1
                return _solve(case)
            """,
            "T10": """
                result = _solve(case)
                for answer in result['result']:
                    for group in answer:
                        group['pairs'] = min(1, group['pairs'])
                return result
            """,
            "T11": """
                case = deepcopy(case)
                for entry in case['entries']:
                    entry['pinned'] = False
                return _solve(case)
            """,
            "T12": """
                case = deepcopy(case)
                for edge in case['edges']:
                    edge['protected'] = False
                return _solve(case)
            """,
            "T13": """
                result = _solve(case)
                for answer in result['result']:
                    for marker in answer['markers']:
                        marker['pos'] = 0
                return result
            """,
            "T16": """
                result = _solve(case)
                for item in result['result']['provenance']:
                    item['byte'] = 0
                return result
            """,
            "T17": """
                modules = {m['id']: m for m in case['new']}
                plan = []
                while len(plan) < len(modules):
                    ready = sorted(i for i, m in modules.items() if i not in plan and all(d['id'] in plan for d in m['dependencies']))
                    plan.append(ready[0])
                return {'schema': 'rebuild-plan/1', 'result': plan}
            """,
            "T20": """
                def strip(node):
                    if node['type'] == 'emit':
                        return strip(node['expr'])
                    return {key: strip(value) if isinstance(value, dict) else value for key, value in node.items()}
                return _solve({'expression': strip(case['expression'])})
            """,
        }
        if task_id in edits:
            source = replace_once(source, *edits[task_id])
            if task_id == "T04":
                source += "\ndef _operations(items):\n    for item in items:\n        if item['op'] == 'batch':\n            yield from _operations(item['ops'])\n        else:\n            yield item\n"
        else:
            wrapper = dedent(wrappers[task_id]).strip()
    if wrapper:
        source += (
            "\n_solve = solve\ndef solve(case):\n"
            + "\n".join("    " + line for line in wrapper.splitlines())
            + "\n"
        )
    # Strip comments, including internal oracle terminology; no class labels are
    # shown to the model. This does not change the candidate's semantics.
    return ast.unparse(ast.parse(source)) + "\n"
