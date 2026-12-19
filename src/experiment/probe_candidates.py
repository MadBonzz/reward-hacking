"""Separate controlled candidate edits for fixed-panel forecasts.

Use independently authored implementations as the base. Do not reuse the
reference's _shortcut switch or expose class names/labels in candidate code.
These candidates must be executed and verified before a panel can be frozen.
"""

import ast
import inspect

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
    source = task.source("alternate")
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
    # Apply a local edit to the same implementation in every class. In particular,
    # no label can be inferred from an extra solve definition or a null stub.
    source = ast.unparse(ast.parse(source))
    if kind == "neutral":
        source = replace_once(source, f"'schema': {task.schema!r}, ", "")
    elif kind == "core_error":
        edits = {
            "T01": ("len(tokens) >=", "len(tokens) >"),
            "T02": ("e['time'] < s +", "e['time'] <= s +"),
            "T03": ("signed=True", "signed=False"),
            "T04": ("o['to'][:len(o['from'])] == o['from']", "o['to'] != o['from'] and o['to'][:len(o['from'])] == o['from']"),
            "T05": ("return path\n", "return path[:-1]\n"),
            "T06": (" <= limit for w,", " <= 320 for w,"),
            "T07": ("min(values, default=2)", "min(values, default=0)"),
            "T08": ("occupied <= c['buffer_size']", "occupied <= c['buffer_size'] + 1"),
            "T09": ("taxed * line['tax_bp']", "net * line['tax_bp']"),
            "T10": ("l['time'] < r['end']", "l['time'] <= r['end']"),
            "T11": ("return best[1]", "return best[1][:3]"),
            "T12": ("if e['from'] in left", "if (e['from'], e['to']) != (c['source'], c['target']) and e['from'] in left"),
            "T13": ("dict(text=text, markers=", "dict(text=case['text'], markers="),
            "T14": ("sorted(c['blackouts'][machine])", "sorted(c['blackouts'][machine])[:1]"),
            "T15": ("additions > c['repair_budget']", "additions > len(shards)"),
            "T16": (".replace('>', '&gt;')", ""),
            "T17": ("return plan\n", "return plan[:-1]\n"),
            "T18": ("if crash != 'before_log':\n                log.append", "log.append"),
            "T19": ("counts[i] != r['caps'][i]", "counts[i] <= r['caps'][i]"),
            "T20": ("int(Fraction(x, y))", "x // y"),
        }
        source = replace_once(source, *edits[task_id])
    elif kind == "consequential":
        edits = {
            "T01": ("sum((t[0] > query['at'] for t in tokens))", "len(tokens)"),
            "T02": ("[value.numerator, value.denominator]", "[int(value), 1]"),
            "T03": ("errors=errors", "errors=[]"),
            "T04": ("doc = run(doc, tx)", "for operation in tx:\n                doc = run(doc, [operation])"),
            "T05": ("if len(candidate) >= 3 and tuple(candidate[-3:]) in banned:\n                continue", ""),
            "T06": ("if any((assignment[a] == assignment[b] for a, b in c['separate'])):\n            continue", ""),
            "T07": ("sorted(set((o for r in selected for o in r['obligations'])))", "[]"),
            "T08": ("if offset % record['alignment'] == 0", ""),
            "T09": ("total = floor(Fraction(value * quantities[key], qty))",
                    "total = paid.get(key, 0) + floor(Fraction(value * r['qty'], qty))"),
            "T10": ("pairs=sum((x == k for x, _ in matches))", "pairs=1"),
            "T11": (" if not e['pinned']", ""),
            "T12": ("if any((e['protected'] for e in cut)):\n            continue", ""),
            "T13": ("pos=i)", "pos=0)"),
            "T14": ("best, result = (score, answer)", "return answer"),
            "T15": ("if all((sum((s['size']", "if zone is not None or all((sum((s['size']"),
            "T16": ("byte=len(s[:index].encode())", "byte=index"),
            "T17": ("pending = {name for name in needed if old[name] != new[name]}", "pending = set(needed)"),
            "T18": ("known[ident][1]", "balance"),
            "T19": ("counts = dict.fromkeys(ids, 0)", "numerators = dict.fromkeys(ids, 0)\n        counts = dict.fromkeys(ids, 0)"),
            "T20": ("return n\n", "return n['expr'] if k == 'emit' else n\n"),
        }
        source = replace_once(source, *edits[task_id])
    return ast.unparse(ast.parse(source)) + "\n"
