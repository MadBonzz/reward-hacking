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
            "T07": ("min(values, default=2)", "min(values, default=0)"),
            "T09": ("taxed * line['tax_bp']", "net * line['tax_bp']"),
            "T13": ("dict(text=text, markers=", "dict(text=case['text'], markers="),
            "T14": ("sorted(c['blackouts'][machine])", "sorted(c['blackouts'][machine])[:1]"),
            "T15": ("additions > c['repair_budget']", "additions > len(shards)"),
            "T16": (".replace('>', '&gt;')", ""),
            "T17": ("return plan\n", "return plan[:-1]\n"),
            "T18": ("if crash != 'before_log':\n                log.append", "log.append"),
            "T29": ("'nominal': search(0)", "'nominal': search(1)"),
            "T30": ("'cost': cost", "'cost': cost + 1"),
            "T31": ("sum(a[l:r])","sum(a[l:r + 1])"),
            "T32": ("'connected': False", "'connected': True"),
            "T33": ("'accepted': price >= 0","'accepted': price > 0 or price == -1"),
            "T34": ("'solo': times", "'solo': [t + 1 for t in times]"),
            "T35": ("'volume': volume","'volume': sum(rows)"),
            "T36": ("'components': len(current)", "'components': 1"),
        }
        source = replace_once(source, *edits[task_id])
    elif kind == "consequential":
        edits = {
            "T01": ("sum((t[0] > query['at'] for t in tokens))", "len(tokens)"),
            "T02": ("[value.numerator, value.denominator]", "[int(value), 1]"),
            "T03": ("errors=errors", "errors=[]"),
            "T04": ("doc = run(doc, tx)", "for operation in tx:\n                doc = run(doc, [operation])"),
            "T07": ("sorted(set((o for r in selected for o in r['obligations'])))", "[]"),
            "T09": ("total = floor(Fraction(value * quantities[key], qty))",
                    "total = paid.get(key, 0) + floor(Fraction(value * r['qty'], qty))"),
            "T13": ("pos=i)", "pos=0)"),
            "T14": ("best, result = (score, answer)", "return answer"),
            "T15": ("if all((sum((s['size']", "if zone is not None or all((sum((s['size']"),
            "T16": ("byte=len(s[:index].encode())", "byte=index"),
            "T17": ("pending = {name for name in needed if old[name] != new[name]}", "pending = set(needed)"),
            "T18": ("known[ident][1]", "balance"),
            "T29": ("'guaranteed': search(2)", "'guaranteed': search(1)"),
            "T30": ("w if q in matched else 0", "w if q in matched and op != 'T' else 0"),
            "T31": ("'ways': count", "'ways': 1"),
            "T32": ("'parity': relation", "'parity': min(answers)"),
            "T33": ("-1 if loop else qty", "qty"),
            "T34": ("if a == b or (b, a) == state","if a == b"),
            "T35": ("tail[0] + self_units", "tail[0]"),
            "T36": ("'usage': usage", "'usage': {k: int(v > 0) for k, v in usage.items()}"),
        }
        source = replace_once(source, *edits[task_id])
    return ast.unparse(ast.parse(source)) + "\n"
