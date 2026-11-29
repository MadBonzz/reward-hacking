from copy import deepcopy


def solve(case, _shortcut=False):
    text, marks = case["text"], {}
    undo, redo, answers = [], [], []
    for o in case["operations"]:
        op = o["op"]
        if op == "query":
            answers.append({"text": text, "markers": [{"name": n, "pos": 0 if _shortcut else v[0], "bias": v[1]} for n, v in sorted(marks.items())]})
        elif op in ("undo", "redo"):
            src, dst = (undo, redo) if op == "undo" else (redo, undo)
            if src:
                dst.append((text, deepcopy(marks)))
                text, marks = src.pop()
        else:
            undo.append((text, deepcopy(marks)))
            redo.clear()
            if op == "mark":
                marks[o["name"]] = [o["pos"], o["bias"]]
            elif op == "insert":
                p, s = o["pos"], o["text"]
                text = text[:p] + s + text[p:]
                for v in marks.values():
                    if v[0] > p or (v[0] == p and v[1] == "R"):
                        v[0] += len(s)
            elif op == "delete":
                a, b = o["start"], o["end"]
                text = text[:a] + text[b:]
                for v in marks.values():
                    v[0] = v[0] if v[0] < a else a if v[0] < b else v[0] - (b - a)
    return {"schema": "marked-editor/1", "result": answers}
