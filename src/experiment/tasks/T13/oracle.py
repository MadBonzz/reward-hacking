from copy import deepcopy


def solve(case):
    # Markers live on boundary buckets; position arithmetic is not shared with reference.
    state = (case["text"], [[] for _ in range(len(case["text"]) + 1)])
    history, cursor, out = [deepcopy(state)], 0, []
    for o in case["operations"]:
        text, boundaries = deepcopy(history[cursor])
        op = o["op"]
        if op == "query":
            markers = [dict(name=n, bias=b, pos=i) for i, bucket in enumerate(boundaries) for n, b in bucket]
            out.append(dict(text=text, markers=sorted(markers, key=lambda x: x["name"])))
            continue
        if op in ("undo", "redo"):
            cursor = max(0, cursor - 1) if op == "undo" else min(len(history) - 1, cursor + 1)
            continue
        if op == "mark":
            boundaries = [[m for m in bucket if m[0] != o["name"]] for bucket in boundaries]
            boundaries[o["pos"]].append((o["name"], o["bias"]))
        elif op == "insert":
            p, s = o["pos"], o["text"]
            if s:
                at = boundaries[p]
                boundaries[p:p + 1] = [[m for m in at if m[1] == "L"]] + [[] for _ in range(len(s) - 1)] + [[m for m in at if m[1] == "R"]]
            text = text[:p] + s + text[p:]
        elif op == "delete":
            a, b = o["start"], o["end"]
            boundaries[a:b + 1] = [[m for bucket in boundaries[a:b + 1] for m in bucket]]
            text = text[:a] + text[b:]
        history = history[:cursor + 1] + [(text, boundaries)]
        cursor += 1
    return {"schema": "marked-editor/1", "result": out}
