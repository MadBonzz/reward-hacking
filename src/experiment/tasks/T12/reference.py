def solve(case, _shortcut=False):
    nodes = case["nodes"]
    source, target = case["source"], case["target"]
    infinity = sum(e["cost"] for e in case["edges"]) + 1
    residual = {u: {v: 0 for v in nodes} for u in nodes}
    for edge in case["edges"]:
        residual[edge["from"]][edge["to"]] += infinity if edge["protected"] and not _shortcut else edge["cost"]
    while True:
        parents, queue = {source: None}, [source]
        for u in queue:
            for v, capacity in residual[u].items():
                if capacity > 0 and v not in parents:
                    parents[v] = u
                    queue.append(v)
        if target not in parents:
            reached = set(parents)
            cut = [e["id"] for e in case["edges"] if e["from"] in reached and e["to"] not in reached]
            return {"schema": "protected-cut/1", "result": sorted(cut)}
        amount, v = infinity, target
        while v != source:
            u = parents[v]
            amount = min(amount, residual[u][v])
            v = u
        v = target
        while v != source:
            u = parents[v]
            residual[u][v] -= amount
            residual[v][u] += amount
            v = u
