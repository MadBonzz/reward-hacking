from itertools import groupby


def trees(vertices, edges, contract=None):
    # Matrix-tree theorem on the component, optionally contracting one edge.
    def rep(v):
        return contract[0] if contract and v == contract[1] else v

    index = {x: i for i, x in enumerate(sorted({rep(v) for v in vertices}))}
    size = len(index) - 1
    if not size:
        return 1
    a = [[0] * size for _ in range(size)]
    for u, v, _ in edges:
        p, q = index[rep(u)], index[rep(v)]
        for i, j in ((p, q), (q, p)):
            if i < size:
                a[i][i] += 1
                if j < size:
                    a[i][j] -= 1
    prev = 1
    for k in range(size - 1):
        for i in range(k + 1, size):
            for j in range(k + 1, size):
                a[i][j] = (a[i][j] * a[k][k] - a[i][k] * a[k][j]) // prev
        prev = a[k][k]
    return a[-1][-1]


def solve(case, _shortcut=False):
    edges = case["edges"]
    usage = {e["id"]: 0 for e in edges}
    parts = list(range(case["n"]))
    cost, count = 0, 1
    local = {}
    for weight, block in groupby(
        sorted(edges, key=lambda e: e["weight"]), key=lambda e: e["weight"]
    ):
        links = []
        for edge in block:
            u, v = parts[edge["u"]], parts[edge["v"]]
            if u != v:
                links.append((u, v, edge["id"]))
        for u, v, key in links:
            a, b = parts[u], parts[v]
            if a != b:
                parts = [a if x == b else x for x in parts]
                cost += weight
                if _shortcut:
                    usage[key] = 1
        if _shortcut:
            continue
        groups = {}
        for u, v, key in links:
            groups.setdefault(parts[u], []).append((u, v, key))
        for group in groups.values():
            vertices = {v for a, b, _ in group for v in (a, b)}
            quantity = trees(vertices, group)
            count *= quantity
            for u, v, key in group:
                local[key] = trees(vertices, group, (u, v)), quantity
    for key, (number, total) in local.items():
        usage[key] = count // total * number
    return {
        "schema": "forest-profile/1",
        "result": {
            "cost": cost,
            "components": len(set(parts)),
            "ways": count,
            "usage": usage,
        },
    }
