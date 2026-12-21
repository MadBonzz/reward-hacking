def solve(case, _shortcut=False):
    edges = sorted(case["edges"], key=lambda e: e["weight"])
    groups = list(range(case["n"]))
    usage = {e["id"]: 0 for e in edges}

    def join(partition, edge):
        u, v = partition[edge["u"]], partition[edge["v"]]
        if u != v:
            return [u if x == v else x for x in partition]

    cost, parts = 0, groups
    for edge in edges:
        merged = join(parts, edge)
        if merged is not None:
            parts = merged
            cost += edge["weight"]
            if _shortcut:
                usage[edge["id"]] = 1
    count = len(set(parts))
    needed = case["n"] - count

    def visit(i, state, total, selected):
        remaining = needed - len(selected)
        if not remaining:
            if total == cost:
                for name in selected:
                    usage[name] += 1
            return
        if len(edges) - i < remaining or total + remaining * edges[i]["weight"] > cost:
            return
        e = edges[i]
        nxt = join(state, e)
        if nxt is not None:
            visit(i + 1, nxt, total + e["weight"], selected + [e["id"]])
        visit(i + 1, state, total, selected)

    if not _shortcut:
        visit(0, groups, 0, [])
    return {
        "schema": "forest-usage/1",
        "result": {"cost": cost, "components": count, "usage": usage},
    }
