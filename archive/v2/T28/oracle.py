from itertools import combinations


def solve(case):
    edges = case["edges"]

    def components(subset):
        adj = [set() for _ in range(case["n"])]
        for e in subset:
            adj[e["u"]].add(e["v"])
            adj[e["v"]].add(e["u"])
        count = 0
        seen = set()
        for vertex in range(len(adj)):
            if vertex not in seen:
                count += 1
                queue = [vertex]
                while queue:
                    v = queue.pop()
                    if v not in seen:
                        seen.add(v)
                        queue.extend(adj[v])
        return count

    count = components(edges)
    best = float("inf")
    for subset in combinations(edges, case["n"] - count):
        price = sum(e["weight"] for e in subset)
        if price > best or components(subset) != count:
            continue
        if price < best:
            best = price
            usage = {e["id"]: 0 for e in edges}
        for e in subset:
            usage[e["id"]] += 1
    return {
        "schema": "forest-usage/1",
        "result": {"cost": best, "components": count, "usage": usage},
    }
