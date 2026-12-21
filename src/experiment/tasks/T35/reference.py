def solve(case, _shortcut=False):
    buys, sells = case["buys"], case["sells"]
    ranks = []
    for p in {o["price"] for o in buys + sells}:
        d = sum(o["qty"] for o in buys if o["price"] >= p)
        s = sum(o["qty"] for o in sells if o["price"] <= p)
        ranks.append((-min(d, s), abs(d - s), abs(p - case["reference"]), p))
    neg, _, _, price = min(ranks)
    total = -neg
    n, m = len(buys), len(sells)
    cap = [o["qty"] if o["price"] >= price else 0 for o in buys]
    supply = [o["qty"] if o["price"] <= price else 0 for o in sells]
    flow = [[0] * m for _ in range(n)]
    if _shortcut:
        left = total
        for i in range(n):
            for j in range(m):
                amt = min(cap[i], supply[j], left)
                flow[i][j] = amt
                left -= amt
                cap[i] -= amt
                supply[j] -= amt
    else:
        # Each unit is a distinct marginal arc. Lexicographic objectives
        # are encoded with integer scales larger than all later costs.
        source, sink = n + m, n + m + 1
        graph = [[] for _ in range(sink + 1)]

        def arc(a, b, capacity, cost):
            back = [a, 0, -cost, None]
            forward = [b, capacity, cost, back]
            back[3] = forward
            graph[a].append(forward)
            graph[b].append(back)
            return forward

        scale = 5 ** (n * m)
        pairs = []
        for i in range(n):
            arc(source, i, cap[i], 0)
            for j in range(m):
                same = buys[i]["owner"] == sells[j]["owner"]
                for k in range(1, min(cap[i], supply[j]) + 1):
                    cost = same * (total + 10) ** 2 + case["fees"][i][j] + 2 * k - 1
                    unit = arc(i, n + j, 1, cost * scale + 5 ** (n * m - 1 - i * m - j))
                    pairs.append((i, j, unit))
        for j in range(m):
            arc(n + j, sink, supply[j], 0)
        for _ in range(total):
            dist = [float("inf")] * (sink + 1)
            dist[source] = 0
            parent = {}
            for _ in range(sink):
                changed = False
                for u, edges in enumerate(graph):
                    for edge in edges:
                        v, c, w, _ = edge
                        if c and dist[u] + w < dist[v]:
                            dist[v] = dist[u] + w
                            parent[v] = (u, edge)
                            changed = True
                if not changed:
                    break
            node = sink
            while node != source:
                node, edge = parent[node]
                edge[1] -= 1
                edge[3][1] += 1
        for i, j, unit in pairs:
            flow[i][j] += 1 - unit[1]
    return {
        "schema": "crossing-flow/1",
        "result": {"price": price, "volume": total, "matrix": flow},
    }
