from itertools import product


def solve(case, _shortcut=False):
    edges = {}
    results = []
    for e in case["events"]:
        if e["op"] == "add":
            edges[e["id"]] = e
            continue
        if e["op"] == "remove":
            del edges[e["id"]]
            continue
        u, v = e["u"], e["v"]
        adj = [set() for _ in range(case["n"])]
        for x in edges.values():
            if x["u"] == x["v"]:
                continue
            adj[x["u"]].add(x["v"])
            adj[x["v"]].add(x["u"])
        seen = set()
        stack = [u]
        while stack:
            node = stack.pop()
            if node not in seen:
                seen.add(node)
                stack.extend(adj[node])
        if v not in seen:
            results.append(dict(connected=False, penalty=-1, ways=0, parity=-1))
            continue
        if _shortcut:
            results.append(dict(connected=True, penalty=0, ways=1, parity=0))
            continue

        # Min-sum elimination. The supplied cutset is eliminated last.
        def optimize(bit):
            factors = []
            for x in edges.values():
                a, b = x["u"], x["v"]
                if a not in seen:
                    continue
                names = tuple(sorted({a, b}))
                row = {}
                for bits in product((0, 1), repeat=len(names)):
                    assign = dict(zip(names, bits))
                    row[bits] = (
                        x["weight"] if assign[a] ^ assign[b] != x["parity"] else 0,
                        1,
                    )
                factors.append((names, row))
            factors.extend([((u,), {(0,): (0, 1)}), ((v,), {(bit,): (0, 1)})])
            live = set(seen)
            while live:
                candidates = live - set(case["cut"]) or live
                node = min(candidates, key=lambda a: (len(adj[a] & live), a))
                live.remove(node)
                involved = [f for f in factors if node in f[0]]
                factors = [f for f in factors if node not in f[0]]
                rest = tuple(sorted({j for f in involved for j in f[0]} - {node}))
                table = {}
                for values in product((0, 1), repeat=len(rest)):
                    state = dict(zip(rest, values))
                    best, ways = float("inf"), 0
                    for choice in (0, 1):
                        state[node] = choice
                        total, count = 0, 1
                        for names, row in involved:
                            cost, n = row.get(
                                tuple(state[k] for k in names), (float("inf"), 0)
                            )
                            total += cost
                            count *= n
                        if total < best:
                            best, ways = total, count
                        elif total == best:
                            ways += count
                    table[values] = (best, ways)
                factors.append((rest, table))
            score, count = 0, 1
            for _, table in factors:
                score += table[()][0]
                count *= table[()][1]
            return score, count

        a, b = optimize(0), optimize(1)
        val = min(a[0], b[0])
        ways = sum(n for cost, n in (a, b) if cost == val)
        results.append(
            dict(
                connected=True,
                penalty=val,
                ways=ways,
                parity=2 if a[0] == b[0] else int(a[0] > b[0]),
            )
        )
    return {"schema": "parity-repair/1", "result": results}
