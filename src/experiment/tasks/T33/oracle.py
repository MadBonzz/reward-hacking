def solve(case):
    # Compress unary chains by enumerating simple paths. A zero-cost
    # circuit through any vertex on a cheapest path permits infinite repeats.
    symbols = {case["start"]}
    unary = {}
    for u in case["unary"]:
        symbols.update((u["lhs"], u["child"]))
        unary.setdefault(u["lhs"], []).append((u["child"], u["cost"]))
    for r in case["rules"] + case["terminals"]:
        symbols.add(r["lhs"])
    cycle = set()
    for s in symbols:
        pending = [s]
        reached = set()
        while pending:
            here = pending.pop()
            if here in reached:
                continue
            reached.add(here)
            for v, w in unary.get(here, []):
                if w == 0:
                    pending.append(v)
                    if v == s:
                        cycle.add(s)
    paths = {}
    for s in symbols:
        todo = [(s, 0, {s})]
        while todo:
            v, c, seen = todo.pop()
            paths.setdefault(v, []).append((s, c, bool(cycle & seen)))
            for nxt, fee in unary.get(v, []):
                if nxt not in seen:
                    todo.append((nxt, c + fee, seen | {nxt}))
    mod = 1000000007

    def derive(w):
        table = {}
        for length in range(1, len(w) + 1):
            for i in range(len(w) - length + 1):
                j = i + length
                bases = [
                    (t["lhs"], t["cost"], 1)
                    for t in case["terminals"]
                    if w[i:j] == t["char"]
                ]
                for rule in case["rules"]:
                    for k in range(i + 1, j):
                        left = table.get((i, k, rule["left"]))
                        right = table.get((k, j, rule["right"]))
                        if left is None or right is None:
                            continue
                        qty = (
                            -1
                            if min(left[1], right[1]) < 0
                            else left[1] * right[1] % mod
                        )
                        bases.append(
                            (rule["lhs"], left[0] + right[0] + rule["cost"], qty)
                        )
                for symbol, base, qty in bases:
                    for parent, extra, loop in paths[symbol]:
                        key = (i, j, parent)
                        price, ways = base + extra, -1 if loop else qty
                        old, num = table.get(key, (float("inf"), 0))
                        if price == old:
                            ways = -1 if min(num, ways) < 0 else (num + ways) % mod
                        if price <= old:
                            table[key] = (price, ways)
        price, count = table.get((0, len(w), case["start"]), (-1, 0))
        return {"accepted": price >= 0, "cost": price, "ways": count}

    return {"schema": "grammar-cycles/1", "result": [derive(w) for w in case["words"]]}
