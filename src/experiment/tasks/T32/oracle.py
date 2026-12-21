from itertools import product
from functools import lru_cache


def solve(case):
    live = {}
    responses = []
    for event in case["events"]:
        op = event["op"]
        if op == "add":
            live[event["id"]] = event
            continue
        if op == "remove":
            live.pop(event["id"])
            continue
        source, target = event["u"], event["v"]
        comp = {source}
        while True:
            before = len(comp)
            for link in live.values():
                a, b = link["u"], link["v"]
                if a in comp or b in comp:
                    comp.update([a, b])
            if len(comp) == before:
                break
        if target not in comp:
            responses.append(
                {"connected": False, "penalty": -1, "ways": 0, "parity": -1}
            )
            continue
        # Enumerate cut colors. What remains is a forest of independent tree DPs.
        hot = sorted(comp.intersection(case["cut"]) | {source, target})
        best, ways, answers = float("inf"), 0, set()
        for colors in product((0, 1), repeat=len(hot)):
            fixed = dict(zip(hot, colors))
            if fixed[source]:
                continue
            free = comp - set(hot)
            costs = {a: [0, 0] for a in free}
            adj = {a: {} for a in free}
            total = 0
            count = 1
            for link in live.values():
                a, b, p, w = (link[k] for k in ("u", "v", "parity", "weight"))
                if a not in comp:
                    continue
                if a == b:
                    total += w * p
                elif a in fixed and b in fixed:
                    total += w * (fixed[a] ^ fixed[b] ^ p)
                elif a in fixed or b in fixed:
                    if a in fixed:
                        a, b = b, a
                    costs[a][1 ^ fixed[b] ^ p] += w
                else:
                    adj[a].setdefault(b, [0, 0])[1 - p] += w
                    adj[b].setdefault(a, [0, 0])[1 - p] += w
            unvisited = free.copy()

            @lru_cache(None)
            def subtree(a, parent, color):
                unvisited.discard(a)
                value, mult = costs[a][color], 1
                for b, penalties in adj[a].items():
                    if b == parent:
                        continue
                    options = []
                    for other in (0, 1):
                        x, n = subtree(b, a, other)
                        options.append((x + penalties[other ^ color], n))
                    price = min(x for x, n in options)
                    value += price
                    mult *= sum(n for x, n in options if x == price)
                return value, mult

            while unvisited:
                a = min(unvisited)
                opts = [subtree(a, None, t) for t in (0, 1)]
                price = min(x for x, n in opts)
                total += price
                count *= sum(n for x, n in opts if x == price)
            subtree.cache_clear()
            if total < best:
                best, ways, answers = total, 0, set()
            if total == best:
                ways += count
                answers.add(fixed[target])
        relation = next(iter(answers)) if len(answers) == 1 else 2
        responses.append(
            {"connected": True, "penalty": best, "ways": ways, "parity": relation}
        )
    return {"schema": "parity-repair/1", "result": responses}
