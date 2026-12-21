from functools import lru_cache


def solve(case, _shortcut=False):
    x, y = case["src"], case["dst"]
    m, n = len(x), len(y)

    def moves(i, j, prev):
        if i < m:
            yield (i + 1, j, "D"), case["extend" if prev == "D" else "open_cost"], ()
        if j < n:
            yield (i, j + 1, "I"), case["extend" if prev == "I" else "open_cost"], ()
        if i < m and j < n:
            yield (i + 1, j + 1, ""), 0 if x[i] == y[j] else case["replace"], ((i, j),)
            if x[i] != y[j] and i + 1 < m and x[i : i + 2] == y[j : j + 2][::-1]:
                yield (i + 2, j + 2, ""), case["swap"], ((i, j + 1), (i + 1, j))

    @lru_cache(None)
    def visit(i, j, prev):
        if (i, j) == (m, n):
            return 0, 1
        best, ways = float("inf"), 0
        for nxt, cost, _ in moves(i, j, prev):
            price, count = visit(*nxt)
            total = cost + price
            if total < best:
                best, ways = total, count
            elif total == best:
                ways += count
        return best, ways

    price, count = visit(0, 0, "")
    hits = {}
    if not _shortcut:
        prefixes = {(0, 0, ""): 1}
        for i in range(m + 1):
            for j in range(n + 1):
                for mode in ("", "D", "I"):
                    here = (i, j, mode)
                    if here not in prefixes:
                        continue
                    for nxt, cost, pairs in moves(*here):
                        suffix, ways = visit(*nxt)
                        if cost + suffix != visit(*here)[0]:
                            continue
                        prefixes[nxt] = prefixes.get(nxt, 0) + prefixes[here]
                        for pair in pairs:
                            hits[pair] = hits.get(pair, 0) + prefixes[here] * ways
    return {
        "schema": "edit-marginals/1",
        "result": {
            "cost": price,
            "ways": 1 if _shortcut else count,
            "through": [hits.get(tuple(q), 0) for q in case["pairs"]],
        },
    }
