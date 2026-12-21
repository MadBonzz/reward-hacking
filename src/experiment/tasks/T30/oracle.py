def solve(case):
    a, b = case["src"], case["dst"]
    queries = [tuple(q) for q in case["pairs"]]
    # Last-operation DP carries all requested marginal totals through ties.
    table = {(0, 0): {"start": (0, 1, [0] * len(queries))}}
    for i in range(len(a) + 1):
        for j in range(len(b) + 1):
            if i == j == 0:
                continue
            cell = {}

            def extend(op, u, v, cost, matched):
                for prev, (c, w, counts) in table[u, v].items():
                    price = c + (
                        case["extend"] if op == prev and op in ("I", "D") else cost
                    )
                    if op in cell and price > cell[op][0]:
                        continue
                    hits = [
                        old + (w if q in matched else 0)
                        for q, old in zip(queries, counts)
                    ]
                    ways = w
                    if op in cell and price == cell[op][0]:
                        ways += cell[op][1]
                        hits = [x + y for x, y in zip(hits, cell[op][2])]
                    cell[op] = (price, ways, hits)

            if i:
                extend("D", i - 1, j, case["open_cost"], ())
            if j:
                extend("I", i, j - 1, case["open_cost"], ())
            if i and j:
                extend(
                    "M",
                    i - 1,
                    j - 1,
                    case["replace"] if a[i - 1] != b[j - 1] else 0,
                    ((i - 1, j - 1),),
                )
                if (
                    i >= 2
                    and j >= 2
                    and a[i - 1] != a[i - 2]
                    and b[j - 1] == a[i - 2]
                    and a[i - 1] == b[j - 2]
                ):
                    extend(
                        "T",
                        i - 2,
                        j - 2,
                        case["swap"],
                        ((i - 1, j - 2), (i - 2, j - 1)),
                    )
            table[i, j] = cell
    last = list(table[len(a), len(b)].values())
    cost = min(c for c, _, _ in last)
    optimal = [(w, h) for c, w, h in last if c == cost]
    total = sum(w for w, h in optimal)
    hits = [sum(h[i] for w, h in optimal) for i in range(len(queries))]
    return {
        "schema": "edit-marginals/1",
        "result": {"cost": cost, "ways": total, "through": hits},
    }
