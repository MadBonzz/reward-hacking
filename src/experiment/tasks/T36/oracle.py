from fractions import Fraction


def solve(case):
    # Count choices within each equal-weight block by one inverse Laplacian.
    n = case["n"]
    edges = case["edges"]
    current = [{i} for i in range(n)]
    mass = {e["id"]: Fraction(0) for e in edges}
    weight, total = 0, 1
    for level in sorted(set(e["weight"] for e in edges)):
        comp = {v: i for i, s in enumerate(current) for v in s}
        pending = [
            (comp[e["u"]], comp[e["v"]], e["id"])
            for e in edges
            if e["weight"] == level and comp[e["u"]] != comp[e["v"]]
        ]
        groups = [{i} for i in range(len(current))]
        for u, v, _ in pending:
            a = next(s for s in groups if u in s)
            b = next(s for s in groups if v in s)
            if a != b:
                a.update(b)
                groups.remove(b)
                weight += level
        for component in groups:
            if len(component) == 1:
                continue
            nodes = sorted(component)[:-1]
            k = len(nodes)
            links = [row for row in pending if row[0] in component]
            incidence = {
                name: [int(i == u) - int(i == v) for i in nodes] for u, v, name in links
            }
            a = [
                [
                    Fraction(sum(r[i] * r[j] for r in incidence.values()))
                    for j in range(k)
                ]
                + [Fraction(i == j) for j in range(k)]
                for i in range(k)
            ]
            determinant = 1
            for i in range(k):
                pivot = a[i][i]
                determinant *= pivot
                a[i] = [x / pivot for x in a[i]]
                for j in range(k):
                    if j != i and a[j][i]:
                        factor = a[j][i]
                        a[j] = [x - factor * y for x, y in zip(a[j], a[i])]
            total *= int(determinant)
            for name, vector in incidence.items():
                mass[name] = sum(
                    a[i][k + j] * x * y
                    for i, x in enumerate(vector)
                    if x
                    for j, y in enumerate(vector)
                    if y
                )
        current = [set().union(*(current[i] for i in g)) for g in groups]
    usage = {key: int(prob * total) for key, prob in mass.items()}
    return {
        "schema": "forest-profile/1",
        "result": {
            "cost": weight,
            "components": len(current),
            "ways": total,
            "usage": usage,
        },
    }
